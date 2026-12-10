"""Live rendering from a photo: push 16 kHz mono speech as it arrives and get 25 fps frames back.

    avatar = Avatar("photo.jpg")
    with avatar.stream(on_frame=show) as stream:  # show(index, frame): the whole photo, RGB uint8
        for chunk in speech_chunks():              # float32 in [-1, 1] or int16, 16 kHz mono, any chunk size
            stream.push(chunk)

Without on_frame, iterate the stream instead (from another thread than the one pushing audio):
`for index, frame in stream: ...`. Frame i shows the audio from i * 40 ms to (i + 1) * 40 ms. On an M5 Max with
macOS 27.2 a frame is ready about 0.6 s (p95 0.65 s) after its audio arrives, steadily: the pipeline keeps up with
real time. `talkinghead --stream` measures this on a recording.

How it works (Ditto's online pipeline, stream_pipeline_online.py, on talkinghead's distilled networks):
  audio features   the audio network runs on chunks of 5 frames (200 ms), with 1 s of earlier audio and 4 frames
                   (160 ms) of later audio as context. On the clips tested, chunked features match whole-clip
                   features with a median cosine of 0.9999 (99% of frames above 0.99).
  motion           the one-step motion model sees an 80-frame window that moves forward 5 frames at a time and is
                   blended into the previous prediction over the 75-frame overlap (Audio2Motion online mode). The
                   first window starts on 75 frames of silence, so the first frames need no extra audio.
  stitch, render   as in speak(), in batches of up to 4 frames without waiting to fill a batch, then pasted back
                   into the photo.
One thread computes features, motion and stitching, a second renders and pastes back.

Compared with speak(): motion is not smoothed over the whole clip, and the windows overlap far more than the motion
model saw in training (TRAIN.md: a window every 70 frames), so expressions differ from the offline video. On English
speech the mouth follows the audio energy as closely as offline (correlation 0.72 for both). Photos only; no gestures.
"""
from __future__ import annotations

import math
import queue
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from ._compositor import PutBack, video_writer
from .avatar import FPS, HOP25, SR, _emotion
from .ops.audio2motion import Audio2Motion
from .ops.condition_handler import ConditionHandler

SEQ = 80      # motion window (frames)
HOP = 5       # frames per audio-feature chunk and per motion step
OVERLAP = SEQ - HOP
LEFT = 25     # earlier audio given to the audio network as context (frames)
RIGHT = 4     # later audio it waits for (frames): 160 ms of the latency
_END = object()


class _ChunkedFeatures:
    """Audio features for 25 fps frames as soon as their right context has arrived.

    features(wav, n) -> (n, 1024) is Avatar._audio_features. Chunks start on 640-sample frame boundaries, so frame i
    of a chunk starting at frame f0 is global frame f0 + i and lines up with the whole-clip features."""

    def __init__(self, features, hop=HOP, left=LEFT, right=RIGHT):
        self.features, self.hop, self.left, self.right = features, hop, left, right
        self.buf = np.zeros(0, np.float32)
        self.base = 0       # global frame of buf[0]; older audio is dropped once no chunk needs it
        self.received = 0   # samples received
        self.next = 0       # next global frame to compute
        self.ended = False

    def push(self, samples):
        self.buf = np.concatenate([self.buf, samples])
        self.received += len(samples)
        return self._drain()

    def end(self):
        self.ended = True
        return self._drain()

    def _drain(self):
        outs = []
        total = math.ceil(self.received / HOP25) if self.ended else self.received // HOP25
        while True:
            f0 = self.next
            f1 = f0 + self.hop
            if self.ended:
                f1 = min(f1, total)
                if f1 <= f0:
                    break
            elif (f1 + self.right) * HOP25 + 400 > self.received:
                break
            s, e = max(0, f0 - self.left), f1 + self.right
            a = (s - self.base) * HOP25
            outs.append(self.features(self.buf[a:a + (e - s) * HOP25 + 400], e - s)[f0 - s:f1 - s])
            self.next = f1
        keep = max(0, self.next - self.left)
        if keep > self.base:
            self.buf = self.buf[(keep - self.base) * HOP25:]
            self.base = keep
        return np.concatenate(outs, 0) if outs else None


class _OnlineMotion:
    """Audio2Motion in online mode, fed a few feature frames at a time (Ditto's _audio2motion_worker)."""

    def __init__(self, avatar, silence, emotion=None):
        kw = avatar.kw
        self.ch = ConditionHandler(use_emo=True, use_sc=True, use_eye_open=True, use_eye_ball=True, seq_frames=SEQ)
        self.ch.setup(avatar.info, _emotion(emotion, kw["emo"]), eye_f0_mode=kw["eye_f0_mode"], ch_info=kw["ch_info"])
        self.a2m = Audio2Motion(avatar._motion)
        self.a2m.setup(self.ch.x_s_info_0, overlap_v2=len(silence), fix_kp_cond=kw["fix_kp_cond"],
                       fix_kp_cond_dim=kw["fix_kp_cond_dim"], sampling_timesteps=1, online_mode=True,
                       v_min_max_for_clip=kw["v_min_max_for_clip"], smo_k_d=kw["smo_k_d"])
        self.valid = self.a2m.valid_clip_len
        self.audio = np.asarray(silence, np.float32)
        self.cond_start = -len(self.audio)  # the silence comes before global frame 0
        self.pending = self.audio[:0]
        self.res = self.valid_start = None
        self.idx = self.local = 0
        self.frames_in = self.frames_out = 0

    def push(self, feat):
        self.pending = np.concatenate([self.pending, feat], 0)
        self.frames_in += len(feat)
        return self._step(end=False) if len(self.pending) >= self.valid else []

    def end(self):
        return self._step(end=True)

    def _step(self, end):
        out = []
        self.audio = np.concatenate([self.audio, self.pending], 0)
        self.pending = self.pending[:0]
        while self.local < len(self.audio):
            aud = self.audio[self.local:self.local + SEQ]
            valid = self.valid
            if len(aud) < SEQ:
                if not end:
                    break
                valid = len(aud)
                aud = np.concatenate([aud, np.repeat(aud[-1:], SEQ - len(aud), 0)], 0)
            self.res = self.a2m(self.ch(aud, self.idx + self.cond_start)[None], self.res)
            if self.valid_start is None:  # the first window only builds history
                self.valid_start = self.res.shape[1] - self.a2m.fuse_length
            else:
                frames = self.a2m.cvt_fmt(self.res[:, self.valid_start:self.valid_start + valid])
                if end:  # the last window is padded: stop at the audio received
                    frames = frames[:max(0, self.frames_in - self.frames_out)]
                out.extend(frames)
                self.frames_out += len(frames)
                self.valid_start += valid
            self.local += valid
            self.idx += valid
            if self.res.shape[1] > 2 * SEQ:
                cut = self.res.shape[1] - 2 * SEQ
                self.res = self.res[:, cut:]
                self.valid_start -= cut
        if len(self.audio) > 2 * SEQ:
            cut = len(self.audio) - 2 * SEQ
            self.audio = self.audio[cut:]
            self.local -= cut
        return out


class LiveStream:
    """See the module docstring. Create with Avatar.stream()."""

    def __init__(self, avatar, on_frame=None, emotion=None, head_motion=None, seed=1):
        info = avatar.info
        if not info["is_image_flag"]:
            raise ValueError("live streaming needs a photo; use speak() for a video source")
        avatar._reset_motion(seed)
        silence = avatar._audio_features(np.zeros(SEQ * HOP25, np.float32), SEQ)[:OVERLAP]
        self._features = _ChunkedFeatures(avatar._audio_features)
        self._motion = _OnlineMotion(avatar, silence, emotion)
        self._stitch = avatar._stitcher(1.0 if head_motion is None else float(head_motion), -1)
        self._render = avatar._renderer()
        self._x_s_info, self._f_s = info["x_s_info_lst"][0], info["f_s_lst"][0]
        self._photo, self._M = info["img_rgb_lst"][0], info["M_c2o_lst"][0]
        self._putback = PutBack()
        kp = np.zeros((self._render.batch, 21, 3), np.float32)
        self._render([self._f_s] * self._render.batch, kp, kp)  # the first Core ML predictions are slow
        self._on_frame = on_frame
        self._frames = None if on_frame else queue.Queue()
        self._audio, self._kp = queue.Queue(), queue.Queue()
        self.frames = 0      # frames delivered so far
        self.error = None
        self._ended = False
        self._threads = [threading.Thread(target=self._front, daemon=True, name="talkinghead-live-motion"),
                         threading.Thread(target=self._back, daemon=True, name="talkinghead-live-render")]
        for t in self._threads:
            t.start()

    def push(self, samples):
        """Queue 16 kHz mono speech: float32 in [-1, 1] or int16, any length."""
        if self.error:
            raise self.error
        if self._ended:
            raise RuntimeError("push() after end()")
        x = np.asarray(samples)
        if x.ndim != 1:
            raise ValueError(f"expected mono samples (a 1-D array), got shape {x.shape}")
        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        self._audio.put(x.astype(np.float32, copy=False))

    def end(self):
        """No more audio: the remaining frames are rendered (pad the speech with silence to let the face settle)."""
        if not self._ended:
            self._ended = True
            self._audio.put(_END)

    def join(self, timeout=None):
        """Wait for every frame. Raises the first error from the pipeline or from on_frame."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for t in self._threads:
            t.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
        if self.error:
            raise self.error

    def __iter__(self):
        if self._frames is None:
            raise TypeError("this stream delivers frames to on_frame")
        while (item := self._frames.get()) is not _END:
            yield item
        if self.error:
            raise self.error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.end()
        if exc[0] is None:
            self.join()
        return False

    def _front(self):
        try:
            while True:
                item = self._audio.get()
                if self.error and item is not _END:
                    continue
                if item is _END:
                    feat = self._features.end()
                    frames = (self._motion.push(feat) if feat is not None else []) + self._motion.end()
                else:
                    feat = self._features.push(item)
                    frames = self._motion.push(feat) if feat is not None else []
                for x_d in frames:
                    self._kp.put(self._stitch(self._x_s_info, x_d))
                if item is _END:
                    break
        except BaseException as exc:  # noqa: BLE001 - reported by join()
            self.error = self.error or exc
        finally:
            self._kp.put(_END)

    def _back(self):
        done = False
        try:
            while not done:
                batch = [self._kp.get()]
                while len(batch) < self._render.batch and batch[-1] is not _END:
                    try:
                        batch.append(self._kp.get_nowait())
                    except queue.Empty:
                        break
                if batch[-1] is _END:
                    batch.pop()
                    done = True
                if not batch or self.error:
                    continue
                imgs = self._render([self._f_s] * len(batch), np.concatenate([k[0] for k in batch]).astype(np.float32),
                                    np.concatenate([k[1] for k in batch]).astype(np.float32))
                for img in imgs:
                    frame = self._putback(self._photo, self._putback.to_hwc(img), self._M)
                    if self._on_frame:
                        self._on_frame(self.frames, frame)
                    else:
                        self._frames.put((self.frames, frame))
                    self.frames += 1
        except BaseException as exc:  # noqa: BLE001 - reported by join()
            self.error = self.error or exc
            while not done and self._kp.get() is not _END:  # let the motion thread finish
                pass
        finally:
            if self._frames is not None:
                self._frames.put(_END)


def speak_live(avatar, audio, out, realtime=True, **stream_kw):
    """Render the speech file `audio` to the mp4 `out` through a LiveStream, pushing 40 ms of audio at a time.

    realtime: push at the pace of real speech, as a microphone or speech model would, and measure how far each frame
    is behind its audio. Returns {"frames", "latency_ms_median", "latency_ms_p95", "latency_ms_max"} (no latency
    figures without realtime)."""
    import imageio_ffmpeg
    import librosa

    out = Path(out)
    wav, _ = librosa.load(str(audio), sr=SR)
    if len(wav) == 0:
        raise ValueError(f"{audio} contains no audio")
    video = out.with_name(out.stem + ".video.mp4")
    writer = video_writer(str(video))
    ready, encoder = [], None
    try:
        with avatar.stream(**stream_kw) as stream:
            def encode():
                for _, frame in stream:
                    ready.append(time.perf_counter())
                    writer.append_data(frame)

            encoder = threading.Thread(target=encode, daemon=True, name="talkinghead-live-encode")
            encoder.start()
            t0 = time.perf_counter()
            for k, i in enumerate(range(0, len(wav), HOP25)):
                if realtime:
                    time.sleep(max(0.0, t0 + k / FPS - time.perf_counter()))
                stream.push(wav[i:i + HOP25])
        encoder.join()
        writer.close()
        if len(ready) != stream.frames:
            raise RuntimeError(f"encoded {len(ready)} of {stream.frames} frames")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(video), "-i", str(audio),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                        "-metadata", "comment=AI-generated video (ampixa talkinghead, github.com/Ampixa/talkinghead)",
                        str(out)], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg mux failed: {e.stderr.strip()}") from e
    finally:
        if encoder is not None:
            encoder.join(timeout=10)
        writer.close()
        video.unlink(missing_ok=True)
    stats = {"frames": len(ready)}
    if realtime and ready:
        # frame f's audio has all arrived at t0 + (f + 1) / FPS. The last frames come from end(), not from arriving
        # audio, so the last second is left out.
        lat = (np.array(ready) - (t0 + (np.arange(len(ready)) + 1) / FPS)) * 1000
        live = lat[:max(1, len(lat) - FPS)]
        stats.update(latency_ms_median=round(float(np.median(live))), latency_ms_p95=round(float(np.percentile(live, 95))),
                     latency_ms_max=round(float(live.max())))
    return stats
