"""Avatar: one photo -> talking-head videos.

Pipeline per speak(): audio features (HuBERT student) -> motion (one-step motion model) -> render (see renderers.py)
-> paste-back + H.264 in a child process (_compositor.py) -> mux the audio.

The renderer stays loaded across speak() calls. See README.md for measured parent and process-tree RSS,
or run benchmarks/rss_gate.py with a representative face and audio clip.
"""
import gc
import importlib.util
import json
import logging
import math
import os
import random
import subprocess
import time
from pathlib import Path

import cv2
import imageio
import imageio_ffmpeg
import librosa
import numpy as np

from . import renderers, weights
from ._compositor import Compositor
from .detector import FaceLandmarks
from .gestures import auto_gestures, gesture_offsets
from .ops.audio2motion import Audio2Motion
from .ops.condition_handler import ConditionHandler, _mirror_index
from .ops.crop import crop_image
from .ops.eye_info import EyeAttrUtilsByMP
from .ops.motion_stitch import MotionStitch
from .ops.smooth import smooth_x_s_info_lst

log = logging.getLogger(__name__)

# Label order of the 8-way emotion input (upstream code comment; not independently verified on renders).
EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt")
FPS, SR = 25, 16000
HOP25 = 640
T_MAX = 999  # the one-step motion model is always queried at the last diffusion step
NETWORK_BACKEND_ENV = "AMPIXA_TH_NETWORK_BACKEND"


def load_defaults():
    """common/defaults.{npz,json}: the motion/render settings the models were tuned with (emotion template, blink
    offsets, motion clip ranges, template source keypoints, ...)."""
    meta = json.loads(weights.path("common/defaults.json").read_text())
    arrays = np.load(weights.path("common/defaults.npz"))

    def build(key):
        m = meta[key]
        if m["type"] == "array":
            return arrays[key]
        if m["type"] == "value":
            return m["value"]
        if m["type"] == "dict":
            return {k: build(f"{key}.{k}") for k in m["keys"]}
        return [build(f"{key}.{i}") for i in range(m["len"])]

    return build("kw")


def _emotion(e, default):
    if e is None:
        return default  # (600, 8) template sequence the models were trained under
    if isinstance(e, str):
        if e.lower() not in EMOTIONS:
            raise ValueError(f"unknown emotion {e!r}; one of {EMOTIONS}")
        return EMOTIONS.index(e.lower())
    if isinstance(e, int) and 0 <= e < 8:
        return e
    raise ValueError(f"emotion must be None, one of {EMOTIONS} or an int 0-7, not {e!r}")


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)


class _TorchOneStepMotion:
    """Motion model (distilled to one step): the interface ops.audio2motion.Audio2Motion expects."""

    seq_frames = 80

    def __init__(self, noise):
        try:
            import torch
            from .nets.lmdm.model import MotionDecoder
        except ImportError as exc:
            raise ImportError("the PyTorch network backend requires ampixa-talkinghead[torch]") from exc
        ck = torch.load(weights.path("common/lmdm_student.pt"), map_location="cpu", weights_only=True)
        a = ck["args"]
        self.net = MotionDecoder(nfeats=265, seq_len=self.seq_frames, latent_dim=a["d"], ff_size=a["ff"],
                                 num_layers=a["layers"], num_heads=8, dropout=0.1, cond_feature_dim=1103)
        renderers.copy_state(self.net, ck["model"], "motion student checkpoint")
        self.net.eval()
        self._noise = noise

    def setup(self, sampling_timesteps):
        pass

    def __call__(self, kp_cond, aud_cond, sampling_timesteps):
        import torch
        if sampling_timesteps != 1:
            raise ValueError(f"one-step PyTorch LMDM requires sampling_timesteps=1, got {sampling_timesteps}")
        x_T = torch.from_numpy(self._noise())
        t = torch.full((1,), T_MAX)
        with torch.no_grad():
            return self.net(x_T, torch.from_numpy(kp_cond), torch.from_numpy(aud_cond), t, cond_drop_prob=0).numpy()


class Avatar:
    """Avatar(source) registers the face once; speak(wav, out_mp4) renders a lip-synced video.

    source: a photo (~1-3 s setup), or a video (EXPERIMENTAL "dubbing": the video's own head motion is kept, mouth and expression
    follow the new audio; setup ~0.56 s per frame on M4 Pro; source frames are mirrored back and forth to cover the audio).

    detector: optional callable img_rgb -> (203, 2) crop landmarks (see detector.py). renderer: "auto" (default),
    "realtime", "full" or an experimental "onnx" / "onnx-<provider>" choice (see renderers.py).
    """

    def __init__(self, source, detector=None, renderer="auto", network_backend="auto"):
        self.kw = load_defaults()
        self.detect = detector
        self.renderer_choice = renderer
        self.network_backend = self._select_network_backend(network_backend, renderer)
        self._render, self.backend = None, None
        self._audio, self._motion, self._stitch = None, None, None
        self._networks = None
        self._noise = None
        self.info = self._register(str(source))

    @staticmethod
    def _select_network_backend(requested, renderer):
        selected = os.environ.get(NETWORK_BACKEND_ENV, requested).lower()
        if selected not in ("auto", "onnx", "torch"):
            raise ValueError(
                f"network_backend must be 'auto', 'onnx' or 'torch', not {selected!r} "
                f"(including {NETWORK_BACKEND_ENV})"
            )
        if selected != "auto":
            return selected
        if (renderer == "onnx" or renderer.startswith("onnx-") or
                (renderer in ("auto", "realtime") and renderers.apple_silicon())):
            return "onnx"
        if renderer in ("auto", "realtime") and not os.environ.get("AMPIXA_TH_ORT_FALLBACK"):
            from .onnx_renderer import qualified_windows_providers

            if qualified_windows_providers():
                return "onnx"
        if renderer != "full" and os.environ.get("AMPIXA_TH_ORT_FALLBACK"):
            if importlib.util.find_spec("tensorrt") is None:
                # No native NVIDIA renderer can run. Avoid allocating PyTorch GPU
                # buffers during registration ahead of a measured ORT fallback.
                return "onnx"
            try:
                renderers._torch()
            except (ImportError, OSError, RuntimeError) as exc:
                log.warning("PyTorch could not load for face registration: %s; using ONNX small networks", exc)
                return "onnx"
        return "torch"

    def _onnx_networks(self):
        if self._networks is None:
            from .onnx_runtime import Networks
            self._networks = Networks()
        return self._networks

    # ---- avatar setup ----
    def _load_frames(self, source):
        """RGB frames (even sizes, longest side <= max_size) and whether the source is a single image."""
        img = cv2.imread(source, cv2.IMREAD_COLOR)
        if img is not None:
            frames, is_image = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)], True
        else:
            try:
                reader = imageio.get_reader(source, "ffmpeg")
            except (OSError, ValueError) as e:
                raise ValueError(f"cannot read {source} as an image or a video: {e}") from e
            try:
                fps = reader.get_meta_data().get("fps")
                frames = [f for f in reader]
            finally:
                reader.close()
            if not frames:
                raise ValueError(f"{source} contains no video frames")
            if fps and abs(fps - FPS) > 0.5:
                log.warning("%s is %.2f fps; frames are used one per output frame at %d fps (motion speed changes)",
                            source, fps, FPS)
            is_image = False
        h, w = frames[0].shape[:2]
        s = min(1.0, self.kw["max_size"] / max(h, w))
        nh, nw = int(round(h * s)), int(round(w * s))
        nh, nw = nh - nh % 2, nw - nw % 2  # even sizes for yuv420p
        if (nh, nw) != (h, w):
            frames = [cv2.resize(f, (nw, nh)) for f in frames]
        return frames, is_image

    def _register(self, source):
        frames, is_image = self._load_frames(source)
        torch = me = ae = None
        dev = "cpu"
        if self.network_backend == "torch":
            try:
                import torch
                from .nets.appearance_feature_extractor import AppearanceFeatureExtractor
                from .nets.motion_extractor import MotionExtractor
            except ImportError as exc:
                raise ImportError("the PyTorch network backend requires ampixa-talkinghead[torch]") from exc
            dev = renderers.torch_device()
            me = MotionExtractor()
            renderers.load_state_into(me, weights.path("common/motion_extractor.pth"))
            me.eval()
            ae = AppearanceFeatureExtractor()
            renderers.load_state_into(ae, weights.path("common/appearance_extractor.pth"))
            ae = ae.to(dev).eval()
        info = {k: [] for k in ("x_s_info_lst", "f_s_lst", "M_c2o_lst", "eye_open_lst", "eye_ball_lst")}
        face, lmk, eyes = FaceLandmarks(), None, None
        try:
            for j, img in enumerate(frames):
                # the crop is re-detected on every frame; on a miss the previous frame's landmarks are reused
                found = (self.detect or face.crop_landmarks)(img)
                if found is not None and len(found):
                    lmk = np.asarray(found, dtype=np.float32)
                elif lmk is None:
                    raise ValueError(f"no usable frontal face found in {source}" + ("" if is_image else f" (frame {j})")
                                     + " (MediaPipe face landmarker found no face)")
                else:
                    log.warning("frame %d: no face found, reusing the previous frame's crop", j)
                crop = crop_image(img, lmk, dsize=512, scale=self.kw["crop_scale"], vx_ratio=self.kw["crop_vx_ratio"],
                                  vy_ratio=self.kw["crop_vy_ratio"], flag_do_rot=self.kw["crop_flag_do_rot"], pt_crop_flag=False)
                img_crop = crop["img_crop"]
                mesh = face.mesh(img_crop)
                if mesh is not None:
                    if is_image:
                        # The aligned crop is square, so the two normalized 2-D distances share a scale.
                        lip_gap = np.linalg.norm(mesh[13, :2] - mesh[14, :2])
                        mouth_width = np.linalg.norm(mesh[61, :2] - mesh[291, :2])
                        if mouth_width > 0 and lip_gap >= 0.12 * mouth_width:
                            log.warning("The mouth may not fully close; use a closed-mouth photo.")
                    attr = EyeAttrUtilsByMP(mesh[None])
                    eyes = (attr.LR_open().reshape(-1, 2), attr.LR_ball_move().reshape(-1, 6))
                elif eyes is None:
                    raise ValueError(f"no face found in the aligned crop of {source} (eye state); is the face occluded?")
                rgb256 = cv2.resize(img_crop, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                x_np = rgb256.transpose(2, 0, 1)[None].copy()
                if self.network_backend == "onnx":
                    kp, f_s = self._onnx_networks().extract_source(x_np)
                else:
                    x = torch.from_numpy(x_np)
                    with torch.no_grad():
                        # Motion extraction deliberately preserves the historical fp16 LayerNorm overflow.
                        with torch.autocast("cpu", dtype=torch.float16):
                            pred = me(x)
                        with torch.autocast(dev, dtype=torch.float16, enabled=dev != "cpu"):
                            f_s = ae(x.to(dev)).float().cpu().numpy()
                    kp = {
                        k: v.float().numpy()
                        for k, v in zip(("pitch", "yaw", "roll", "t", "exp", "scale", "kp"), pred)
                    }
                kp["exp"], kp["kp"] = kp["exp"].reshape(1, -1), kp["kp"].reshape(1, -1)
                info["x_s_info_lst"].append(kp)
                info["f_s_lst"].append(f_s if is_image else f_s.astype(np.float16))  # video: 4 MB/frame instead of 8
                info["M_c2o_lst"].append(crop["M_c2o"])
                info["eye_open_lst"].append(eyes[0])
                info["eye_ball_lst"].append(eyes[1])
        finally:
            face.close()
        del me, ae
        gc.collect()
        if self.network_backend == "onnx":
            self._onnx_networks().release("motion_extractor", "appearance")
        elif dev == "mps":  # the MPS caching allocator otherwise keeps the freed setup models resident
            torch.mps.empty_cache()
        info["sc"] = info["x_s_info_lst"][0]["kp"].flatten()
        if len(frames) > 1 and self.kw["smo_k_s"] > 1:
            info["x_s_info_lst"] = smooth_x_s_info_lst(info["x_s_info_lst"], smo_k=self.kw["smo_k_s"])
        info["is_image_flag"], info["img_rgb_lst"] = is_image, frames
        return info

    # ---- speak ----
    def speak(self, audio, out, emotion=None, head_motion=None, gestures=None, seed=1):
        """Render `audio` (any format librosa reads; resampled to 16 kHz) to the mp4 `out`. Returns out as a Path.

        emotion: None (the default expression sequence), one of EMOTIONS, or an int 0-7.
        head_motion: head-movement strength around the source pose (0 = still, 1.5 = livelier). Default: 1 for a photo,
                     0 for a video (keeps the video's own head motion).
        gestures: None, "auto" (nods / tilts from speech prosody) or a list of
                  {"t": seconds, "type": "nod"|"double_nod"|"shake"|"tilt"|"look_left"|"look_right"|"look_up",
                   "dur": seconds, "amp": degrees}.
        seed: motion sampling seed (same seed + inputs = same video).
        """
        if head_motion is None:
            head_motion = 1.0 if self.info["is_image_flag"] else 0.0
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        wav, _ = librosa.load(str(audio), sr=SR)
        if len(wav) == 0:
            raise ValueError(f"{audio} contains no audio")
        n = math.ceil(len(wav) / SR * FPS)
        feat = self._audio_features(wav, n)
        self._reset_motion(seed)
        motion = self._motion_seq(feat, _emotion(emotion, self.kw["emo"]))
        t1 = time.perf_counter()
        spec = []
        if gestures == "auto":
            spec = auto_gestures(str(audio), 1.0, seed=seed)
        elif gestures:
            spec = list(gestures)
        stats = self._render_video(motion, n, gesture_offsets(spec, len(motion)), head_motion, out, str(audio))
        log.info("speak: %d frames, audio+motion %.1f s, render %.1f s (%.1f ms/frame loop, %s)", n, t1 - t0,
                 stats["render_s"], stats["ms_per_frame"], self.backend)
        self.last_stats = {"frames": n, "audio_motion_s": round(t1 - t0, 2), **stats, "backend": self.backend,
                           "renderer_attempts": list(self._render.attempts)}
        return out

    def stream(self, on_frame=None, emotion=None, head_motion=None, seed=1):
        """Start live rendering from a photo: push 16 kHz mono speech as it arrives and get 25 fps frames back about
        0.6 s behind the audio. See live.LiveStream. One stream or speak() call per Avatar at a time."""
        from .live import LiveStream
        return LiveStream(self, on_frame=on_frame, emotion=emotion, head_motion=head_motion, seed=seed)

    def _reset_motion(self, seed):
        _seed(seed)
        noise_rng = np.random.default_rng(seed)
        self._noise = lambda: noise_rng.standard_normal((1, 80, 265), dtype=np.float32)
        if self._motion is None:
            if self.network_backend == "onnx":
                from .onnx_runtime import OneStepMotion
                self._motion = OneStepMotion(self._onnx_networks(), lambda: self._noise())
            else:
                self._motion = _TorchOneStepMotion(lambda: self._noise())

    def _renderer(self):
        if self._render is None:
            self._render, self.backend = renderers.create(self.renderer_choice)
        return self._render

    def _stitcher(self, head_motion, n):
        """MotionStitch for `n` frames (-1: unknown length, as in a live stream)."""
        kw, info = self.kw, self.info
        if self._stitch is None:
            if self.network_backend == "onnx":
                self._stitch = self._onnx_networks().stitch
            else:
                try:
                    import torch
                    from .nets.stitching_network import StitchingNetwork
                except ImportError as exc:
                    raise ImportError("the PyTorch network backend requires ampixa-talkinghead[torch]") from exc
                st = StitchingNetwork()
                sd = torch.load(weights.path("common/stitch_network.pth"), map_location="cpu", weights_only=True)["retarget_shoulder"]
                st.load_state_dict({k.replace("module.", ""): v.float() for k, v in sd.items()})
                st.eval()

                def stitch(kp_s, kp_d):
                    with torch.no_grad():
                        return st(torch.from_numpy(kp_s), torch.from_numpy(kp_d)).numpy()

                self._stitch = stitch
        ctrl = dict(kw["overall_ctrl_info"])
        if head_motion != 1.0:
            ctrl["pose_gain"] = float(head_motion)
        ms = MotionStitch(self._stitch)
        ms.setup(N_d=kw["N_d"], use_d_keys=kw["use_d_keys"], relative_d=kw["relative_d"], drive_eye=kw["drive_eye"],
                 delta_eye_arr=kw["delta_eye_arr"], delta_eye_open_n=kw["delta_eye_open_n"],
                 fade_out_keys=tuple(kw["fade_out_keys"]), fade_type=kw["fade_type"], flag_stitching=kw["flag_stitching"],
                 is_image_flag=info["is_image_flag"], x_s_info=info["x_s_info_lst"][0], d0=None, ch_info=kw["ch_info"],
                 overall_ctrl_info=ctrl)
        ms.set_Nd(n)
        return ms

    def _audio_features(self, wav, n):
        if self.network_backend == "onnx":
            return self._onnx_networks().audio_features(wav, n)
        try:
            import torch
        except ImportError as exc:
            raise ImportError("the PyTorch network backend requires ampixa-talkinghead[torch]") from exc
        if self._audio is None:
            try:
                from .nets.hubert_student import Student
            except ImportError as exc:
                raise ImportError("the PyTorch network backend requires ampixa-talkinghead[torch]") from exc
            ck = torch.load(weights.path("common/hubert_student.pt"), map_location="cpu", weights_only=True)
            a = ck["args"]
            m = Student(d=a["d"], layers=a["layers"], ff=a["ff"])
            renderers.copy_state(m, ck["model"], "HuBERT student checkpoint")
            self._audio = m.eval()
        y = np.pad(wav, (0, max(0, n * HOP25 + 400 - len(wav))))
        with torch.no_grad():
            return self._audio(torch.from_numpy(y.astype(np.float32))[None], n)[0].float().numpy()

    def _motion_seq(self, aud_feat, emo):
        kw = self.kw
        ch = ConditionHandler(use_emo=True, use_sc=True, use_eye_open=True, use_eye_ball=True, seq_frames=80)
        # ch_info (template source) is used as shipped: the accepted lip-sync numbers were measured with it
        ch.setup(self.info, emo, eye_f0_mode=kw["eye_f0_mode"], ch_info=kw["ch_info"])
        a2m = Audio2Motion(self._motion)
        a2m.setup(ch.x_s_info_0, overlap_v2=kw["overlap_v2"], fix_kp_cond=kw["fix_kp_cond"],
                  fix_kp_cond_dim=kw["fix_kp_cond_dim"], sampling_timesteps=1, online_mode=False,
                  v_min_max_for_clip=kw["v_min_max_for_clip"], smo_k_d=kw["smo_k_d"])
        cond = ch(aud_feat, 0)
        n, res = len(cond), None
        for idx in range(0, n, a2m.valid_clip_len):
            c = cond[idx:idx + a2m.seq_frames][None]
            if c.shape[1] < a2m.seq_frames:
                c = np.concatenate([c, np.stack([c[:, -1]] * (a2m.seq_frames - c.shape[1]), 1)], 1)
            res = a2m(c, res)
        res = a2m._smo(res[:, :n], 0, n)
        return a2m.cvt_fmt(res)

    def _render_video(self, motion, n, gest, head_motion, out, audio):
        info = self.info
        self._renderer()
        ms = self._stitcher(head_motion, n)

        video = out.with_name(out.stem + ".video.mp4")
        photo = info["is_image_flag"]
        comp = Compositor(video, [(info["img_rgb_lst"][0], info["M_c2o_lst"][0])] if photo else [])
        render, n_src = self._render, len(info["x_s_info_lst"])
        f_s_lst = info["f_s_lst"]
        t0 = time.perf_counter()
        try:
            batch = render.batch
            for first in range(0, len(motion), batch):
                ids = range(first, min(first + batch, len(motion)))
                kp = [ms(info["x_s_info_lst"][_mirror_index(i, n_src)], motion[i], **gest[i]) for i in ids]
                src = [_mirror_index(i, n_src) for i in ids]
                # photo: the same fp32 object every batch, so renderers keep it on the device; video: fp16 -> fp32 per frame
                f_s = [f_s_lst[0]] * len(src) if photo else [f_s_lst[k].astype(np.float32) for k in src]
                imgs = render(f_s, np.concatenate([k[0] for k in kp]).astype(np.float32),
                              np.concatenate([k[1] for k in kp]).astype(np.float32))
                for k, img in zip(src, imgs):
                    comp.composite(k, img, None if photo else (info["img_rgb_lst"][k], info["M_c2o_lst"][k]))
            self.backend = render.backend
            loop_s = time.perf_counter() - t0
            comp.close()
        except BaseException:
            if render.active is None:
                self._render, self.backend = None, None
            try:
                comp.abort()
            except OSError:
                log.exception("could not finish cleaning up the failed compositor")
            try:
                video.unlink(missing_ok=True)
            except OSError:
                log.exception("could not remove incomplete compositor output %s", video)
            raise
        render_s = time.perf_counter() - t0
        try:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(video), "-i", audio,
                            "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                            "-metadata", "comment=AI-generated video (ampixa talkinghead, github.com/Ampixa/talkinghead)", str(out)],
                           check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"ffmpeg mux failed: {e.stderr.strip()}") from e
        finally:
            video.unlink(missing_ok=True)
        return {"render_s": round(render_s, 2), "ms_per_frame": round(1000 * loop_s / len(motion), 1)}
