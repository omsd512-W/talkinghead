"""Live streaming tests with stand-in networks: no weights needed."""
import math
from pathlib import Path

import numpy as np
import pytest

import ampixa_talkinghead
from ampixa_talkinghead import live
from ampixa_talkinghead.avatar import HOP25
from ampixa_talkinghead.cli import main


def local_features(wav, n):
    """A stand-in audio network whose frame i depends only on samples i*640 .. i*640+1040, like the real one's
    receptive field is anchored to the frame. Pads like Avatar._audio_features."""
    y = np.pad(wav, (0, max(0, n * HOP25 + 400 - len(wav))))
    return np.stack([np.full(1024, y[i * HOP25:i * HOP25 + 1040].sum(), np.float32) for i in range(n)])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_chunked_features_match_the_whole_clip(seed):
    rng = np.random.default_rng(seed)
    wav = rng.standard_normal(int(rng.integers(5000, 40000))).astype(np.float32)
    chunks = live._ChunkedFeatures(local_features)
    got, i = [], 0
    while i < len(wav):
        step = int(rng.integers(1, 3000))
        out = chunks.push(wav[i:i + step])
        i += step
        if out is not None:
            got.append(out)
            # a frame is only computed once its right context has arrived
            assert (chunks.next + live.RIGHT) * HOP25 + 400 <= min(i, len(wav))
        assert len(chunks.buf) <= (live.LEFT + live.HOP + live.RIGHT + 1) * HOP25 + 400 + 3000
    got.append(chunks.end())
    got = np.concatenate([g for g in got if g is not None])
    n = math.ceil(len(wav) / HOP25)
    np.testing.assert_allclose(got, local_features(wav, n), rtol=1e-6)


class FakeRenderer:
    batch = 4

    def __init__(self, fail_on=None):
        self.calls, self.fail_on = [], fail_on

    def __call__(self, f_s, kp_s, kp_d):
        self.calls.append(len(f_s))
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise RuntimeError("renderer failed")
        return np.zeros((len(f_s), 3, 512, 512), np.float32)


class FakeAvatar:
    def __init__(self, renderer=None, photo=True):
        self.info = {"is_image_flag": photo, "x_s_info_lst": [None], "f_s_lst": [np.zeros(1, np.float32)],
                     "img_rgb_lst": [np.full((600, 520, 3), 7, np.uint8)], "M_c2o_lst": [np.eye(3)]}
        self.render = renderer or FakeRenderer()
        self.seed = None

    def _reset_motion(self, seed):
        self.seed = seed

    def _audio_features(self, wav, n):
        return np.zeros((n, 1024), np.float32)

    def _stitcher(self, head_motion, n):
        assert n == -1
        return lambda x_s_info, x_d: (np.zeros((1, 21, 3), np.float32), np.zeros((1, 21, 3), np.float32))

    def _renderer(self):
        return self.render


class FakeMotion:
    """One motion frame per feature frame, as the real online motion delivers over a whole stream."""

    def __init__(self, avatar, silence, emotion=None):
        assert silence.shape == (live.OVERLAP, 1024)

    def push(self, feat):
        return [{}] * len(feat)

    def end(self):
        return []


@pytest.fixture
def fake_motion(monkeypatch):
    monkeypatch.setattr(live, "_OnlineMotion", FakeMotion)


@pytest.mark.parametrize("samples", [1, 640, 641, 16000 * 3 + 123])
def test_stream_delivers_one_frame_per_40_ms_in_order(fake_motion, samples):
    got = []
    avatar = FakeAvatar()
    with live.LiveStream(avatar, on_frame=lambda i, frame: got.append((i, frame.shape)), seed=3) as stream:
        wav = np.zeros(samples, np.int16)
        for i in range(0, samples, 999):
            stream.push(wav[i:i + 999])
    assert [i for i, _ in got] == list(range(math.ceil(samples / HOP25)))
    assert {shape for _, shape in got} == {(600, 520, 3)}
    assert avatar.seed == 3
    assert avatar.render.calls[0] == 4 and max(avatar.render.calls) <= 4  # warm-up batch, then batches of <= 4


def test_stream_can_be_iterated(fake_motion):
    import threading

    stream = live.LiveStream(FakeAvatar())
    got = []
    reader = threading.Thread(target=lambda: got.extend(i for i, _ in stream))
    reader.start()
    stream.push(np.zeros(16000, np.float32))
    stream.end()
    stream.join()
    reader.join(5)
    assert got == list(range(25))


def test_stream_reports_pipeline_errors(fake_motion):
    stream = live.LiveStream(FakeAvatar(FakeRenderer(fail_on=2)))  # call 1 is the warm-up
    stream.push(np.zeros(16000, np.float32))
    stream.end()
    with pytest.raises(RuntimeError, match="renderer failed"):
        stream.join(5)
    with pytest.raises(RuntimeError, match="renderer failed"):
        stream.push(np.zeros(640, np.float32))


def test_stream_rejects_video_sources_and_stereo(fake_motion):
    with pytest.raises(ValueError, match="photo"):
        live.LiveStream(FakeAvatar(photo=False))
    stream = live.LiveStream(FakeAvatar())
    with pytest.raises(ValueError, match="mono"):
        stream.push(np.zeros((640, 2), np.float32))
    stream.end()
    stream.join(5)


def test_cli_stream_option(tmp_path, monkeypatch):
    class Avatar:
        backend = "test"

        def __init__(self, photo):
            pass

        def speak(self, audio, out):
            raise AssertionError("--stream must not use speak()")

    def speak_live(avatar, audio, out):
        Path(out).write_bytes(b"streamed")
        return {"frames": 215, "latency_ms_median": 570, "latency_ms_p95": 640, "latency_ms_max": 700}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ampixa_talkinghead, "Avatar", Avatar)
    monkeypatch.setattr(live, "speak_live", speak_live)
    assert main(["--example", "--stream", "-o", "demo.mp4"]) == 0
    assert Path("demo.mp4").read_bytes() == b"streamed"
