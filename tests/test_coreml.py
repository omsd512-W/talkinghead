"""Core ML interoperability tests use a tiny local model and never fetch weights."""
import subprocess
import sys

import pytest

from ampixa_talkinghead import renderers


@pytest.mark.skipif(not renderers.apple_silicon(), reason="requires the native Apple silicon Core ML runtime")
@pytest.mark.parametrize("first", ["talkinghead", "coremltools"])
def test_coreml_import_order(first, tmp_path):
    import coremltools as ct
    from coremltools.models import datatypes
    from coremltools.models.neural_network import NeuralNetworkBuilder

    builder = NeuralNetworkBuilder([("x", datatypes.Array(1))], [("y", datatypes.Array(1))])
    builder.add_activation("double", "LINEAR", "x", "y", [2.0, 0.0])
    path = tmp_path / "double.mlmodel"
    ct.utils.save_spec(builder.spec, str(path))

    # Each ordering needs a fresh interpreter. Exercise both public and native prediction in it.
    program = """
import sys
import numpy as np
from ampixa_talkinghead.renderers import _CoreMLModel

first, path = sys.argv[1:]
if first == "talkinghead":
    native = _CoreMLModel(path, "CPU_ONLY")
    assert "coremltools" not in sys.modules
import coremltools as ct
public = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
if first == "coremltools":
    native = _CoreMLModel(path, "CPU_ONLY")
for model in (public, native):
    np.testing.assert_array_equal(model.predict({"x": np.array([3.0])})["y"], [6.0])
"""
    subprocess.run([sys.executable, "-c", program, first, str(path)], check=True, timeout=90)


@pytest.fixture
def decoder_probe(monkeypatch, tmp_path):
    """Replace native inference with ordered per-unit outcomes. Use the real selection and PSNR check."""
    import numpy as np

    np.savez(tmp_path / "decoder_ref.npz", seed=1, img=np.zeros(1))
    monkeypatch.setattr(renderers.weights, "path", lambda name: tmp_path / name.split("/")[-1])
    monkeypatch.setattr(renderers, "apple_silicon", lambda: True)
    monkeypatch.setattr(renderers, "COREML_UNITS_CACHE", tmp_path / "coreml_units.json")
    attempts = []

    def inject(outcomes):
        class Model:
            def __init__(self, path, units):
                self.name, self.units, self.outcome = path.name, units, 0.0
                if path.name == "decoder.mlpackage":
                    attempts.append(units)
                    self.outcome = outcomes[units]
                    if isinstance(self.outcome, OSError):
                        raise self.outcome

            def predict(self, inputs):
                if isinstance(self.outcome, Exception):
                    raise self.outcome
                return {"img": np.array([self.outcome])}
        monkeypatch.setattr(renderers, "_CoreMLModel", Model)
        return attempts

    return inject


def test_decoder_retries_after_load_and_prediction_errors(decoder_probe, caplog):
    attempts = decoder_probe({"CPU_AND_NE": OSError("NE load failed"),
                              "ALL": RuntimeError("ALL prediction failed"), "CPU_AND_GPU": 0.0})
    renderer, backend = renderers.create()
    assert (backend, renderer.decoder_units) == ("coreml", "CPU_AND_GPU")
    assert attempts == ["CPU_AND_NE", "ALL", "CPU_AND_GPU"]
    assert "NE load failed" in caplog.text and "ALL prediction failed" in caplog.text


@pytest.mark.parametrize("ms, chosen", [
    # M5 Max, macOS 27: the warp on ALL keeps its heavy ops on the CPU; the GPU is faster for both networks.
    ({"warp ALL": 203.0, "warp CPU_AND_GPU": 17.0, "decoder CPU_AND_NE": 16.9, "decoder CPU_AND_GPU": 7.6},
     ("CPU_AND_GPU", "CPU_AND_GPU")),
    # A chip where the previous fixed choice is fastest keeps it.
    ({"warp ALL": 20.0, "warp CPU_AND_GPU": 25.0, "decoder CPU_AND_NE": 8.0, "decoder CPU_AND_GPU": 12.0},
     ("ALL", "CPU_AND_NE")),
])
def test_each_network_runs_on_its_fastest_setting(decoder_probe, monkeypatch, ms, chosen):
    attempts = decoder_probe({"CPU_AND_NE": 0.0, "ALL": 1.0, "CPU_AND_GPU": 0.0})  # ALL fails the reference check
    timed = []

    def seconds(model, feed):
        key = f"{model.name.split('.')[0]} {model.units}"
        timed.append(key)
        return ms[key] / 1000

    monkeypatch.setattr(renderers, "_seconds_per_call", seconds)
    renderer, backend = renderers.create()
    assert (backend, renderer.warp_units, renderer.decoder_units) == ("coreml", *chosen)
    assert attempts == ["CPU_AND_NE", "ALL", "CPU_AND_GPU"]
    assert sorted(timed) == sorted(ms)  # the decoder setting that failed the check is never timed
    assert renderer.decoder_psnr >= renderers.NE_MIN_PSNR


def _fake_timing(monkeypatch, ms):
    timed = []

    def seconds(model, feed):
        timed.append(f"{model.name.split('.')[0]} {model.units}")
        return ms.get(timed[-1], 50.0) / 1000

    monkeypatch.setattr(renderers, "_seconds_per_call", seconds)
    return timed


def test_later_loads_reuse_the_cached_choice_without_timing(decoder_probe, monkeypatch):
    decoder_probe({"CPU_AND_NE": 0.0, "ALL": 0.0, "CPU_AND_GPU": 0.0})
    timed = _fake_timing(monkeypatch, {"warp CPU_AND_GPU": 17.0, "decoder CPU_AND_GPU": 7.6})
    first, _ = renderers.create()
    assert len(timed) == 5
    second, _ = renderers.create()
    assert len(timed) == 5
    assert (second.warp_units, second.decoder_units) == (first.warp_units, first.decoder_units) == (
        "CPU_AND_GPU", "CPU_AND_GPU")


def test_cached_choice_that_fails_the_check_is_timed_again(decoder_probe, monkeypatch, caplog):
    decoder_probe({"CPU_AND_NE": 0.0, "ALL": 0.0, "CPU_AND_GPU": 0.0})
    _fake_timing(monkeypatch, {"decoder CPU_AND_NE": 5.0})
    assert renderers.create()[0].decoder_units == "CPU_AND_NE"
    decoder_probe({"CPU_AND_NE": 1.0, "ALL": 0.0, "CPU_AND_GPU": 0.0})  # e.g. after a macOS update broke the NE
    _fake_timing(monkeypatch, {"decoder ALL": 9.0, "decoder CPU_AND_GPU": 8.0})
    assert renderers.create()[0].decoder_units == "CPU_AND_GPU"
    assert "cached choice CPU_AND_NE rejected" in caplog.text
    assert renderers.create()[0].decoder_units == "CPU_AND_GPU"  # the new winner is cached


def test_decoder_preserves_errors_when_fallback_fails(decoder_probe, monkeypatch):
    original = OSError("NE load failed")
    attempts = decoder_probe({"CPU_AND_NE": original, "ALL": 1.0,
                              "CPU_AND_GPU": RuntimeError("GPU prediction failed")})

    def no_torch(attempts=None):
        raise ImportError("missing torch extra")

    monkeypatch.setattr(renderers, "torch_device", no_torch)
    with pytest.raises(RuntimeError) as failure:
        renderers.create()
    assert attempts == ["CPU_AND_NE", "ALL", "CPU_AND_GPU"]
    for detail in ("NE load failed", "0.0 dB", "GPU prediction failed", "missing torch extra"):
        assert detail in str(failure.value)
    fallback = failure.value.__cause__
    assert isinstance(fallback, ImportError)
    assert fallback.__context__.__cause__ is original
