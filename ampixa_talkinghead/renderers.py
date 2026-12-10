"""Renderers: (source features, source keypoints, driven keypoints) -> 512 px face crops.

Two renderers, several backends:
  realtime  slim warp + 2x channel-pruned decoder, distilled from the full renderer with a lip-sync loss
            Apple silicon -> Core ML; NVIDIA -> TensorRT (engines built from ONNX on first use, cached per GPU);
            PyTorch (mps / cuda / cpu) fallback. ONNX Runtime providers can be selected explicitly.
  full      distilled warp + the original decoder, PyTorch. Higher quality, slower than real time except on big GPUs.

Every renderer takes a batch of frames: f_s = list of B source volumes (1, 32, 16, 64, 64) float32 (the same object
repeated for a photo, so it is uploaded once), kp_s / kp_d (B, 21, 3) float32, B <= 4, and returns
(B, 3, 512, 512) float32 in [0, 1].
"""
import functools
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import weights

log = logging.getLogger(__name__)

BATCH = 4  # Core ML / TensorRT decoder batch (measured: batch 4 + child-process compositing = real time on M3/M4 Pro)
REALTIME_MS = 40.0  # 25 fps
NE_MIN_PSNR = 40.0  # decoder on the Neural Engine: M4 Pro 51 dB vs PyTorch fp32, M3 Pro 22 dB (wrong output)


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "this renderer requires PyTorch; install ampixa-talkinghead[torch] "
            "(ampixa-talkinghead[tensorrt] includes it)"
        ) from exc
    return torch


def _coreml_proxy():
    """Load only coremltools' native runtime bridge, not its converter stack.

    Importing the public package eagerly imports its converters and their optional dependencies. The bridge is the same
    extension MLModel uses internally. Resolve it from installed distribution metadata instead of assuming a
    site-packages layout. If an application imported coremltools first, reuse that registered extension type.
    """
    # Public MLModel imports this qualified name. Using a different extension name
    # initializes pybind11 a second time and breaks subsequent public predictions.
    bridge_name = "coremltools.libcoremlpython"
    for name in (bridge_name, "libcoremlpython"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "_MLModelProxy"):
            sys.modules.setdefault(bridge_name, module)
            return module._MLModelProxy

    try:
        distribution = importlib.metadata.distribution("coremltools")
    except importlib.metadata.PackageNotFoundError as e:
        raise ImportError("Core ML rendering requires coremltools") from e
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    candidates = [
        path for path in (distribution.files or ())
        if path.parent.name == "coremltools"
        and path.name.startswith("libcoremlpython")
        and path.name.endswith(suffixes)
    ]
    if len(candidates) != 1:
        raise ImportError(f"expected one coremltools runtime extension, found {len(candidates)}")
    extension = distribution.locate_file(candidates[0])
    spec = importlib.util.spec_from_file_location(bridge_name, extension)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the Core ML runtime extension at {extension}")
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except (ImportError, OSError) as e:
        raise ImportError(f"cannot load the Core ML runtime extension at {extension}: {e}") from e
    proxy = getattr(module, "_MLModelProxy", None)
    if proxy is None:
        raise ImportError(f"Core ML runtime extension at {extension} has no _MLModelProxy")
    sys.modules[bridge_name] = module
    return proxy


class _CoreMLModel:
    """Small inference-only wrapper over coremltools' native Core ML bridge."""

    def __init__(self, path, compute_units):
        try:
            self.proxy = _coreml_proxy()(str(path), compute_units, "", {}, None)
        except (TypeError, RuntimeError) as e:
            raise RuntimeError(f"cannot load Core ML model {path} on {compute_units}: {e}") from e

    def predict(self, inputs):
        try:
            if isinstance(inputs, list):
                return self.proxy.batchPredict(inputs)
            return self.proxy.predict(inputs, None)
        except (TypeError, RuntimeError) as e:
            raise RuntimeError(f"Core ML prediction failed: {e}") from e


def load_state(path):
    """State dict as float32. Handles the int8 weight-only format ({"__q8__": True, "q", "s", "f"}) and fp16 storage."""
    torch = _torch()
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and obj.get("__q8__"):
        out = {k: v.float() if torch.is_floating_point(v) else v for k, v in obj["f"].items()}
        for k, q in obj["q"].items():
            out[k] = q.float() * obj["s"][k].float().view(-1, *([1] * (q.dim() - 1)))
        return out
    return {k: v.float() if torch.is_tensor(v) and torch.is_floating_point(v) else v for k, v in obj.items()}


def copy_state(module, state, description="checkpoint"):
    """Validate and copy a state dict one tensor at a time, without materialising a second converted state dict."""
    torch = _torch()
    targets = module.state_dict()
    expected, supplied = set(targets), set(state)
    missing, unexpected = sorted(expected - supplied), sorted(supplied - expected)
    if missing or unexpected:
        raise RuntimeError(f"invalid {description}: missing keys {missing}; unexpected keys {unexpected}")
    with torch.no_grad():
        for key, target in targets.items():
            source = state[key]
            if not torch.is_tensor(source):
                raise TypeError(f"invalid {description}: {key!r} is {type(source).__name__}, not a tensor")
            if source.shape != target.shape:
                raise RuntimeError(f"invalid {description}: {key!r} has shape {tuple(source.shape)}, "
                                   f"expected {tuple(target.shape)}")
            source = source.float() if torch.is_floating_point(source) else source
            target.copy_(source)


def load_state_into(module, path):
    """Load fp16 or int8 weight-only storage directly into a module, converting only one tensor at a time."""
    torch = _torch()
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or not obj.get("__q8__"):
        copy_state(module, obj, str(path))
        return
    quantized, scales, full = obj["q"], obj["s"], obj["f"]
    overlap = set(quantized) & set(full)
    if overlap:
        raise RuntimeError(f"invalid quantized checkpoint {path}: duplicate keys {sorted(overlap)}")
    targets = module.state_dict()
    supplied = set(quantized) | set(full)
    missing, unexpected = sorted(set(targets) - supplied), sorted(supplied - set(targets))
    if missing or unexpected:
        raise RuntimeError(f"invalid quantized checkpoint {path}: missing keys {missing}; unexpected keys {unexpected}")
    with torch.no_grad():
        for key, target in targets.items():
            if key in quantized:
                q, scale = quantized[key], scales.get(key)
                if scale is None:
                    raise RuntimeError(f"invalid quantized checkpoint {path}: {key!r} has no scale")
                source = q.float() * scale.float().view(-1, *([1] * (q.dim() - 1)))
            else:
                source = full[key]
                source = source.float() if torch.is_floating_point(source) else source
            if source.shape != target.shape:
                raise RuntimeError(f"invalid quantized checkpoint {path}: {key!r} has shape {tuple(source.shape)}, "
                                   f"expected {tuple(target.shape)}")
            target.copy_(source)


def build_warp(a):
    from .nets.warping_network import WarpingNetwork
    return WarpingNetwork(dense_motion_params={"block_expansion": a["be"], "max_features": a["mf"],
                                               "num_blocks": a.get("nb", 5), "mask_k": a.get("mask_k", 7),
                                               "motion_down": a.get("motion_down", 1)})


def build_decoder(a):
    from .nets.spade_generator import SPADEDecoder
    return SPADEDecoder(n_middle=a["n_middle"], **{k: a[k] for k in ("mid_ch", "up0_ch", "out_channels", "spade_hidden",
                                                                      "spectral") if k in a})


def torch_device(attempts=None):
    torch = _torch()
    reason = "PyTorch reports no available CUDA device"
    if torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability()
            arches = torch.cuda.get_arch_list()
            # For older GPUs, rule out incompatible wheels before creating CUDA
            # allocations. Newer families include renamed capabilities (10.1/11.0)
            # and family-specific targets. Let the driver test these directly.
            supported = not arches or major >= 10
            for arch in arches:
                match = re.fullmatch(r"(sm|compute)_(\d+)(\d)([af]?)", arch)
                if match is None:
                    supported = True
                    break
                target = int(match[2]), int(match[3])
                if match[4]:
                    supported |= target == (major, minor)
                else:
                    supported |= target <= (major, minor) and (match[1] == "compute" or target[0] == major)
            if supported:
                torch.ones(1, device="cuda").add_(1).item()
                return "cuda"
            reason = f"PyTorch wheel has {arches}, cannot execute sm_{major}{minor}"
        except (RuntimeError, OSError) as exc:
            reason = f"PyTorch CUDA kernel probe failed: {exc}"
        log.warning("%s; bypassing torch CUDA and TensorRT", reason)
    if attempts is not None:
        attempts.append({"backend": "torch-cuda", "status": "skipped", "reason": reason})
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TorchRenderer:
    def __init__(self, kind, device):
        torch = _torch()
        self.device, self.kind = device, kind
        if kind == "realtime":
            ck = torch.load(weights.path("realtime/renderer.pt"), map_location="cpu", weights_only=True)
            warp, dec = build_warp(ck["warp_args"]), build_decoder(ck["dec_args"])
            warp.load_state_dict({k: v.float() for k, v in ck["warp"].items()})
            dec.load_state_dict({k: v.float() for k, v in ck["dec"].items()})
        elif kind == "full":
            from .nets.spade_generator import SPADEDecoder
            ck = torch.load(weights.path("full/warp_student.pt"), map_location="cpu", weights_only=True)
            warp, dec = build_warp(ck["args"]), SPADEDecoder()
            warp.load_state_dict({k: v.float() for k, v in ck["model"].items()})
            dec.load_state_dict(load_state(weights.path("full/decoder.pth")))
        else:
            raise ValueError(f"unknown renderer {kind!r}")
        self.warp, self.dec = warp.to(device).eval(), dec.to(device).eval()
        self.batch = BATCH if device != "cpu" else 1
        self._fs = (None, None)

    def _volumes(self, f_s):
        torch = _torch()
        if all(f is f_s[0] for f in f_s):  # photo: move its features to the device once
            if self._fs[0] is not f_s[0]:
                self._fs = (f_s[0], torch.from_numpy(f_s[0]).to(self.device))
            return self._fs[1].expand(len(f_s), *f_s[0].shape[1:])
        return torch.from_numpy(np.concatenate(f_s)).to(self.device)  # video: one volume per frame

    def __call__(self, f_s, kp_s, kp_d):
        torch = _torch()
        with torch.no_grad():
            fs = self._volumes(f_s)
            # fp16 autocast only on GPUs: on CPU fp16 convs are far slower than fp32
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.device in ("cuda", "mps")):
                feat = self.warp(fs, torch.from_numpy(kp_s).to(self.device), torch.from_numpy(kp_d).to(self.device))
                img = self.dec(feat)
        return img.float().clamp(0, 1).cpu().numpy()


WARP_UNITS = ("ALL", "CPU_AND_GPU")
DECODER_UNITS = ("CPU_AND_NE", "ALL", "CPU_AND_GPU")
TIMED_CALLS = 2  # per setting, after the first (checked) prediction
# The fastest setting per chip, macOS version and model file, so only the first load on a machine times them all.
# Delete the file to time again.
COREML_UNITS_CACHE = Path.home() / ".cache" / "ampixa_talkinghead" / "coreml_units.json"


def _seconds_per_call(model, feed, calls=TIMED_CALLS):
    t = time.perf_counter()
    for _ in range(calls):
        model.predict(feed)
    return (time.perf_counter() - t) / calls


def _coreml_cache_key(path):
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        chip = ""
    manifest = Path(path) / "Manifest.json"
    model = hashlib.sha256(manifest.read_bytes()).hexdigest()[:12] if manifest.is_file() else "?"
    return f"{chip or platform.machine()} | macOS {platform.mac_ver()[0]} | {Path(path).name} {model}"


def _read_units_cache():
    try:
        return json.loads(COREML_UNITS_CACHE.read_text())
    except (OSError, ValueError):
        return {}


def _write_units_cache(key, entry):
    cache = _read_units_cache()
    cache[key] = entry
    try:
        COREML_UNITS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = COREML_UNITS_CACHE.with_name(f"{COREML_UNITS_CACHE.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache, indent=1, sort_keys=True))
        tmp.replace(COREML_UNITS_CACHE)
    except OSError as exc:
        log.warning("could not save the Core ML compute-unit choice to %s: %s", COREML_UNITS_CACHE, exc)


def _fastest_coreml(name, path, settings, feed, check=None):
    """Return (model, units) for the fastest compute-unit setting of the Core ML model at `path`.

    A setting is skipped if it fails to load or predict, or if `check(units, output)` returns a reason. The first load
    on a machine times every remaining setting and caches the winner; later loads reuse it after the same check."""
    key = _coreml_cache_key(path)
    cached = _read_units_cache().get(key, {}).get("units")
    if cached in settings:
        try:
            model = _CoreMLModel(path, cached)
            reason = check(cached, model.predict(feed)) if check else None
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        if reason is None:
            log.info("Core ML %s on %s (cached choice)", name, cached)
            return model, cached
        log.warning("Core ML %s: cached choice %s rejected (%s); timing every setting again", name, cached, reason)
    failures, first_error, timed = [], None, {}
    for units in settings:
        try:
            model = _CoreMLModel(path, units)
            reason = check(units, model.predict(feed)) if check else None
            if reason is None:
                timed[units] = (_seconds_per_call(model, feed), model)
        except Exception as exc:
            if first_error is None:
                first_error = exc
            reason = f"{type(exc).__name__}: {exc}"
        if reason is not None:
            failures.append(f"{units}: {reason}")
            log.warning("Core ML %s rejected %s: %s", name, units, reason)
    if not timed:
        raise RuntimeError(f"Core ML {name} failed on every compute unit: " + "; ".join(failures)) from first_error
    units = min(timed, key=lambda u: timed[u][0])
    ms = {u: round(s * 1000, 1) for u, (s, _) in timed.items()}
    log.info("Core ML %s on %s (%s ms/frame)", name, units, ", ".join(f"{u} {v}" for u, v in ms.items()))
    _write_units_cache(key, {"units": units, "ms_per_frame": ms})
    return timed[units][1], units


class CoreMLRenderer:
    """Each network runs on whichever compute-unit setting is fastest, timed on the first load on a machine and then
    cached (COREML_UNITS_CACHE). The best setting depends on the chip and macOS version: on M4 Pro the warp is fastest
    on ALL and the decoder on CPU_AND_NE, while on M5 Max with macOS 27 the warp takes about 203 ms/frame on ALL and
    17 ms on CPU_AND_GPU, and the decoder 16.9 ms on CPU_AND_NE and 7.6 ms on CPU_AND_GPU. Decoder settings whose
    output fails a check against a stored PyTorch reference are skipped (on macOS 14 and M3 Pro the Neural Engine
    output is wrong)."""

    batch = BATCH

    def __init__(self):
        rng = np.random.default_rng(0)
        kp = (rng.random((1, 21, 3)) * 2 - 1).astype(np.float32)
        warp_feed = {"f_s": rng.standard_normal((1, 32, 16, 64, 64)).astype(np.float32), "kp_s": kp, "kp_d": kp}
        self.warp, self.warp_units = _fastest_coreml("warp", weights.path("coreml/warp.mlpackage"), WARP_UNITS,
                                                     warp_feed)
        with np.load(weights.path("coreml/decoder_ref.npz")) as ref:
            x = np.random.default_rng(int(ref["seed"])).standard_normal((1, 256, 64, 64)).astype(np.float32)
            y = ref["img"].astype(np.float32)
        psnr = {}

        def matches_reference(units, out):
            got = next(iter(out.values()))
            psnr[units] = 10 * np.log10(1.0 / max(float(np.mean((got - y) ** 2)), 1e-12))
            if psnr[units] < NE_MIN_PSNR:
                return f"{psnr[units]:.1f} dB vs reference (minimum {NE_MIN_PSNR:.0f} dB)"
            return None

        self.decoder, self.decoder_units = _fastest_coreml("decoder", weights.path("coreml/decoder.mlpackage"),
                                                           DECODER_UNITS, {"feat": x}, matches_reference)
        self.decoder_psnr = psnr[self.decoder_units]
        log.info("Core ML decoder output %.1f dB vs reference", self.decoder_psnr)

    def __call__(self, f_s, kp_s, kp_d):
        feeds = [{"f_s": f_s[i], "kp_s": kp_s[i:i + 1], "kp_d": kp_d[i:i + 1]} for i in range(len(kp_s))]
        feats = self.warp.predict(feeds)
        outs = self.decoder.predict([{"feat": next(iter(f.values()))} for f in feats])
        return np.concatenate([next(iter(o.values())) for o in outs], 0)


class TensorRTRenderer:
    """TensorRT engines built from onnx/{warp_b1,decoder_b4}.onnx on first use, cached per GPU + TensorRT version.
    Run end to end on an RTX 3050 Ti laptop (TensorRT 11.5, 2026-11-27): networks 25.7 ms/frame, render loop
    40.0-40.5 ms/frame; output within 42.4 dB of the Core ML path, same SyncNet LSE-C within 0.13."""

    batch = BATCH

    def __init__(self):
        import tensorrt as trt
        torch = _torch()
        self.torch = torch
        self.trt = trt
        gpu = re.sub(r"[^A-Za-z0-9]+", "_", torch.cuda.get_device_name())
        cache = Path.home() / ".cache" / "ampixa_talkinghead" / "tensorrt" / f"{gpu}_trt{trt.__version__}"
        cache.mkdir(parents=True, exist_ok=True)
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.warp = self._engine(weights.path("onnx/warp_b1.onnx"), cache)
        self.decoder = self._engine(weights.path("onnx/decoder_b4.onnx"), cache)
        self.stream = torch.cuda.Stream()
        self._fs = (None, None)

    def _engine(self, onnx_path, cache):
        torch = self.torch
        trt = self.trt
        data = onnx_path.read_bytes()
        engine_path = cache / f"{onnx_path.stem}_{hashlib.sha256(data).hexdigest()[:12]}.engine"  # rebuilt if weights change
        if not engine_path.exists():
            log.info("building TensorRT engine %s (one-time, a few minutes)", engine_path.name)
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            # TensorRT >= 11 is strongly typed only (precision comes from the ONNX); older versions need the FP16 flag
            strong = not hasattr(trt.BuilderFlag, "FP16")
            net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if strong else 0)
            parser = trt.OnnxParser(net, logger)
            if not parser.parse(data):
                raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            cfg = builder.create_builder_config()
            cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
            if not strong:
                cfg.set_flag(trt.BuilderFlag.FP16)
            blob = builder.build_serialized_network(net, cfg)
            if blob is None:
                raise RuntimeError(f"TensorRT engine build failed for {onnx_path.name} (see log above)")
            tmp = engine_path.with_suffix(".tmp")
            tmp.write_bytes(bytes(blob))
            tmp.replace(engine_path)  # atomic: an interrupted build never leaves a truncated engine behind
        engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if engine is None:
            raise RuntimeError(f"cannot load TensorRT engine {engine_path} (delete it to rebuild)")
        ctx = engine.create_execution_context()
        bufs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            bufs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), dtype=torch.float32, device="cuda")
            ctx.set_tensor_address(name, bufs[name].data_ptr())
        return ctx, bufs

    def _run(self, eng, **inputs):
        ctx, bufs = eng
        for k, v in inputs.items():
            bufs[k].copy_(v)
        if not ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execute failed")
        return bufs

    def __call__(self, f_s, kp_s, kp_d):
        torch = self.torch
        n = len(kp_s)
        with torch.no_grad():
            with torch.cuda.stream(self.stream):
                feats = torch.zeros((BATCH, 256, 64, 64), device="cuda")  # decoder engine is fixed at batch 4: pad
                for i in range(n):
                    if self._fs[0] is not f_s[i]:  # photo: uploaded once; video: once per frame
                        self._fs = (f_s[i], torch.from_numpy(f_s[i]).cuda())
                    out = self._run(self.warp, f_s=self._fs[1], kp_s=torch.from_numpy(kp_s[i:i + 1]).cuda(),
                                    kp_d=torch.from_numpy(kp_d[i:i + 1]).cuda())
                    feats[i] = out["feat"][0]
                img = self._run(self.decoder, feat=feats)["img"][:n].clamp(0, 1).cpu()
        self.stream.synchronize()
        return img.numpy()


def apple_silicon():
    return platform.system() == "Darwin" and platform.machine() == "arm64"


class _RendererChain:
    """Retry the same uncommitted batch before the compositor receives any frames."""

    def __init__(self, renderer):
        self.attempts = []
        self.active = None
        self._candidates = self._choices(renderer)
        self._advance()

    def _choices(self, renderer):
        from .onnx_renderer import PROVIDERS, OnnxRenderer, qualified_windows_providers, ranked

        explicit = renderer == "onnx" or renderer.startswith("onnx-")
        if not explicit and renderer not in ("auto", "realtime", "full"):
            raise ValueError(f"unknown renderer {renderer!r}")
        fallback = os.environ.get("AMPIXA_TH_ORT_FALLBACK", "").strip()
        if fallback and fallback != "auto" and fallback not in PROVIDERS:
            raise ValueError(f"unknown AMPIXA_TH_ORT_FALLBACK {fallback!r}")

        def onnx_choices(choice):
            if choice == "auto":
                names = ranked(PROVIDERS, self.attempts)
            elif choice in PROVIDERS:
                names = (choice,) if choice == "cpu" else (choice, "cpu")
            else:
                raise ValueError(f"unknown ONNX renderer {choice!r}")
            for name in names:
                yield f"onnx-{name}", functools.partial(OnnxRenderer, name)

        if explicit:
            choice = "auto" if renderer == "onnx" else renderer.removeprefix("onnx-")
            yield from onnx_choices(choice)
            renderer = "realtime"

        apple = apple_silicon()
        if apple and renderer != "full":
            yield "coreml", CoreMLRenderer
        if not explicit and not fallback and renderer != "full" and not apple:
            qualified = qualified_windows_providers()
            if qualified:
                self.attempts.append({"backend": "tensorrt", "status": "skipped", "reason": "PyTorch is not installed"})
                for name in ranked(qualified, self.attempts):
                    yield f"onnx-{name}", functools.partial(OnnxRenderer, name)
        try_fallback = bool(fallback and not explicit and renderer != "full")
        missing_tensorrt = try_fallback and not apple and importlib.util.find_spec("tensorrt") is None
        if missing_tensorrt:
            # Probing PyTorch CUDA creates a device context. On a 4 GB GPU it can
            # compete with ORT even though there is no TensorRT engine to try.
            reason = "TensorRT is not installed"
            self.attempts.append({"backend": "tensorrt", "status": "skipped", "reason": reason})
            log.warning("%s; trying the opted-in ONNX renderer", reason)
            yield from onnx_choices(fallback)
        try:
            dev = torch_device(self.attempts)
        except (ImportError, RuntimeError, OSError) as exc:
            if not try_fallback:
                raise
            self._failed("torch", "device discovery", exc)
            dev = None
        if dev == "cuda" and renderer != "full" and not missing_tensorrt:
            yield "tensorrt", TensorRTRenderer
        if try_fallback and not missing_tensorrt:
            yield from onnx_choices(fallback)
        if dev is None:
            return
        kind = "full" if renderer == "full" or (renderer == "auto" and not apple and dev != "cuda") else "realtime"
        yield f"torch-{dev}", functools.partial(TorchRenderer, kind, dev)
        if dev != "cpu":
            yield "torch-cpu", functools.partial(TorchRenderer, kind, "cpu")

    def _advance(self):
        last_failure = None
        while True:
            try:
                name, factory = next(self._candidates)
            except (StopIteration, ImportError, RuntimeError, OSError) as exc:
                failures = [f"{a['backend']}: {a.get('error', a.get('probe_error'))}" for a in self.attempts
                            if "error" in a or "probe_error" in a]
                if isinstance(exc, StopIteration) and last_failure is not None:
                    cause = last_failure
                else:
                    cause = exc
                    if last_failure is not None:
                        cause.__context__ = last_failure
                raise RuntimeError(f"no usable renderer ({'; '.join(failures)}): {exc}") from cause
            try:
                self.active = factory()
            except (Exception, SystemExit) as exc:
                self._failed(name, "init", exc)
                # Keep the exception chain without retaining a half-loaded GPU engine.
                last_failure = exc.with_traceback(None)
                continue
            self.backend = name
            loaded = {"backend": name, "status": "loaded"}
            if getattr(self.active, "placement", None):
                loaded["kernels"] = self.active.placement
            self.attempts.append(loaded)
            return

    def _failed(self, name, stage, exc):
        self.active = None
        self.attempts.append({"backend": name, "stage": stage, "error": str(exc)})
        log.warning("%s renderer %s failed: %s; trying next backend", name, stage, exc)

    def __getattr__(self, name):
        # Preserve native renderer diagnostics such as decoder_units and decoder_psnr.
        return getattr(self.active, name)

    @property
    def batch(self):
        return self.active.batch

    def __call__(self, f_s, kp_s, kp_d):
        while True:
            try:
                size = self.batch
                if len(f_s) <= size:
                    return self.active(f_s, kp_s, kp_d)
                outputs = [self.active(f_s[i:i + size], kp_s[i:i + size], kp_d[i:i + size])
                           for i in range(0, len(f_s), size)]
                return np.concatenate(outputs)
            except (Exception, SystemExit) as exc:
                self._failed(self.backend, "run", exc)
            self._advance()


def create(renderer="auto"):
    """Create a renderer. Explicit onnx[-provider] choices opt into experimental providers."""
    chain = _RendererChain(renderer)
    return chain, chain.backend


def device_report(seconds=2.0, renderer="realtime"):
    """Time the render networks on this machine with random inputs (model load / engine build not included;
    paste-back and video encoding run in a separate process during speak() and are not included either).
    Returns tier, backend, renderer, ms_per_frame, device and backend selection attempts."""
    if seconds <= 0 or not np.isfinite(seconds):
        raise ValueError("seconds must be finite and positive")
    render, backend = create(renderer)
    rng = np.random.default_rng(0)
    f_s = [rng.standard_normal((1, 32, 16, 64, 64)).astype(np.float32)] * render.batch
    kp_s = rng.uniform(-0.6, 0.6, (render.batch, 21, 3)).astype(np.float32)
    kp_d = (kp_s + rng.normal(0, 0.03, kp_s.shape)).astype(np.float32)
    while True:
        render(f_s, kp_s, kp_d)  # warm up the selected backend
        backend = render.backend
        frames, t0 = 0, time.perf_counter()
        while frames == 0 or time.perf_counter() - t0 < seconds:
            render(f_s, kp_s, kp_d)
            if render.backend != backend:
                break
            frames += len(kp_s)
        else:
            ms = 1000 * (time.perf_counter() - t0) / frames
            break
    used = getattr(render.active, "kind", "realtime")
    return {"tier": "realtime" if used == "realtime" and ms <= REALTIME_MS else "offline", "backend": backend,
            "renderer": used, "ms_per_frame": round(ms, 1), "device": _device_name(backend), "attempts": render.attempts}


def _device_name(backend):
    if platform.system() == "Darwin":
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
        log.warning("sysctl failed (%s); reporting the platform name instead", r.stderr.strip())
    if backend not in ("tensorrt", "torch-cuda", "onnx-cuda"):
        return f"{platform.system()} {platform.machine()} ({backend})"
    try:
        torch = _torch()
        if torch.cuda.is_available():
            return torch.cuda.get_device_name()
    except (ImportError, OSError, RuntimeError) as exc:
        log.debug("cannot query PyTorch device name: %s", exc)
    return f"{platform.system()} {platform.machine()}"
