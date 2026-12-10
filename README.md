# talkinghead

Turn one photo and a speech clip into a lip-synced talking-head video. English and Nepali, with a 172.9 MB model download for real-time rendering on Apple silicon.

**[ampixa.com/talkinghead](https://ampixa.com/talkinghead)** · [try it in your browser](https://ampixa.com/talkinghead/demo) · [weights on Hugging Face](https://huggingface.co/ampixa/talkinghead) · Apache-2.0

<p align="center"><a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/01_monalisa.mp4"><img src="https://raw.githubusercontent.com/Ampixa/talkinghead/main/docs/demo/01_monalisa.gif" width="15%" title="Mona Lisa · sanoTTS heart"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/02_napoleon.mp4"><img src="https://raw.githubusercontent.com/Ampixa/talkinghead/main/docs/demo/02_napoleon.gif" width="15%" title="Napoleon · sanoTTS hfc"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/03_pearl.mp4"><img src="https://raw.githubusercontent.com/Ampixa/talkinghead/main/docs/demo/03_pearl.gif" width="15%" title="Girl with a Pearl Earring · heart-nano"></a> <a href="https://ampixa.com/talkinghead/media/alisha_ne.mp4"><img src="https://raw.githubusercontent.com/Ampixa/talkinghead/main/docs/demo/04_alisha_rai_nepali.gif" width="15%" title="Alisha Rai · Nepali (FLEURS)"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/05_face15_english_male_2.mp4"><img src="https://raw.githubusercontent.com/Ampixa/talkinghead/main/docs/demo/05_face15_english_male_2.gif" width="15%" title="English (FLEURS)"></a> <a href="https://huggingface.co/ampixa/talkinghead/resolve/main/demo/clips/06_face04_nepali_male_1.mp4"><img src="https://raw.githubusercontent.com/Ampixa/talkinghead/main/docs/demo/06_face04_nepali_male_1.gif" width="15%" title="Nepali (FLEURS)"></a></p>
<p align="center"><sub>Click a clip for the video with sound · full montage on <a href="https://huggingface.co/ampixa/talkinghead">Hugging Face</a> ·
paintings are public domain; photos: Wikimedia Commons and Alisha Rai (credits in <a href="https://github.com/Ampixa/talkinghead/blob/main/examples/ATTRIBUTION.md">examples/ATTRIBUTION.md</a>; videos from CC BY-SA photos are CC BY-SA)</sub></p>


## In this fork

- **Live streaming** from a photo: push speech as it arrives and get frames about 0.6 s behind it, alongside the
  offline `speak()`. See [Live streaming](#live-streaming).
- **Core ML compute units chosen by measurement** on the first load and cached: on an M5 Max with macOS 27.2 the
  bundled example renders at 28 ms/frame instead of 224 ms. See [Which tier does this machine get?](#which-tier-does-this-machine-get)

Install this fork on Apple silicon with
`uv tool install --python 3.11 "git+https://github.com/omsd512-W/talkinghead.git"`.

## What's faster in this release

- **Windows GPUs without TensorRT (DirectX 12):** the new ONNX Runtime renderer runs on the GPU through DirectML.
  An RTX 3050 Ti laptop rendered at 113–123 ms/frame, against 1.8–2.0 s/frame on its CPU, and every frame stayed
  above 40 dB against the reference. Setup is in [ONNX Runtime renderers](#trying-an-onnx-runtime-renderer).
- **Apple silicon and NVIDIA with TensorRT:** unchanged; they stay first where they work.

## Install and render a demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then run the command for your machine.
These commands pin the reviewed source revision and install the CLI in its own Python 3.11 environment. Run these commands from any folder.

**Apple silicon, macOS 14 or newer**

```sh
uv tool install --python 3.11 "git+https://github.com/Ampixa/talkinghead.git@887c7fc0581cd58ec68ab5f3951722befa861109"
```

**Windows CPU, PowerShell**

```powershell
uv tool install --python 3.11 --torch-backend cpu "ampixa-talkinghead[torch] @ git+https://github.com/Ampixa/talkinghead.git@887c7fc0581cd58ec68ab5f3951722befa861109"
```

**Windows NVIDIA, PowerShell**. First use builds and caches TensorRT engines for your GPU. This path rendered from an empty engine cache on an RTX 3050 Ti laptop with driver 610.62.

```powershell
uv tool install --python 3.11 --torch-backend cu121 "ampixa-talkinghead[tensorrt] @ git+https://github.com/Ampixa/talkinghead.git@887c7fc0581cd58ec68ab5f3951722befa861109"
```

**Render the bundled example**, then try your own files. First use downloads the model files for your backend
from [Hugging Face](https://huggingface.co/ampixa/talkinghead). Choose a front-facing, closed-mouth photo.

```sh
talkinghead --example -o hello.mp4
talkinghead photo.jpg speech.wav -o out.mp4
```

If your shell cannot find `talkinghead`, run `uv tool update-shell` and reopen the terminal.
On Apple silicon with pipx and Python 3.11 installed, use
`pipx install --python python3.11 "git+https://github.com/Ampixa/talkinghead.git@887c7fc0581cd58ec68ab5f3951722befa861109"`.

**Linux CPU (experimental).** Opt in with
`uv tool install --python 3.11 --torch-backend cpu "ampixa-talkinghead[torch] @ git+https://github.com/Ampixa/talkinghead.git@887c7fc0581cd58ec68ab5f3951722befa861109"`.
The Ubuntu machine was busy during install validation.

The bundled example rendered on an M4 Pro (macOS 26.5.2), an M2 Ultra (macOS 14.6), and a Windows Ryzen 5 5600H
using CPU-only PyTorch. The same Windows laptop also rendered it on its 4 GB RTX 3050 Ti with TensorRT 11.5 and
PyTorch 2.5.1+cu121. On the shared Ryzen CPU, the 8.6-second example took 23 minutes of render-loop time in a fresh venv and 30 minutes with uv tool.
M1 hardware was unavailable for this install test.

## Troubleshooting

- **Dependency conflicts with a TTS app.** The isolated install above keeps talkinghead's NumPy, protobuf and other
  dependencies private. For Python development, create a fresh virtual environment and install the same Git
  requirement (including your platform's extra) inside it. Restore an affected TTS environment using that app's pins.
- **Missing example photo or WAV.** Run `talkinghead --example -o hello.mp4`. The wheel and source distribution
  include both inputs.
- **`onnxruntime` has no attribute `set_global_thread_pool_sizes`.** Install the current branch with the command above.
  The package requires ONNX Runtime 1.20+ and uses per-session threads when the global API is absent. [M1 report](https://github.com/Ampixa/talkinghead/issues/2)
- **Windows runs out of memory or reports a locked temporary MP4.** Free memory before retrying. The first CPU tool run stopped after 15 frames while Windows reported low virtual memory. The current CLI completed the same example on retry. A first-time TensorRT build also reported `LLVM ERROR: out of memory` under contention and passed on a later run with an empty cache.
- **Offline models.** Set `AMPIXA_TH_WEIGHTS` to a complete local copy of the pinned weights before rendering.

## Python API

```python
from ampixa_talkinghead import Avatar

avatar = Avatar("photo.jpg")                    # face setup, once (~1-3 s)
avatar.speak("speech.wav", "out.mp4")           # render; returns the output path
avatar.speak("speech.wav", "out2.mp4", emotion="happy", head_motion=1.2, gestures="auto")
```

- **Earlier Apple silicon benchmarks**: render loop 36.5 ms/frame on M4 Pro and 39.9 ms/frame on M3 Pro (25 fps video).
  See the measurements below for whole-call times on the repository’s 8.5 s Nepali example.
- **Earlier NVIDIA benchmarks**: TensorRT render loop 40.0–44.4 ms/frame on an RTX 3050 Ti laptop GPU across recorded runs.
- **Small**: the real-time model set is a 172.9 MB download (Core ML) or 168 MB (ONNX for TensorRT); the full-quality set is 248 MB.
- **Lip sync close to the original Ditto, not equal to it**: see [Measured](#measured) for what was measured on which build.

## Live streaming

`Avatar.stream()` renders while the speech is still arriving, for example from a microphone or a speech model.
It takes 16 kHz mono samples (float32 in [-1, 1] or int16) in chunks of any size and delivers 25 fps frames of the
whole photo as RGB arrays. Frame i shows the audio from i × 40 ms to (i + 1) × 40 ms.

```python
from ampixa_talkinghead import Avatar

avatar = Avatar("photo.jpg")
with avatar.stream(on_frame=lambda i, frame: show(frame), emotion=None, head_motion=1.0) as stream:
    for chunk in speech_chunks():               # leaving the block waits for the last frame
        stream.push(chunk)
```

Without `on_frame`, iterate the stream from another thread: `for i, frame in stream: ...`.
`talkinghead --stream photo.jpg speech.wav -o out.mp4` pushes a recording at real-time pace and reports how far the
video is behind the audio.

On an M5 Max with macOS 27.2, a frame is ready about 600 ms after its audio (p95 650 ms), and the delay does not
grow: on an 18.6 s clip the median was 581 ms over the first 5 s and 582 ms over the last 5 s. Of that, 160 ms is audio the network waits for and the rest is
the motion window step and rendering. The design follows Ditto's online pipeline: audio features in 200 ms chunks
with 1 s of earlier and 160 ms of later context, and the 80-frame motion window moving 5 frames at a time over a
75-frame overlap ([live.py](ampixa_talkinghead/live.py) explains each step).

Differences from `speak()`: photos only, no gestures, and expressions differ from the offline video, because the
motion is not smoothed over the whole clip and the windows overlap far more than in training. On the English
example the mouth follows the audio energy about as closely as offline (correlation 0.72 against 0.73).

## Local web app

```bash
ampixa-talkinghead-web          # opens http://127.0.0.1:<port> in your browser; --host 0.0.0.0 to share on your LAN
```

Pick a face and a voice (or upload your own), render on this machine at native speed, play and download the mp4.

## In the browser (no install)

[ampixa.com/talkinghead/demo](https://ampixa.com/talkinghead/demo) runs the same networks in a browser tab with
onnxruntime-web on WebGPU, and the package's own Python code (`ops/`) through Pyodide; nothing is uploaded. It is not
real time there (about 245 ms per frame on an M4 Pro, because a browser cannot use the Neural Engine). The source is
in [`browser/`](https://github.com/Ampixa/talkinghead/tree/main/browser): the engine, the Pyodide driver, and the scripts that export and verify the ONNX models.

Use a frontal photo with the **mouth closed**. Avatar warns when the inner lips are visibly separated. A subtle toothy smile can escape the warning and keep the rendered mouth from closing fully.

Video mode (dubbing, **experimental, not ready for use yet**) takes a video instead of a photo. It keeps the video's own head motion, and only the mouth
and expression follow the new audio:

```python
Avatar("talking.mp4").speak("new_speech.wav", "dubbed.mp4")
```

The examples are Wikimedia Commons photos and FLEURS speech clips; see `examples/ATTRIBUTION.md`.

## ComfyUI

[voidash/ComfyUI-talkinghead](https://github.com/voidash/ComfyUI-talkinghead) adds two nodes:
- **talkinghead Load Avatar**: IMAGE in, a cached avatar out.
- **talkinghead Speak**: avatar + AUDIO in; frames, audio, fps and VIDEO out. Options: emotion, head motion, gestures
  and seed.

The nodes work with Load Image, Load Audio, Save Video and VideoHelperSuite's Video Combine. ComfyUI needs its own
repository for a node pack, so the nodes live there and install this package as a dependency:

```bash
git clone https://github.com/voidash/ComfyUI-talkinghead.git ComfyUI/custom_nodes/ComfyUI-talkinghead
pip install -r ComfyUI/custom_nodes/ComfyUI-talkinghead/requirements.txt   # use ComfyUI's Python environment
```

Restart ComfyUI and load `example_workflows/talkinghead.json`. It was tested headless on ComfyUI v0.46.0 on an M4 Pro
(a 10 s clip in ~9 s, ~10 s including Save Video). The output matches `Avatar.speak()` (41.5 dB, SyncNet LSE-C within
0.03). The pack does not change ComfyUI's PyTorch.

## Options

`Avatar(source, renderer="auto", network_backend="auto")`: `source` is a photo or a video (25 fps; frames play
forward and back to cover the audio). On Apple silicon, `network_backend="auto"` runs face motion, appearance,
HuBERT, LMDM and stitching with ONNX Runtime while the renderer uses Core ML, so PyTorch is not loaded. Set
`network_backend="torch"` (or `AMPIXA_TH_NETWORK_BACKEND=torch`) for A/B testing; that requires the `[torch]` extra.

| renderer | what | where it runs |
|---|---|---|
| `"auto"` | Native realtime renderer when available, full PyTorch on ordinary CPU-only installs | The qualified torch-free Windows install measures DirectML and CPU |
| `"realtime"` | slim renderer | Core ML, TensorRT, measured ORT on the qualified Windows install, or PyTorch |
| `"full"` | full-quality renderer | PyTorch (CUDA / MPS / CPU) |
| `"onnx"` (experimental) | slim renderer | Measures installed ORT execution providers on this device |
| `"onnx-cpu"`, `"onnx-cuda"`, `"onnx-directml"`, `"onnx-openvino-cpu"`, `"onnx-openvino-gpu"` (experimental) | slim renderer | Requests one provider directly |

`speak(audio, out, emotion=None, head_motion=None, gestures=None, seed=1)`

- `emotion`: `None` (default expression), `"angry"`, `"disgust"`, `"fear"`, `"happy"`, `"neutral"`, `"sad"`,
  `"surprise"`, `"contempt"`, or an index 0-7.
- `head_motion`: head-movement strength around the source pose. 0 = still, 1.5 = livelier. The default is 1 for
  a photo and 0 for a video, which keeps the video's own head motion.
- `gestures`: `"auto"` adds nods and tilts that follow the speech rhythm. You can also pass a list such as
  `[{"t": 2.0, "type": "nod", "dur": 0.8, "amp": 8}]` (types: `nod`, `double_nod`, `shake`, `tilt`,
  `look_left`, `look_right`, `look_up`; `t` and `dur` in seconds, `amp` in degrees).
- `seed`: the same seed and inputs give the same video.

`avatar.last_stats` holds the timings of the last `speak()` call.

## Which tier does this machine get?

```python
import ampixa_talkinghead
report = ampixa_talkinghead.device_report(renderer="auto")  # same policy as Avatar(photo)
print(report["backend"], report["ms_per_frame"], report["attempts"])
```

`device_report()` times the render networks for about 2 s. Model loading is not timed. Paste-back and
encoding run in a separate process during `speak()` and are not timed either. The tier is `"realtime"` at
40 ms/frame or less (25 fps), otherwise `"offline"`.

How the backend is chosen:

- **Apple silicon**: Core ML. The first load on a machine times the warp network on all compute units and on
  CPU+GPU, and the decoder on the Neural Engine, all compute units and CPU+GPU, keeps the fastest setting for each
  and caches it in `~/.cache/ampixa_talkinghead/coreml_units.json` per chip, macOS version and model file. Later
  loads reuse it (0.4 s instead of 3.6 s on an M5 Max; delete the file to time again). A decoder setting is
  skipped if its output does not match a stored reference, which is checked on every load. On the M2
  Ultra tested with macOS 14.6, only CPU+GPU passed the accuracy check. On M3 Pro the Neural Engine also gives wrong
  output for this decoder. On an M5 Max with macOS 27.2, all compute units put the warp's convolutions and
  resampling on the CPU (about 203 ms/frame against 17 ms on CPU+GPU), and the GPU decoder is twice as fast as the
  Neural Engine; the bundled example renders at 28 ms/frame instead of 224 ms. Frames go through in batches
  of 4, with paste-back and the hardware H.264 encoder in a child process.
- **NVIDIA**: TensorRT engines are built from ONNX on first use and cached per GPU in
  `~/.cache/ampixa_talkinghead/tensorrt/`. With working PyTorch CUDA and no TensorRT, the default is PyTorch CUDA.
- **Torch-free Windows with the measured DirectML install.** On Windows x64 with CPython 3.11, a Ryzen 5 5600H,
  one healthy RTX 3050 Ti Laptop GPU (PCI `10DE:25E0`) and active `onnxruntime-directml==1.24.4`,
  `Avatar(photo)` measures DirectML and CPU, selects the faster verified provider and retries on the next verified provider after a failure.
  The independent gate covered the normal DirectML route and a first-frame device failure that recovered on CPU.
- **Other CPU-only installations** use the full PyTorch renderer (offline tier, install the `[torch]` extra).

### Trying an ONNX Runtime renderer

The CPU provider comes with the regular install. To render the warp and decoder entirely on CPU, including on
Apple silicon, use `Avatar(photo, renderer="onnx-cpu")`. Explicit ONNX renderers use the CPU ONNX small networks
by default. `renderer="onnx"` measures the combined warp and decoder, including transfers, after warm-up.
It tests providers exposed by the active ONNX Runtime wheel. To compare two vendor wheels, start a fresh
process with each provider directory.
It compares accelerator output with CPU output on the same input (40 dB minimum) and ranks usable providers by
median time. Model initialization and inference failures produce warnings. A failed batch is retried before its
frames go to the compositor. `device_report(renderer="onnx")["attempts"]` shows probe times, rejections, and the
kernels assigned to an accelerator. Direct `onnx-<provider>` requests skip the ranking and cross-provider
quality comparison. `avatar.last_stats["backend"]` identifies the final renderer.

To try ORT only after the native backend fails, set `AMPIXA_TH_ORT_FALLBACK=auto` or name one provider
(`cpu`, `cuda`, `directml`, `openvino-cpu`, `openvino-gpu`). On a CPU-only machine this opt-in selects the slim
model ahead of the usual full PyTorch model. Explicit `renderer="full"` selects the full model.
With an opted-in fallback and TensorRT absent, automatic small-network selection uses ONNX. If an installed
TensorRT engine fails during rendering, face registration has already selected its small networks.
Before choosing PyTorch CUDA or TensorRT, the package checks the wheel's architecture list and runs a CUDA kernel.
ORT CUDA has its own kernels. NVIDIA cuobjdump found `sm_61` cubins in the Windows Python 3.11
`onnxruntime-gpu==1.23.2` provider DLL. NVIDIA lists compute capability 6.1 for cuDNN 9.1.0 with CUDA 12.x. A physical Pascal card still needs the video gate. [NVIDIA cuDNN 9.1 support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.1.0/reference/support-matrix.html)

**Optional provider installs.** The provider wheels expose the same Python module. Use one provider directory per
environment and put it first on the Python path for the process. The existing environment supplies the common ORT
dependencies. For example, in PowerShell inside the talkinghead environment:

```powershell
python -m pip install coloredlogs sympy
python -m pip install --no-deps --target .ort-cuda onnxruntime-gpu==1.23.2
$env:PYTHONPATH = (Resolve-Path .ort-cuda).Path
python -c "from ampixa_talkinghead import device_report; print(device_report(renderer='onnx-cuda'))"
```

For the measured torch-free DirectML installation, run these commands from this branch in a fresh Windows
x64 CPython 3.11 virtual environment. The final command uses the same selection policy as `Avatar(photo)`.

```powershell
python -m pip install . coloredlogs sympy
python -m pip install --no-deps --target .ort-directml onnxruntime-directml==1.24.4
$env:PYTHONPATH = (Resolve-Path .ort-directml).Path
python -c "from ampixa_talkinghead import device_report; print(device_report(renderer='auto'))"
```

On other DX12 adapters or with other DirectML wheel configurations, request the experimental `onnx-directml` renderer
explicitly. DirectML publishes wheels for CPython 3.11–3.14. Only CPython 3.11 completed this Windows qualification.
To try OpenVINO on Windows x64 with CPython 3.11–3.13, install both the runtime and EP in an isolated directory.

```powershell
python -m pip install --target .ort-openvino openvino==2025.4.1 onnxruntime-openvino==1.24.1
$env:PYTHONPATH = (Resolve-Path .ort-openvino).Path
python -c "from ampixa_talkinghead import device_report; print(device_report(renderer='onnx-openvino-cpu'))"
```

Use `onnx-openvino-gpu` to request the OpenVINO GPU device. On Windows the renderer imports the
OpenVINO runtime to load its bundled DLLs. CUDA needs compatible CUDA and cuDNN libraries.
The Windows test used PyTorch 2.5.1+cu121 with cuDNN 9.1. Consult the vendor instructions for dependencies of
other builds. [ORT install guide](https://onnxruntime.ai/docs/install/) ·
[CUDA compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) ·
[Intel's instructions for this OpenVINO release](https://github.com/intel/onnxruntime/releases/tag/v5.9)

On Linux x86-64 with CPython 3.11, the same CUDA and OpenVINO versions have Linux wheels. The CUDA
wheel ran on the GTX 1650 host. Its face04/Nepali render missed the 40 dB image gate against main. These Linux paths are
experimental. For example, in an activated shell environment with its CUDA and cuDNN libraries available:

```sh
python -m pip install coloredlogs sympy
python -m pip install --no-deps --target .ort-cuda onnxruntime-gpu==1.23.2
PYTHONPATH="$PWD/.ort-cuda" python -c "from ampixa_talkinghead import device_report; print(device_report(renderer='onnx-cuda'))"
```

For OpenVINO, install `openvino==2025.4.1 onnxruntime-openvino==1.24.1` together into `.ort-openvino`
and use that directory with `onnx-openvino-cpu` or `onnx-openvino-gpu`. [OpenVINO EP wheels](https://pypi.org/project/onnxruntime-openvino/1.24.1/#files) · [CUDA EP wheels](https://pypi.org/project/onnxruntime-gpu/1.23.2/#files)

<!-- begin-onnx-qualification -->
### ONNX renderer qualification

The slim ONNX renderer missed the 40 dB image gate against the full PyTorch renderer used on CPU-only
machines. The torch-free Windows configuration above qualified for automatic DirectML/CPU selection on this branch. Other new provider and hardware configurations require experimental opt-in. These runs compare the complete
render loop under shared machine load. Times weight each clip by its encoded frame count. The CPU-only
M4 Pro comparisons use main’s full CPU default. The full-export row uses separate, locally exported graphs. The Windows TensorRT-absent comparison uses main’s fallback with PyTorch CUDA. Other comparisons use the host’s native renderer. Automatic Windows and recovery rows use a torch-free DirectML installation. Frozen main could not register a face in that environment. These rows use the working TensorRT main on the same laptop as their video reference.

| Device | Main → branch | Clips / 8 | SyncNet clips / 8 | Main ms/frame | Branch ms/frame | Worst frame dB | Mean / worst Δ LSE-C | Quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| M4 Pro | Core ML → ORT CPU | 8 | 8 | 112.8 | 2,363.1 | 34.42 | -0.014 / -0.074 | Fail |
| M4 Pro · CPU only | PyTorch full → ORT CPU | 8 | 8 | 2,676.8 | 2,363.1 | 25.98 | +0.083 / -0.260 | Fail |
| M4 Pro | Core ML → Core ML | 8 | 8 | 112.8 | 102.6 | identical | +0.000 / +0.000 | Pass |
| M4 Pro · CPU only | PyTorch full → ORT CPU (full export) | 8 | 8 | 2,676.8 | 1,488.7 | 33.69 | -0.015 / -0.067 | Fail |
| M4 Pro · CPU only | PyTorch full → ORT full + PyTorch small networks | 8 | 8 | 2,676.8 | 1,515.8 | 34.40 | +0.017 / -0.016 | Fail |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT CUDA | 8 | 8 | 84.2 | 1,000.5 | 43.90 | -0.002 / -0.060 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT DirectML | 8 | 8 | 84.2 | 113.1 | 43.83 | +0.008 / -0.064 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT CPU | 8 | 8 | 84.2 | 1,945.9 | 43.84 | +0.010 / -0.042 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → TensorRT | 8 | 8 | 84.2 | 93.6 | identical | +0.000 / +0.000 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT DirectML (clean install) | 8 | 8 | 84.2 | 119.0 | 43.86 | +0.008 / -0.046 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT DirectML (initial auto trial) | 8 | 8 | 84.2 | 276.3 | 43.86 | +0.008 / -0.046 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT DirectML (installed auto) | 8 | 8 | 84.2 | 119.6 | 43.86 | +0.008 / -0.046 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT CPU (installed auto recovery) | 8 | 8 | 84.2 | 1,849.7 | 43.82 | -0.004 / -0.059 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | PyTorch CUDA → ORT DirectML (TensorRT absent) | 8 | 8 | 67.5 | 120.1 | 44.35 | +0.024 / -0.032 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT DirectML (hardware query retry) | 8 | 8 | 84.2 | 806.1 | 43.86 | +0.008 / -0.046 | Pass |
| RTX 3050 Ti / Ryzen 5 5600H | TensorRT → ORT CPU (query and device failure) | 8 | 8 | 84.2 | 1,803.1 | 43.82 | -0.004 / -0.059 | Pass |
| M2 Ultra | Core ML → ORT CPU | 8 | 8 | 31.8 | 946.8 | 32.23 | -0.008 / -0.024 | Fail |
| GTX 1650 · Ubuntu | PyTorch CUDA → ORT CUDA | 1 | 0 | 654.5 | 177.0 | 10.03 | — / — | Fail |

Quality requires all eight video comparisons, 40 dB on every decoded frame, mean Δ LSE-C ≥ −0.1 and
every clip Δ ≥ −0.3. Identical denotes zero decoded-frame error. Native speed is a separate requirement. The eight-clip TensorRT run slowed by 11.1%. The first native repeat slowed by 17.2% and the second improved by 1.1%. Those historical timings disagreed. The final adjacent eight-pair Windows speed gate passed. The M4 Pro missed the same speed rule.
Both Mona Lisa clips missed 40 dB on the M4 Pro Core ML comparison. In the Nepali clip, raw ORT and
Core ML decoder crops at frame 108 reached 53.22 dB while the decoded RGB frame reached only 34.42 dB.
M2 Ultra clips ran at low priority in a disposable environment, with breaks between clips on the live host. M1/M2 base, AMD GPUs, Intel iGPUs
and CPUs with OpenVINO, and actual Pascal hardware remain untested. The shared GTX 1650 yielded to another training job on the first attempt. The later face04/Nepali pair reached 10.03 dB against main. At frames 0, 106 and 212 around 43% of main’s pixels were nearly black, versus about 0.4% in the ORT CUDA render. All 213 frames missed 40 dB. SyncNet could not detect a face in frame 0 of main. The candidate scored 4.639 LSE-C, so no paired delta is available.

For the published slim renderer, both converted formats missed the synthetic crop fidelity screen. On M4 Pro and Ryzen 5 5600H, converted fp16 and
dynamic int8 reached 39.94–39.98 dB and 19.23–19.36 dB respectively on a synthetic crop against
expanded fp32. The measured renderer uses the published fp16-stored graphs with fp32 computation.
This probe is separate from the decoded-video gate. On the full export, fp32 and fp16 passed the single face04/Nepali frame and sync checks. Dynamic int8 failed both. The eight-clip fp32 export still failed the image gate on Mona Lisa, including with PyTorch small networks. No new CPU weight format qualified as a general replacement.

[Qualification report](benchmarks/results/onnx-renderer/index.html) ·
[Per-clip times and scores](benchmarks/results/onnx-renderer/gates.json) ·
[Raw precision and provider probes](benchmarks/results/onnx-renderer/network-probes.json) ·
[Protocol and provenance](benchmarks/results/onnx-renderer/README.md)

The final native repeat paired main and branch back to back for each of the eight cases, alternating their order by audio. M4 Pro Core ML 32.71 → 32.83 ms/frame (+0.35%). RTX 3050 Ti TensorRT 39.33 → 38.44 ms/frame (-2.28%). A positive change misses the fixed no-slowdown rule even when the difference is small. Details for every pair are in the qualification report.

On the corrected Windows wheel, CPU won under GPU load on face06/Nepali and rendered all 213 frames at 1,803.8 ms/frame (minimum 45.09 dB). For the two provider-specific retry rows, each accepted sample required DirectML to rank first. The harness deferred 6 other CPU-first probes before rendering. The installed-auto row records the earlier uninterrupted eight-clip run.

<!-- end-onnx-qualification -->
## Measured

### Earlier release benchmarks

| | real-time renderer | notes |
|---|---|---|
| render loop, M4 Pro (Core ML) | 36.5 ms/frame | 12.2 s Nepali clip |
| render loop, M3 Pro (Core ML) | 39.9 ms/frame | same clip, historical project log |
| render loop, M2 Ultra (Core ML), macOS 14.6 | 31.6 ms/frame | 213 frames, decoder on CPU+GPU (57.5 dB against reference after NE and ALL each scored 8.9 dB) |
| whole `speak()` call, M4 Pro | 10.47–10.50 s first call, 7.47–7.54 s second call | weights cached locally, face04 × nepali_male_1 (213 frames) |
| parent peak RSS, M4 Pro | 943–961 MB | maximum RSS of the rendering Python process during its first `speak()` |
| process-tree peak RSS, M4 Pro | 1,134–1,279 MB | maximum per-sample sum of parent and live descendants, including compositor and ffmpeg |
| render loop, RTX 3050 Ti laptop (TensorRT) | 40.3 ms/frame median | three calls on two clips (40.0–40.5 ms/frame), later runs up to 44.4. Networks alone took 25.7 ms/frame |
| whole `speak()` call, RTX 3050 Ti laptop | 10.6 s for an 8.5 s clip | the very first call takes ~3 min: it builds the TensorRT engines |
| model download | 172.9 MB (Apple), 168 MB (TensorRT) | Apple weights total 172,921,077 bytes, or 172,927,247 bytes including the manifest. Full-quality set 248 MB |

The M4 Pro memory measurements used the same example on macOS 26.5.2 with ONNX Runtime and Core ML. The sampler
reads RSS in decimal MB with psutil, then waits 3 ms before sampling again. Shared pages can appear in multiple
processes' RSS. Each range covers four fresh processes. Whole-call timings come from separate runs
without the RSS sampler. [Memory benchmark](https://github.com/Ampixa/talkinghead/blob/main/benchmarks/rss_gate.py)

The render loop times stitching, warp, decoding and submission to the compositor. Paste-back and encoding run
concurrently. The loop timer stops before the compositor drains and the audio is muxed. Whole-call times include
audio, motion, any lazy model loading, compositor drain and muxing. Face setup happens in `Avatar()` before the call.

In that benchmark, the small-face Nepali case scored 4.91 SyncNet LSE-C against 5.12 for original Ditto. An earlier
build scored 4.93 on the same input. That run recorded 4.77 on the repository’s face04 × Nepali example. The install validation measured 4.7080 on the M4 Pro and 4.6047 on the RTX 3050 Ti, matching main on each device. [Install measurements](https://github.com/Ampixa/talkinghead/blob/main/benchmarks/results/install-ux/measurements.json) Higher LSE-C indicates more
confident sync. The eight-case [backend comparison](https://github.com/Ampixa/talkinghead/blob/main/benchmarks/e2e_onnx_gate.py) tests ONNX against PyTorch. A
full comparison of this release against original Ditto is still pending.

### Earlier builds

These numbers come from builds before this release, so treat them as indicative. They used the InsightFace crop;
this release uses MediaPipe, which scored 0.11 LSE-C lower on average in a 6-case A/B.

- **vs the original Ditto, 15 face x clip cases** (Nepali + English, one seed): LSE-C 5.23 vs 5.31. This build had the
  full-quality renderer and the motion model without emotion control.
- **7-case gate against the original Ditto** (change in LSE-C, mean and lower 95% bound):
  - full-quality renderer with the student audio encoder and pre-emotion L2 motion model: +0.01 (lower bound -0.24);
  - real-time renderer shipped here, evaluated with original HuBERT features and pre-emotion L2: -0.51 (lower bound -0.77).
  - The real-time renderer fails the gate (a lower bound below -0.25), and was accepted on visual review. The two renderer gates used different audio features.
  - A successor renderer scored -0.41 but lost 0.8 LSE-C on a small-face photo and was not shipped.
- **Against other lip-sync models, 12 HDTF clips, one RTX 4090.** The talkinghead column is that unshipped successor
  renderer, run on PyTorch CUDA fp16:

| | talkinghead (earlier real-time build) | original Ditto | Wav2Lip | LatentSync | real video |
|---|---|---|---|---|---|
| SyncNet LSE-C (12 clips) | 7.94 | 8.38 | 9.59 | **9.97** | 8.75 |
| identity (face-embedding similarity to the source) | **0.96** | **0.96** | 0.90 | 0.91 | |
| ms / frame, whole pipeline (median) | **43.4** (12 clips) | 69.9 (3 clips) | 85.0 (7 clips) | 552 (1 clip) | |
| peak GPU memory | **1.16 GiB** | 1.26 GiB | 19.5 GB | 14 GB (logged) | |

  - The timing covers face preprocessing, generation, paste-back and writing; model loading is excluded.
  - On the shared, time-sliced RTX 4090, the earlier talkinghead build took 43.4 ms/frame (12-clip median).
    The project log records 552 ms/frame and 14 GB for one LatentSync clip. That gives about 12.7× the frame rate.
    The timed clip sets differed from each other and from the 12 common clips used for quality.
  - Talkinghead used 1.16 GiB of peak allocated GPU memory. LatentSync's logged peak was about 11.3× as large
    if “14 GB” was decimal, or about 12× if the log meant GiB.
  - Wav2Lip and LatentSync dub a real video (they see the true head motion). talkinghead and Ditto animate one photo.

## How it was trained

The audio encoder, motion generator and warp are smaller students trained to copy Ditto. Both tiers keep its
appearance, motion-extraction and stitching weights. The full renderer keeps the original decoder, while the real-time
renderer uses a pruned decoder. The training record gives the data, settings, gate results and the reasons the
emotion-capable motion model and real-time renderer shipped after missing their numerical gate. [Training record](https://github.com/Ampixa/talkinghead/blob/main/TRAIN.md)

## Responsible use

This makes a photo of a person appear to say words they never said. Only animate photos you have the right to use,
of people who agree to it, or public-domain artworks. Don't use it to deceive, impersonate, harass or defraud.

Every video written by `speak()` carries the MP4 metadata tag
`comment=AI-generated video (ampixa talkinghead, ...)`. That tag is easy to strip; it is a label, not a watermark.
There is no visible or invisible watermark. If you publish a video, say that it is AI-generated.

## Face crop

The crop and eye state come from MediaPipe's face landmarker. The image is retried in windows and at
half scale, so small faces in large photos are found too. Profiles and heavily stylised faces may fail
with `ValueError("no usable frontal face found ...")`. To bring your own landmarks, pass
`Avatar(photo, detector=fn)`, where `fn(img_rgb)` returns (203, 2) pixel coordinates
(see `ampixa_talkinghead/detector.py`).

## Licence

Apache-2.0. See `LICENSE` and `NOTICE` for attribution of the upstream code and models.
