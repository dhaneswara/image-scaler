# Local Image Upscaler

A 100%-local image upscaler: a small FastAPI server serves a browser UI and runs
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) super-resolution via
[ONNX Runtime](https://onnxruntime.ai/). Nothing leaves your machine.

- **Single & batch** upload (drag in one image or many)
- **Scale** 2× / 4×, **content model** Photo or Anime/Art
- **Live progress** bar (per-tile), single-image download or a **zip** for batches
- **Runs anywhere on Windows**: GPU on x64 (DirectML), native CPU on ARM64, with an
  automatic CPU fallback. (NPU is a work-in-progress — see below.)

---

## Quick start (Windows)

```powershell
.\run.ps1
```

`run.ps1` finds a native interpreter for your CPU, creates `.venv`, installs the
matching ONNX Runtime, and launches the app — your browser opens at
<http://127.0.0.1:8000/>. Then drop in an image, pick scale + content, and click
**Upscale**.

> **You need the model files first** — see [Getting the models](#getting-the-models).
> Without them, the UI loads but each upscale reports "model not found".

### What `run.ps1` installs

| Machine | ONNX Runtime | Device |
|---|---|---|
| x64 (Intel/AMD) | `onnxruntime-directml` | **GPU** (DirectML) |
| ARM64 (Snapdragon) | `onnxruntime` (base) | **CPU** (native) |

It calls the venv's Python directly and avoids the bare `python` alias (which on
Windows can be a non-functional Microsoft Store stub).

---

## Getting the models

The ONNX weights are **not** committed (they live in `models/`, which is
gitignored). Generate them once with the bundled converter, then reuse/copy them.

```powershell
# In a torch-capable environment (CPU is fine):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install onnx onnxscript
python scripts/convert_to_onnx.py
```

This downloads the official Real-ESRGAN `.pth` weights and exports two
self-contained ONNX files into `models/`:

- `realesr-general-x4v3.onnx` — Photo (SRVGGNetCompact)
- `realesrgan-x4plus-anime.onnx` — Anime/Art (RRDBNet)

The converter **vendors the model architectures**, so it needs only `torch` (plus
`onnx`/`onnxscript` for export) — not the `basicsr`/`realesrgan` packages, which
don't build on recent Python.

**Notes**
- `torch` Windows wheels are easiest on x64 (or x64-under-emulation). If `torch`
  has no wheel for your interpreter, generate the models on another machine — the
  resulting `.onnx` files are portable; just copy them into `models/`.
- Optional: host the two `.onnx` files and fill `url` + `sha256` in
  `engine/models.py` to enable download-on-first-run instead of manual copying.

---

## Performance

Measured on a Snapdragon (Windows-ARM64) machine, photo model, 4×:

| Input | Emulated x64 CPU | Native ARM64 CPU |
|---|---|---|
| 256×256 | 11.8 s | **5.4 s** |
| 512×512 | 26.2 s | **13.3 s** |
| 768×768 | 52.4 s | **24.7 s** |

So native ARM64 is ~2× faster than the emulated x64 interpreter — make sure
`.venv` is built with a **native ARM64** Python (`run.ps1` does this). For large
photos, CPU is still minutes; the **x64 machine's DirectML GPU is the fastest
path** today.

---

## How it works

```
engine/    ── ONNX-Runtime-based core (no web deps; CPU-testable)
  providers.py   arch-aware execution-provider selection + device labels
  tiling.py      overlapping-tile inference with feathered stitching
  models.py      resolve / download / cache ONNX models; build ORT session
  upscaler.py    PIL image -> tiled 4× inference -> (Lanczos to 2×) -> PIL
server/    ── FastAPI layer
  jobs.py        background worker (single + batch), per-file isolation, zip
  routes.py      /api/device, /api/jobs (create/status/result)
  app.py         app factory; mounts the static UI
web/       ── vanilla HTML/CSS/JS UI (safe DOM updates, polling progress)
scripts/   ── convert_to_onnx.py (one-time weight -> ONNX)
main.py    ── launcher (uvicorn + open browser)
run.ps1    ── Windows setup + launch
```

Large images are split into overlapping 256-px tiles and blended, which bounds
memory and yields per-tile progress. Models are natively 4×; 2× runs the 4× model
then Lanczos-downscales.

---

## Development

```powershell
# install runtime + test deps into .venv (see run.ps1 for the native-interpreter trick)
.venv\Scripts\python -m pip install -r requirements/arm64.txt -r requirements/dev.txt  # or x64.txt
.venv\Scripts\python -m pytest -q
```

The engine is unit-tested on CPU with a fake ONNX session; the API is tested with
FastAPI's `TestClient`. `tests/test_e2e_real_model.py` runs the real models when
present and skips cleanly when not.

Design docs: `docs/superpowers/specs/` (spec) and `docs/superpowers/plans/` (plan).

---

## NPU acceleration (Plan 2) — status & what's left

**Status: parked / not yet working.** The app runs on CPU on ARM and GPU on x64.
Offloading to the Snapdragon's **Hexagon NPU** via ONNX Runtime's **QNN execution
provider** is feasible but unfinished. A feasibility spike confirmed the
prerequisites are in place:

- Native ARM64 **Python 3.12** (only `cp312` has a `win_arm64` `onnxruntime-qnn` wheel).
- `onnxruntime-qnn` installs and bundles everything needed: the EP
  (`onnxruntime_providers_qnn.dll`), the Hexagon **HTP** backend
  (`QnnHtp.dll` + the **V81** skel matching Snapdragon X), and a quantization
  toolkit (`onnxruntime.quantization.execution_providers.qnn`).

### TODO

1. **Activate the QNN EP.** It does not auto-register: `onnxruntime-qnn` is a
   plugin on top of base `onnxruntime` (1.24.x), and `QNNExecutionProvider` is not
   listed by `get_available_providers()`. Calling `register_execution_provider_library(...)`
   alone did **not** surface it. ORT 1.24 uses the newer plugin-EP + **device
   selection policy** API (`OrtExecutionProviderDevicePolicy`); look up the exact
   documented flow (register the EP library, then select the NPU device) and make
   `QNNExecutionProvider` actually engage. Use an isolated env so base
   `onnxruntime` does not shadow the QNN build.
2. **Quantize the models (QDQ int8/int16).** The HTP backend needs a quantized
   model — the float ONNX falls back to CPU. Use the bundled
   `onnxruntime.quantization.execution_providers.qnn` helpers (e.g.
   `get_qnn_qdq_config` + `quantize`) with a set of representative calibration
   images, producing `*-qnn.onnx` variants.
3. **Validate quality.** Super-resolution is sensitive to quantization — compare
   quantized vs float output (PSNR / visual) and tune (per-channel, int16
   activations, mixed precision) until quality is acceptable.
4. **Op support / partitioning.** Some ops may be unsupported on HTP. Confirm
   graceful NPU+CPU partitioning (or adjust the graph) and watch the QNN EP logs
   for silent CPU fallbacks.
5. **Wire it into the app.** Extend `engine/providers.py` / `engine/models.py` to
   register + select the QNN EP and load the quantized model when on native ARM64
   with `onnxruntime-qnn` present — with CPU fallback. Pin Python 3.12 for this path.
6. **Benchmark.** Compare NPU vs the native-CPU baseline above; only ship if it's a
   clear win.

### Gotchas discovered

- `onnxruntime-qnn` must **not** coexist with base `onnxruntime` in the same env
  (the base build shadows it → no QNN EP).
- The `py` launcher's `-V:3.12-arm64` selector is flaky for `-m` (returns "No
  suitable Python runtime found"); use the interpreter's **absolute path**
  (e.g. `%LOCALAPPDATA%\Programs\Python\Python312-arm64\python.exe`).
