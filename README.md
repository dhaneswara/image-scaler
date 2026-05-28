# Local Image Upscaler

A 100%-local image upscaler: a small FastAPI server serves a browser UI and runs
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) super-resolution via
[ONNX Runtime](https://onnxruntime.ai/). Nothing leaves your machine.

- **Single & batch** upload (drag in one image or many)
- **Scale** 2× / 4×, **content model** Photo or Anime/Art
- **Live progress** bar (per-tile), single-image download or a **zip** for batches
- **Runs anywhere on Windows**: GPU on x64 (DirectML), native CPU on ARM64, with an
  automatic CPU fallback. (NPU is a work-in-progress — see [the end](#npu-acceleration-plan-2--status--whats-left).)

---

## Requirements

| Need | Details |
|---|---|
| **OS** | Windows 10/11 (x64 or ARM64). `run.ps1` is PowerShell; other OSes work via [manual setup](#manual-setup--other-platforms). |
| **Python** | 3.11–3.14, **built for your CPU architecture** (x64 *or* ARM64). Install from [python.org](https://www.python.org/downloads/windows/) — pick **"Windows installer (64-bit)"** on an Intel/AMD PC, or **"Windows installer (ARM64)"** on a Snapdragon/ARM PC. ⚠️ Don't rely on the bare `python` command — on Windows it's often a non-functional Microsoft Store stub. `run.ps1` finds the real interpreter for you. |
| **PowerShell** | Built into Windows (used to launch). |
| **Internet** | Needed **once** for first run (pip downloads dependencies) and to generate models. The UI also pulls two web fonts (it falls back to system fonts offline). After setup, upscaling itself is fully offline. |
| **Model files** | The AI weights (~5–18 MB each) are **not bundled** — you generate or copy them once. See [Get the model files](#3-get-the-model-files). |
| **GPU (optional)** | On x64, any DirectX-12 GPU is used automatically via DirectML — **no CUDA needed**. Without one it runs on CPU. |
| **Disk** | ~400 MB for the runtime venv + models. (Generating models temporarily needs PyTorch, ~200 MB more.) |

---

## Install & run (Windows, step by step)

### 1. Install Python (matching your CPU)

Download and install from [python.org](https://www.python.org/downloads/windows/):
the **64-bit** installer on an Intel/AMD PC, or the **ARM64** installer on a
Snapdragon/ARM PC. Tick **"Add python.exe to PATH"** during install.

Verify it's the right architecture (should print `win-amd64` on x64, or
`win-arm64` on ARM):

```powershell
python -c "import sysconfig; print(sysconfig.get_platform())"
```

> If that errors with *"Python was not found… Microsoft Store"*, the Store stub is
> shadowing real Python — (re)install from python.org. `run.ps1` doesn't depend on
> this command, but it confirms your install is correct.

### 2. Get the project

```powershell
git clone <your-repo-url> image-upscaler
cd image-upscaler
```

(Or just copy the project folder onto the machine and `cd` into it.)

### 3. Get the model files

The app needs two ONNX files in a `models/` folder:
`realesr-general-x4v3.onnx` (Photo) and `realesrgan-x4plus-anime.onnx` (Anime).

**Option A — copy them** (fastest): if you already generated them on another
machine, copy both `.onnx` files into `models/`. They're self-contained and
portable across machines/architectures.

**Option B — generate them** (one-time, needs PyTorch):

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install onnx onnxscript
python scripts/convert_to_onnx.py
```

This downloads the official Real-ESRGAN weights and exports the two ONNX files
into `models/`. The converter **vendors the model architectures**, so it needs
only `torch` (+ `onnx`/`onnxscript`) — not the `basicsr`/`realesrgan` packages,
which don't build on recent Python. PyTorch wheels are easiest on x64 (or x64
under emulation); if `torch` won't install for your interpreter, generate the
files on another machine and copy them (Option A).

### 4. Launch

```powershell
.\run.ps1
```

`run.ps1` will:
1. find a native interpreter for your CPU,
2. create a `.venv` and install the matching ONNX Runtime
   (`onnxruntime-directml` on x64 → GPU; base `onnxruntime` on ARM → CPU),
3. start the server and open <http://127.0.0.1:8000/> in your browser.

> **If PowerShell blocks the script** ("running scripts is disabled"), launch it
> bypassing the policy for this one run:
> ```powershell
> powershell -ExecutionPolicy Bypass -File .\run.ps1
> ```

### 5. Use it

Drag an image (or several) onto the dropzone, choose **scale** (2×/4×) and
**model** (Photo/Anime), and click **UPSCALE**. The result previews inline with a
download button; batches download as a `.zip`. First run is slower (the model
loads); subsequent runs are quicker.

To stop the app, press `Ctrl+C` in the PowerShell window.

---

## Install on another machine

The project is portable. On the new machine:

1. **Install Python** for *that* machine's architecture (step 1 above) — an x64 PC
   needs x64 Python, an ARM PC needs ARM64 Python.
2. **Copy the project folder** (or `git clone`). Don't copy `.venv/` between
   machines — it's rebuilt locally and is architecture-specific.
3. **Provide the models**: copy `models/*.onnx` from this machine into the new
   `models/` folder (they're portable), or regenerate them (step 3, Option B).
4. **Run `.\run.ps1`.** It auto-detects the architecture and installs the right
   runtime — so the **same command** gives you **GPU (DirectML) on an x64 PC** and
   **native CPU on an ARM PC** with no changes.

That's it — no per-machine config edits.

---

## Manual setup / other platforms

`run.ps1` is just a convenience wrapper. To set up by hand (or on Linux/macOS,
where the Python code runs but the launch script doesn't):

```bash
# 1. create a venv with a native interpreter
python -m venv .venv

# 2. install runtime deps (pick the file for your platform)
#    Windows x64 (GPU):   requirements/x64.txt
#    Windows ARM64 (CPU): requirements/arm64.txt
#    Linux/macOS:         requirements/base.txt + `pip install onnxruntime`
.venv/Scripts/python -m pip install -r requirements/x64.txt    # Windows
# .venv/bin/python  -m pip install -r requirements/base.txt onnxruntime   # Linux/macOS

# 3. put the two .onnx files in models/  (see "Get the model files")

# 4. run
.venv/Scripts/python main.py        # Windows
# .venv/bin/python main.py          # Linux/macOS
```

Then open <http://127.0.0.1:8000/>.

---

## Performance

Measured on a Snapdragon (Windows-ARM64) machine, photo model, 4×:

| Input | Emulated x64 CPU | Native ARM64 CPU |
|---|---|---|
| 256×256 | 11.8 s | **5.4 s** |
| 512×512 | 26.2 s | **13.3 s** |
| 768×768 | 52.4 s | **24.7 s** |

Native ARM64 is ~2× faster than the emulated x64 interpreter — so make sure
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
web/       ── vanilla HTML/CSS/JS UI ("ENHANCE" console; safe DOM updates)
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
# install runtime + test deps into .venv
.venv\Scripts\python -m pip install -r requirements/arm64.txt -r requirements/dev.txt  # or x64.txt
.venv\Scripts\python -m pytest -q
```

The engine is unit-tested on CPU with a fake ONNX session; the API is tested with
FastAPI's `TestClient`. `tests/test_e2e_real_model.py` runs the real models when
present and skips cleanly when not.

Design docs: `docs/superpowers/specs/` (spec) and `docs/superpowers/plans/` (plan).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| **"Python was not found; … Microsoft Store"** | The bare `python` is a Store stub. Install real Python from python.org (matching your CPU arch). `run.ps1` searches `…\Programs\Python\Python3*` and Program Files for a real interpreter. |
| **`run.ps1` won't run** ("scripts is disabled") | `powershell -ExecutionPolicy Bypass -File .\run.ps1` |
| **"No native win-arm64 / win-amd64 Python found"** | Your installed Python's architecture doesn't match the CPU. Install the right python.org build (ARM64 installer on ARM, 64-bit on x64). |
| **Each upscale says "model not found"** | The `models/*.onnx` files are missing — see [Get the model files](#3-get-the-model-files). |
| **It's slow / looks stuck** | Big images take minutes on CPU; watch the progress %. Use the **x64 GPU** machine for speed, or ensure ARM uses a **native** (not emulated) Python. |
| **Port 8000 already in use** | Stop the other process, or edit the port in `main.py`. |
| **The page looks unstyled** | The web fonts couldn't load (offline) — harmless, it falls back to system fonts. |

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
