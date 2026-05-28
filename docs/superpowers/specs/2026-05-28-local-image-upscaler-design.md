# Local Image Upscaler — Design

- **Date:** 2026-05-28
- **Status:** Draft for user review (then → implementation plan)
- **Owner:** giri.dhaneswara@gmail.com (with Claude)

## 1. Goal

A 100%-local image upscaler that runs as a small web app in the browser. It uses
AI super-resolution (Real-ESRGAN) for high-quality enlargement and must run on the
user's **two Windows machines** — one x64 and one ARM (Snapdragon) — with hardware
acceleration on each.

## 2. Target environment & constraints

- **Machines:** Windows x64 (Intel/AMD, any GPU) **and** Windows on ARM
  (Snapdragon X — Adreno GPU + Hexagon NPU). The app must run on both.
- **Local only:** Runs entirely offline. Internet is needed only once per machine,
  to download the model files on first run.
- **Single local user:** No authentication, accounts, or multi-tenant concerns.
- **Acceleration target:** GPU on x64 (DirectML); NPU on ARM (QNN). CPU is the
  universal guaranteed fallback on both.

## 3. Key decisions (from brainstorming)

| Area | Decision |
|---|---|
| Form factor | Local web app (FastAPI server + browser UI), fully offline |
| Backend | Python + FastAPI |
| Frontend | Static HTML/CSS/JS, no framework |
| Scope | Single image **and** batch (single is the common case) |
| User controls | Scale (2x / 4x) + Content model (Photo / Anime) |
| Engine framework | ONNX Runtime — one model format, execution provider chosen per machine |
| x64 acceleration | DirectML EP (GPU) → CPU fallback |
| ARM acceleration | QNN EP (NPU) — built now → CPU fallback |
| Model delivery | Real-ESRGAN ONNX models, downloaded on first run and cached locally |

### Verified facts that drove the engine decision

Checked against PyPI and the Real-ESRGAN GitHub releases on 2026-05-28:

- `realesrgan-ncnn-vulkan` ships **macOS / Ubuntu / Windows-x64** prebuilt binaries
  only — **no Windows-ARM64 build** (and the tool is unmaintained since 2022). This
  ruled out the original ncnn+Vulkan plan for the ARM machine.
- `onnxruntime-directml` publishes **`win_amd64` wheels only** — no arm64 wheel.
  DirectML-via-pip therefore accelerates the x64 machine but is **not** available on
  the ARM machine.
- `onnxruntime-qnn` publishes a native **`win_arm64`** wheel — this is the Qualcomm
  NPU (Hexagon) path for the Snapdragon.
- `onnxruntime` (base, CPU) publishes a native **`win_arm64`** wheel — always works,
  just slower. This is the ARM fallback.

## 4. Architecture

A local FastAPI server bound to `127.0.0.1` serves a static browser UI and runs
upscaling on a background worker thread (keeping the event loop responsive). The
code is split into a **web-independent `engine` package** and a thin **`server`
layer**, so the engine can be unit-tested on CPU with no browser and no GPU.

```
image-upscaler/
  engine/
    providers.py   # detect arch -> choose ONNX Runtime execution providers
    models.py      # resolve + download + cache models; build ORT session
    tiling.py      # split/stitch large images into overlapping tiles
    upscaler.py    # orchestrate: model -> tiled inference -> scale -> output
  server/
    app.py         # FastAPI app; serves web/ and mounts routes
    routes.py      # HTTP + SSE endpoints
    jobs.py        # in-memory job registry + background worker
  web/
    index.html
    app.js
    style.css
  models/          # downloaded ONNX models (gitignored)
  tests/
  main.py          # launcher: start uvicorn on 127.0.0.1, open browser
  requirements/    # per-arch dependency lists (see §13)
  run.ps1          # one-click start on Windows
```

## 5. Components

Each unit has one responsibility, a clear interface, and is understandable in
isolation.

### engine/providers.py
- **Does:** Detects CPU architecture and returns the ordered ONNX Runtime execution
  providers to try, plus a human-readable device label for the UI.
- **Interface:** `select_providers() -> list[ProviderConfig]`,
  `device_label(session) -> str` (e.g. `"GPU (DirectML)"`, `"NPU (QNN)"`, `"CPU"`).
- **Logic:** x64 → `[DmlExecutionProvider, CPUExecutionProvider]`; arm64 →
  `[QNNExecutionProvider(HTP), CPUExecutionProvider]`.
- **Depends on:** `platform`, `onnxruntime`.

### engine/models.py
- **Does:** Maps a (content, arch) choice to a concrete model artifact, ensures the
  file is present (download-on-first-run + checksum verify + cache), and builds the
  ORT `InferenceSession` with the selected providers.
- **Interface:** `resolve(content: str, arch: str) -> ModelSpec`,
  `ensure_model(spec) -> Path`, `load_session(spec, providers) -> InferenceSession`.
- **Depends on:** `engine/providers`, `onnxruntime`, network (first run only).

### engine/tiling.py
- **Does:** Splits a large image into overlapping tiles, runs a per-tile inference
  callback, and stitches results back with feathered blending to avoid seams.
  Caps peak memory and supports arbitrary input sizes.
- **Interface:** `run_tiled(image, infer_fn, tile=256, overlap=16, progress=None) -> image`.
- **Depends on:** `numpy`, `Pillow`.

### engine/upscaler.py
- **Does:** Orchestrates a single image: resolve+load model → run (tiled) inference
  → adjust to the requested scale → return the output image. Emits progress.
- **Interface:** `upscale(image, content: str, scale: int, progress=None) -> image`.
- **Depends on:** `engine/models`, `engine/tiling`.

### server/jobs.py
- **Does:** Tracks single and batch jobs in memory; runs work on a
  `ThreadPoolExecutor`; records per-file progress and results; for batch, continues
  if an individual file fails and records which one.
- **Interface:** `create(files, options) -> job_id`, `get(job_id) -> Job`,
  `subscribe(job_id) -> events` (for SSE).
- **Depends on:** `engine/upscaler`.

### server/routes.py
- **Endpoints:**
  - `POST /api/jobs` — multipart upload of one or more images + options
    (`scale`, `content`); creates a job, returns `{job_id}`.
  - `GET /api/jobs/{id}` — job status + per-file progress snapshot.
  - `GET /api/jobs/{id}/events` — Server-Sent Events stream of progress.
  - `GET /api/jobs/{id}/result` — download: the single output image, or a zip for
    a batch.
  - `GET /api/device` — active device label, shown in the UI.
- **Depends on:** `server/jobs`.

### web/ (frontend)
- **Does:** Drag-and-drop / file picker (single or multiple), dropdowns for **Scale**
  (2x/4x) and **Content** (Photo/Anime), an Upscale button, per-file progress, a
  before/after preview (comparison slider) for the active image, and download
  buttons (single file, plus "Download all (zip)" for batch). Displays the live
  device label so the user knows whether it's running on GPU/NPU/CPU.

### main.py (launcher)
- Starts uvicorn on `127.0.0.1:8000` (port configurable) and opens the default
  browser to that URL. `run.ps1` wraps this for one-click start on Windows.

## 6. Data flow

1. User runs the launcher → browser opens `http://127.0.0.1:8000`.
2. UI calls `GET /api/device` and shows e.g. "Running on GPU (DirectML)".
3. User adds image(s), picks **Scale** + **Content**, clicks **Upscale**.
4. Frontend `POST /api/jobs` (multipart) → backend creates a job, enqueues work on
   the worker thread, returns `job_id`.
5. Frontend subscribes to `GET /api/jobs/{id}/events` (SSE) for per-file progress.
6. Worker upscales each file: ensure model → tiled inference → scale adjust → save
   output to a temp dir.
7. On completion, UI shows the before/after preview and download link(s).
8. Download via `GET /api/jobs/{id}/result` (single image, or zip for batch).
   Temp results are cleaned up after a TTL.

## 7. Engine details

### Provider selection & fallback
On startup the engine picks the best available provider for the machine and records
it. If the accelerated provider fails to initialize (driver issue, missing runtime),
it automatically falls back to `CPUExecutionProvider` and the UI reflects the change.

### Models
- **Photo:** `realesr-general-x4v3` (fast general-purpose model; keeps the ARM/CPU
  fallback path usable). Native 4x.
- **Anime/art:** `RealESRGAN_x4plus_anime_6B`. Native 4x.
- Models are used in **ONNX** form. Float ONNX for x64 (DirectML) and CPU; a
  **quantized** variant for the ARM NPU (see §8).

### Scale handling
Both models are natively 4x. The UI offers **2x and 4x**:
- 4x → use the model output directly.
- 2x → run the 4x model, then high-quality **Lanczos downscale to 2x**.

This keeps the model count to two and gives consistent quality.

### Model acquisition (download on first run)
On first use, `models.py` downloads the required artifact from a **pinned URL** into
a local cache (`models/`), verifies a checksum, and reuses it thereafter. A manual
placement path is supported for fully-offline machines (drop the file into `models/`).
Artifacts are resolved **per architecture** — x64/CPU get the float ONNX; ARM gets
the NPU-ready quantized artifact.

## 8. ARM NPU (QNN) workstream — highest risk

The user chose to build the NPU path now, so this is called out explicitly.

- **Approach:** Run Real-ESRGAN on the Hexagon NPU via ONNX Runtime's
  `QNNExecutionProvider` (HTP backend), using the native `onnxruntime-qnn` arm64
  wheel.
- **Why it's risky:**
  - The HTP backend generally requires a **quantized** model (QDQ int8/int16) or a
    precompiled QNN context binary; float32 models have limited NPU support.
  - Super-resolution quality is **sensitive to quantization** — naive int8 can
    introduce visible artifacts.
  - Some ops (e.g. certain upsample / pixel-shuffle patterns) may not be
    NPU-supported and will partition back to CPU, reducing the speedup.
- **Mitigations / plan:**
  1. **Early hardware spike** on the actual Snapdragon machine before building UI
     around the NPU — confirm a model runs on HTP and measure quality + speed.
  2. Prefer a **pre-optimized SR model** (e.g. from Qualcomm AI Hub) over
     quantizing from scratch, if a suitable one exists; otherwise evaluate 16-bit
     quantization to protect quality.
  3. Keep **CPU fallback** on ARM so the app is always functional even if a given
     image/model doesn't run cleanly on the NPU.

## 9. Error handling

- **Accelerator init failure** (GPU/NPU) → automatic CPU fallback + UI notice.
- **Invalid / corrupt / unsupported file** → per-file validation error; in batch,
  skip and continue, reporting which file failed.
- **Very large image / out-of-memory** → tiling mitigates; on a tile failure, retry
  once with a smaller tile, else report a clear error.
- **Model download failure** → clear error with retry and manual-placement
  instructions.
- **Unknown / expired job id** → 404; temp results cleaned up after a TTL.

## 10. Testing strategy

- **Engine unit tests (CPU, no GPU needed):**
  - tiling: stitched output has correct dimensions; overlapping seams blend without
    hard edges.
  - providers: mocked architecture → expected provider order and labels.
  - scale: 4x→2x downscale math produces the right output size.
  - models: uses a cached file when present; download path mocked.
- **Engine integration test:** `upscale()` on a tiny fixture image using the CPU
  provider → output has expected dimensions and is a valid image.
- **API tests:** `POST /api/jobs` → poll/stream → download, on a small image with
  CPU; a batch with one deliberately-bad file → others succeed and the bad one is
  reported.
- **Manual hardware verification (cannot be automated here):**
  - x64 machine: confirm DirectML is selected and accelerates.
  - ARM machine: the §8 NPU spike — confirm QNN runs, measure speed/quality, confirm
    CPU fallback.

## 11. Risks & open questions

- **NPU quantization quality/perf** (§8) — biggest unknown; resolved by the spike.
- **ONNX model sourcing** — need verified ONNX exports of `realesr-general-x4v3` and
  `RealESRGAN_x4plus_anime_6B` (pre-converted, or convert from the official `.pth`
  with a small script) and their checksums/URLs for the downloader.
- **Per-arch dependency install** — `onnxruntime-directml` (x64) and
  `onnxruntime-qnn` (arm64) are different, partly mutually-exclusive packages, so
  setup must install the right one per machine (see §13).
- **CPU speed on ARM** before the NPU path lands — large 4x images may be slow; the
  fast general model partly mitigates.

## 12. Out of scope (for now)

- Non-Windows platforms (macOS/Linux) — design stays portable but isn't a target.
- User accounts, remote/hosted use, multi-user concurrency.
- Video upscaling.
- Advanced editing (crop, denoise sliders, face enhancement / GFPGAN).
- Packaging into a single installer/exe — launcher script is enough initially.

## 13. Dependencies

Common: `fastapi`, `uvicorn[standard]`, `python-multipart`, `pillow`, `numpy`.

Per architecture (install the matching one):
- **x64:** `onnxruntime-directml`
- **arm64:** `onnxruntime-qnn` (includes the CPU EP for fallback)

A small setup step detects `platform.machine()` and installs the correct ONNX
Runtime package; `requirements/` holds the per-arch lists.
