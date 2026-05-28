# Local Image Upscaler — Core App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 100%-local web app that upscales images with Real-ESRGAN via ONNX Runtime, running on both Windows-x64 (DirectML GPU) and Windows-ARM (CPU now; NPU in Plan 2).

**Architecture:** A FastAPI server bound to `127.0.0.1` serves a static browser UI and runs upscaling on a background worker thread. A web-independent `engine` package (provider selection, tiling, model management, upscaling) is unit-tested on CPU with a fake ONNX session; a thin `server` layer exposes upload/status/result endpoints.

**Tech Stack:** Python 3.13/3.14 (native arm64 on the Snapdragon machine), FastAPI, uvicorn, ONNX Runtime (`-directml` GPU on x64 / base CPU on ARM for Plan 1), Pillow, NumPy. Vanilla HTML/CSS/JS frontend. pytest + httpx for tests. (NPU via `onnxruntime-qnn` is Plan 2 and requires Python 3.12 on win-arm64 — only a cp312 wheel exists.)

**Scope:** This is **Plan 1 of 2**. It delivers a working upscaler (GPU on x64, CPU on ARM). **Plan 2** (ARM NPU via QNN) is written separately after Task 9 here, because its concrete steps depend on the hardware spike. ARM NPU acceleration is therefore intentionally **out of scope for this plan**.

---

## File Structure

| File | Responsibility |
|---|---|
| `.gitignore` | Ignore venv, caches, downloaded models, temp work dirs |
| `requirements/base.txt` | Runtime deps shared by all machines |
| `requirements/x64.txt` | base + `onnxruntime-directml` |
| `requirements/arm64.txt` | base + `onnxruntime-qnn` |
| `requirements/dev.txt` | Test tooling (`pytest`, `httpx`) |
| `engine/__init__.py` | Package marker |
| `engine/providers.py` | Detect arch → ordered ONNX Runtime providers + device label |
| `engine/tiling.py` | Overlapping-tile inference with feathered stitching |
| `engine/models.py` | Resolve/cache/download ONNX models; build ORT session |
| `engine/upscaler.py` | Orchestrate: model → tiled inference → scale → output |
| `server/__init__.py` | Package marker |
| `server/jobs.py` | In-memory job registry + background worker (single + batch) |
| `server/routes.py` | HTTP endpoints (`/api/device`, `/api/jobs...`) |
| `server/app.py` | FastAPI app factory; mounts routes + static UI |
| `web/index.html` | UI markup |
| `web/app.js` | UI logic: submit job, poll progress, download |
| `web/style.css` | Minimal styling |
| `scripts/convert_to_onnx.py` | One-time: official `.pth` → ONNX into `models/` |
| `main.py` | Launcher: start uvicorn, open browser |
| `run.ps1` | Windows setup + launch (per-arch install) |
| `tests/test_*.py` | Unit + API tests (CPU only, no GPU needed) |

**Model files note:** `engine/models.py` works with `url`/`sha256` left empty — it then expects the `.onnx` file to already be in `models/` (produced by `scripts/convert_to_onnx.py` or copied between machines). This is intentional, not a placeholder. Filling `url`+`sha256` later upgrades it to true download-on-first-run.

---

## Task 1: Project scaffolding & dependencies

**Files:**
- Create: `.gitignore`, `requirements/base.txt`, `requirements/x64.txt`, `requirements/arm64.txt`, `requirements/dev.txt`, `engine/__init__.py`, `server/__init__.py`, `tests/__init__.py`

- [ ] **Step 1: Create `.gitignore`**

```gitignore
__pycache__/
*.pyc
.venv/
venv/
models/
*.onnx
*.pth
*.part
.work/
.pytest_cache/
```

- [ ] **Step 2: Create requirements files**

`requirements/base.txt`:
```text
fastapi>=0.110
uvicorn>=0.29
python-multipart>=0.0.9
pillow>=10.0
numpy>=1.26
```

`requirements/x64.txt`:
```text
-r base.txt
onnxruntime-directml>=1.18
```

`requirements/arm64.txt`:
```text
-r base.txt
# Plan 1 runs on CPU on ARM. Plan 2 (NPU) swaps this for onnxruntime-qnn,
# which has only a cp312 win-arm64 wheel (needs Python 3.12).
onnxruntime>=1.18
```

`requirements/dev.txt`:
```text
pytest>=8.0
httpx>=0.27
```

- [ ] **Step 3: Create empty package markers**

Create empty files: `engine/__init__.py`, `server/__init__.py`, `tests/__init__.py`.

- [ ] **Step 4: Create a working dev environment**

Run:
```bash
python -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/pip install -r requirements/x64.txt -r requirements/dev.txt
```
Expected: installs succeed. (On an ARM dev machine use `requirements/arm64.txt` instead of `x64.txt`.)

- [ ] **Step 5: Commit**

```bash
git add .gitignore requirements engine/__init__.py server/__init__.py tests/__init__.py
git commit -m "chore: project scaffolding and dependencies"
```

---

## Task 2: Execution provider selection (`engine/providers.py`)

**Files:**
- Create: `engine/providers.py`
- Test: `tests/test_providers.py`

ONNX Runtime tries providers in the order given and **falls back automatically** to the next one if the first fails to initialize — so returning `["DmlExecutionProvider", "CPUExecutionProvider"]` gives GPU-with-CPU-fallback for free.

- [ ] **Step 1: Write the failing test**

`tests/test_providers.py`:
```python
import platform

import onnxruntime as ort

from engine import providers


def test_select_providers_x64(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(ort, "get_available_providers",
                        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert providers.select_providers() == ["DmlExecutionProvider", "CPUExecutionProvider"]


def test_select_providers_arm(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(ort, "get_available_providers",
                        lambda: ["QNNExecutionProvider", "CPUExecutionProvider"])
    assert providers.select_providers() == ["QNNExecutionProvider", "CPUExecutionProvider"]


def test_select_providers_cpu_only_fallback(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert providers.select_providers() == ["CPUExecutionProvider"]


def test_expected_device_label(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(ort, "get_available_providers",
                        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert providers.expected_device_label() == "GPU (DirectML)"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/test_providers.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.providers'`.

- [ ] **Step 3: Write the implementation**

`engine/providers.py`:
```python
import platform

import onnxruntime as ort

_LABELS = {
    "DmlExecutionProvider": "GPU (DirectML)",
    "QNNExecutionProvider": "NPU (QNN)",
    "CPUExecutionProvider": "CPU",
}


def select_providers():
    """Ordered ONNX Runtime execution providers to try on this machine.

    ORT falls back to the next provider automatically if one fails to init.
    """
    machine = platform.machine().lower()
    available = set(ort.get_available_providers())
    if machine in ("arm64", "aarch64"):
        preferred = ["QNNExecutionProvider", "CPUExecutionProvider"]
    else:
        preferred = ["DmlExecutionProvider", "CPUExecutionProvider"]
    selected = [p for p in preferred if p in available]
    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    return selected


def expected_device_label():
    """Label for the provider we expect to use, without loading a model."""
    first = select_providers()[0]
    return _LABELS.get(first, first)


def device_label(session):
    """Label for the provider a live ORT session actually selected."""
    first = session.get_providers()[0]
    return _LABELS.get(first, first)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/test_providers.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/providers.py tests/test_providers.py
git commit -m "feat: arch-aware ONNX Runtime provider selection"
```

---

## Task 3: Tiled inference (`engine/tiling.py`)

**Files:**
- Create: `engine/tiling.py`
- Test: `tests/test_tiling.py`

- [ ] **Step 1: Write the failing test**

`tests/test_tiling.py`:
```python
import numpy as np

from engine.tiling import run_tiled


def test_identity_reconstructs():
    rng = np.random.default_rng(0)
    img = (rng.random((100, 80, 3)) * 255).astype(np.uint8)
    out = run_tiled(img, lambda t: t.astype(np.float32), scale=1, tile=32, overlap=8)
    assert out.shape == (100, 80, 3)
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 2.0


def test_scale2_output_size():
    rng = np.random.default_rng(1)
    img = (rng.random((50, 40, 3)) * 255).astype(np.uint8)

    def fake_up(tile):
        return np.repeat(np.repeat(tile, 2, axis=0), 2, axis=1).astype(np.float32)

    out = run_tiled(img, fake_up, scale=2, tile=32, overlap=8)
    assert out.shape == (100, 80, 3)


def test_progress_reaches_one():
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    seen = []
    run_tiled(img, lambda t: t.astype(np.float32), scale=1, tile=16, overlap=4,
              progress=seen.append)
    assert seen and abs(seen[-1] - 1.0) < 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/test_tiling.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.tiling'`.

- [ ] **Step 3: Write the implementation**

`engine/tiling.py`:
```python
import numpy as np


def _feather(h, w, overlap):
    """Weight mask that ramps up over `overlap` px at each edge to blend seams."""
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    if overlap > 0:
        ramp = (np.arange(overlap, dtype=np.float32) + 1.0) / (overlap + 1.0)
        ny = min(overlap, h)
        wy[:ny] = np.minimum(wy[:ny], ramp[:ny])
        wy[-ny:] = np.minimum(wy[-ny:], ramp[:ny][::-1])
        nx = min(overlap, w)
        wx[:nx] = np.minimum(wx[:nx], ramp[:nx])
        wx[-nx:] = np.minimum(wx[-nx:], ramp[:nx][::-1])
    return np.outer(wy, wx)[:, :, None]


def run_tiled(image, infer_fn, scale, tile=256, overlap=16, progress=None):
    """Upscale `image` (H,W,3 uint8) by `scale` using `infer_fn` on overlapping tiles.

    `infer_fn` receives a (h,w,3) uint8 tile and returns a (h*scale, w*scale, 3)
    array in 0..255. Tiles are blended with feathered weights to hide seams.
    Returns a (H*scale, W*scale, 3) uint8 array.
    """
    height, width = image.shape[:2]
    acc = np.zeros((height * scale, width * scale, 3), dtype=np.float32)
    wacc = np.zeros((height * scale, width * scale, 1), dtype=np.float32)
    step = max(1, tile - overlap)
    ys = list(range(0, height, step))
    xs = list(range(0, width, step))
    total = len(ys) * len(xs)
    done = 0
    for y in ys:
        for x in xs:
            y1, x1 = min(y + tile, height), min(x + tile, width)
            y0, x0 = max(0, y1 - tile), max(0, x1 - tile)
            patch = image[y0:y1, x0:x1]
            up = np.asarray(infer_fn(patch), dtype=np.float32)
            ph, pw = patch.shape[:2]
            mask = _feather(ph * scale, pw * scale, overlap * scale)
            oy0, ox0 = y0 * scale, x0 * scale
            acc[oy0:oy0 + ph * scale, ox0:ox0 + pw * scale] += up * mask
            wacc[oy0:oy0 + ph * scale, ox0:ox0 + pw * scale] += mask
            done += 1
            if progress:
                progress(done / total)
    wacc[wacc == 0] = 1.0
    return np.clip(acc / wacc, 0, 255).astype(np.uint8)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/test_tiling.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/tiling.py tests/test_tiling.py
git commit -m "feat: overlapping-tile inference with feathered stitching"
```

---

## Task 4: Model management (`engine/models.py`)

**Files:**
- Create: `engine/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: Write the failing test**

`tests/test_models.py`:
```python
import hashlib

import pytest

from engine import models


def test_ensure_model_uses_existing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    monkeypatch.setitem(models.MODELS, "photo",
                        {"filename": "p.onnx", "url": "", "sha256": ""})
    target = tmp_path / "p.onnx"
    target.write_bytes(b"fake-onnx")
    assert models.ensure_model("photo") == target


def test_ensure_model_missing_no_url_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    monkeypatch.setitem(models.MODELS, "photo",
                        {"filename": "p.onnx", "url": "", "sha256": ""})
    with pytest.raises(FileNotFoundError):
        models.ensure_model("photo")


def test_ensure_model_downloads_and_verifies(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    payload = b"downloaded-onnx"
    digest = hashlib.sha256(payload).hexdigest()

    def fake_urlretrieve(url, dest):
        with open(dest, "wb") as f:
            f.write(payload)

    monkeypatch.setattr(models.urllib.request, "urlretrieve", fake_urlretrieve)
    monkeypatch.setitem(models.MODELS, "photo",
                        {"filename": "p.onnx", "url": "http://x/p.onnx", "sha256": digest})
    out = models.ensure_model("photo")
    assert out.read_bytes() == payload


def test_ensure_model_bad_checksum_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)

    def write_wrong(url, dest):
        with open(dest, "wb") as f:
            f.write(b"wrong")

    monkeypatch.setattr(models.urllib.request, "urlretrieve", write_wrong)
    monkeypatch.setitem(models.MODELS, "photo",
                        {"filename": "p.onnx", "url": "http://x/p.onnx", "sha256": "deadbeef"})
    with pytest.raises(RuntimeError):
        models.ensure_model("photo")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/test_models.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.models'`.

- [ ] **Step 3: Write the implementation**

`engine/models.py`:
```python
import hashlib
import os
import urllib.request
from pathlib import Path

import onnxruntime as ort

from engine.providers import select_providers

MODELS_DIR = Path(os.environ.get(
    "UPSCALER_MODELS_DIR",
    Path(__file__).resolve().parent.parent / "models",
))

NATIVE_SCALE = 4

# `url` and `sha256` are optional. If empty, the file must already exist in
# MODELS_DIR (produced by scripts/convert_to_onnx.py or copied manually).
MODELS = {
    "photo": {"filename": "realesr-general-x4v3.onnx", "url": "", "sha256": ""},
    "anime": {"filename": "realesrgan-x4plus-anime.onnx", "url": "", "sha256": ""},
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(content):
    """Return the local path to the ONNX model for `content`, fetching if needed."""
    if content not in MODELS:
        raise KeyError(f"unknown content type: {content!r}")
    spec = MODELS[content]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / spec["filename"]
    if dest.exists() and (not spec["sha256"] or _sha256(dest) == spec["sha256"]):
        return dest
    if not spec["url"]:
        raise FileNotFoundError(
            f"{spec['filename']} not found in {MODELS_DIR} and no download URL set. "
            f"Run scripts/convert_to_onnx.py or place the file manually."
        )
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(spec["url"], tmp)
    if spec["sha256"] and _sha256(tmp) != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {spec['filename']}")
    tmp.replace(dest)
    return dest


def load_session(content):
    """Build an ONNX Runtime session for `content` using this machine's providers."""
    path = ensure_model(content)
    return ort.InferenceSession(str(path), providers=select_providers())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/test_models.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/models.py tests/test_models.py
git commit -m "feat: ONNX model resolve/download/cache with checksum"
```

---

## Task 5: Upscale orchestration (`engine/upscaler.py`)

**Files:**
- Create: `engine/upscaler.py`
- Test: `tests/test_upscaler.py`

- [ ] **Step 1: Write the failing test**

`tests/test_upscaler.py`:
```python
import numpy as np
from PIL import Image

from engine.upscaler import upscale


class FakeSession:
    """Nearest-neighbour 4x stand-in for an ONNX model."""

    def get_inputs(self):
        class _Input:
            name = "input"
        return [_Input()]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, feeds):
        x = next(iter(feeds.values()))            # 1,C,H,W float 0..1
        y = np.repeat(np.repeat(x, 4, axis=2), 4, axis=3)
        return [y]


def test_upscale_4x_size():
    img = Image.new("RGB", (16, 16), (120, 30, 200))
    out = upscale(img, "photo", scale=4, session=FakeSession())
    assert out.size == (64, 64)


def test_upscale_2x_size():
    img = Image.new("RGB", (16, 16), (10, 220, 90))
    out = upscale(img, "photo", scale=2, session=FakeSession())
    assert out.size == (32, 32)


def test_upscale_preserves_solid_color():
    img = Image.new("RGB", (24, 24), (200, 100, 50))
    out = upscale(img, "photo", scale=4, session=FakeSession())
    arr = np.array(out)
    assert abs(int(arr[..., 0].mean()) - 200) < 3
    assert abs(int(arr[..., 1].mean()) - 100) < 3
    assert abs(int(arr[..., 2].mean()) - 50) < 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/test_upscaler.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'engine.upscaler'`.

- [ ] **Step 3: Write the implementation**

`engine/upscaler.py`:
```python
import numpy as np
from PIL import Image

from engine.models import NATIVE_SCALE, load_session
from engine.tiling import run_tiled


def _make_infer_fn(session):
    input_name = session.get_inputs()[0].name

    def infer(tile_uint8):
        x = tile_uint8.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None]       # 1,C,H,W
        y = session.run(None, {input_name: x})[0]
        y = np.squeeze(np.asarray(y), 0)
        y = np.transpose(y, (1, 2, 0))             # H,W,C
        return np.clip(y, 0.0, 1.0) * 255.0

    return infer


def upscale(image, content, scale, progress=None, session=None):
    """Upscale a PIL image by `scale` (2 or 4) using the model for `content`.

    Always runs the native 4x model, then Lanczos-downscales for 2x.
    `session` can be injected for testing; otherwise it is loaded by `content`.
    """
    if session is None:
        session = load_session(content)
    rgb = np.array(image.convert("RGB"))
    out = run_tiled(rgb, _make_infer_fn(session), scale=NATIVE_SCALE,
                    tile=256, overlap=16, progress=progress)
    result = Image.fromarray(out)
    if scale != NATIVE_SCALE:
        result = result.resize((image.width * scale, image.height * scale), Image.LANCZOS)
    return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/test_upscaler.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/upscaler.py tests/test_upscaler.py
git commit -m "feat: upscale pipeline (tiled 4x inference + scale adjust)"
```

---

## Task 6: Job manager (`server/jobs.py`)

**Files:**
- Create: `server/jobs.py`
- Test: `tests/test_jobs.py`

- [ ] **Step 1: Write the failing test**

`tests/test_jobs.py`:
```python
import time

from PIL import Image

from server.jobs import JobManager


def _stub_upscale(image, content, scale):
    return image.resize((image.width * scale, image.height * scale))


def _wait(job, timeout=5.0):
    start = time.time()
    while job.status != "done" and time.time() - start < timeout:
        time.sleep(0.01)
    return job


def test_single_job_completes(tmp_path):
    mgr = JobManager(tmp_path, _stub_upscale)
    job_id = mgr.create([("a.png", Image.new("RGB", (8, 8)))],
                        {"scale": 4, "content": "photo"})
    job = _wait(mgr.get(job_id))
    assert job.status == "done"
    assert job.files[0].status == "done"
    assert job.progress == 1.0


def test_batch_continues_after_one_failure(tmp_path):
    def flaky(image, content, scale):
        if image.width == 1:
            raise ValueError("bad image")
        return image.resize((image.width * scale, image.height * scale))

    mgr = JobManager(tmp_path, flaky)
    job_id = mgr.create(
        [("ok.png", Image.new("RGB", (8, 8))),
         ("bad.png", Image.new("RGB", (1, 1))),
         ("ok2.png", Image.new("RGB", (8, 8)))],
        {"scale": 2, "content": "photo"})
    job = _wait(mgr.get(job_id))
    assert [f.status for f in job.files] == ["done", "error", "done"]
    assert "bad image" in job.files[1].error


def test_result_path_single_vs_zip(tmp_path):
    mgr = JobManager(tmp_path, _stub_upscale)
    one = mgr.create([("a.png", Image.new("RGB", (8, 8)))],
                     {"scale": 2, "content": "photo"})
    _wait(mgr.get(one))
    _, media_one, _ = mgr.result_path(one)
    assert media_one == "image/png"

    many = mgr.create([("a.png", Image.new("RGB", (8, 8))),
                       ("b.png", Image.new("RGB", (8, 8)))],
                      {"scale": 2, "content": "photo"})
    _wait(mgr.get(many))
    _, media_many, _ = mgr.result_path(many)
    assert media_many == "application/zip"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/test_jobs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'server.jobs'`.

- [ ] **Step 3: Write the implementation**

`server/jobs.py`:
```python
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


@dataclass
class FileResult:
    name: str
    status: str = "pending"   # pending | done | error
    error: str = ""
    output_path: str = ""


@dataclass
class Job:
    id: str
    options: dict
    files: list               # list[FileResult]
    progress: float = 0.0
    status: str = "running"   # running | done


class JobManager:
    def __init__(self, work_dir, upscale_fn, max_workers=1):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.upscale_fn = upscale_fn
        self.jobs = {}
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    def create(self, items, options):
        """items: list[(name, PIL.Image)]; options: {'scale': int, 'content': str}."""
        job_id = uuid.uuid4().hex
        job = Job(id=job_id, options=options,
                  files=[FileResult(name=name) for name, _ in items])
        with self.lock:
            self.jobs[job_id] = job
        self.executor.submit(self._run, job, items)
        return job_id

    def _run(self, job, items):
        out_dir = self.work_dir / job.id
        out_dir.mkdir(parents=True, exist_ok=True)
        total = len(items)
        for index, (name, image) in enumerate(items):
            file_result = job.files[index]
            try:
                result = self.upscale_fn(image, job.options["content"], job.options["scale"])
                out_path = out_dir / f"{Path(name).stem}_x{job.options['scale']}.png"
                result.save(out_path)
                file_result.output_path = str(out_path)
                file_result.status = "done"
            except Exception as exc:  # report per-file; keep batch going
                file_result.status = "error"
                file_result.error = str(exc)
            job.progress = (index + 1) / total
        job.status = "done"

    def get(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def result_path(self, job_id):
        """Return (path, media_type, filename) for download, or None if not ready."""
        job = self.get(job_id)
        if job is None or job.status != "done":
            return None
        done = [f for f in job.files if f.status == "done"]
        if not done:
            return None
        if len(done) == 1:
            path = Path(done[0].output_path)
            return path, "image/png", path.name
        zip_path = self.work_dir / job.id / "results.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for f in done:
                zf.write(f.output_path, Path(f.output_path).name)
        return zip_path, "application/zip", "results.zip"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/test_jobs.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add server/jobs.py tests/test_jobs.py
git commit -m "feat: background job manager for single + batch upscaling"
```

---

## Task 7: API routes + app factory (`server/routes.py`, `server/app.py`)

**Files:**
- Create: `server/routes.py`, `server/app.py`
- Test: `tests/test_api.py`

- [ ] **Step 1: Write the failing test**

`tests/test_api.py`:
```python
import io
import time

from PIL import Image
from fastapi.testclient import TestClient

from server.app import create_app


def _png_bytes(size=(8, 8), color=(100, 150, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _fake_upscale(image, content, scale):
    return image.resize((image.width * scale, image.height * scale))


def _client(tmp_path):
    return TestClient(create_app(upscale_fn=_fake_upscale, work_dir=tmp_path))


def _poll(client, job_id):
    for _ in range(200):
        status = client.get(f"/api/jobs/{job_id}").json()
        if status["status"] == "done":
            return status
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_device_endpoint(tmp_path):
    response = _client(tmp_path).get("/api/device")
    assert response.status_code == 200
    assert "device" in response.json()


def test_single_upscale_flow(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/api/jobs",
        data={"scale": "4", "content": "photo"},
        files=[("files", ("a.png", _png_bytes(), "image/png"))])
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    status = _poll(client, job_id)
    assert status["files"][0]["status"] == "done"
    result = client.get(f"/api/jobs/{job_id}/result")
    assert result.status_code == 200
    assert result.headers["content-type"] == "image/png"


def test_batch_returns_zip(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/api/jobs",
        data={"scale": "2", "content": "anime"},
        files=[("files", ("a.png", _png_bytes(), "image/png")),
               ("files", ("b.png", _png_bytes(), "image/png"))])
    job_id = response.json()["job_id"]
    _poll(client, job_id)
    result = client.get(f"/api/jobs/{job_id}/result")
    assert result.headers["content-type"] == "application/zip"


def test_unknown_job_404(tmp_path):
    assert _client(tmp_path).get("/api/jobs/nope").status_code == 404
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/test_api.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'server.app'`.

- [ ] **Step 3: Write `server/routes.py`**

```python
import io

from fastapi import File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

from engine.providers import expected_device_label


def register_routes(app, manager):
    @app.get("/api/device")
    def device():
        return {"device": expected_device_label()}

    @app.post("/api/jobs")
    async def create_job(files: list[UploadFile] = File(...),
                         scale: int = Form(...),
                         content: str = Form(...)):
        items = []
        for upload in files:
            data = await upload.read()
            image = Image.open(io.BytesIO(data)).convert("RGB")
            items.append((upload.filename, image))
        job_id = manager.create(items, {"scale": scale, "content": content})
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = manager.get(job_id)
        if job is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        return {
            "id": job.id,
            "status": job.status,
            "progress": job.progress,
            "files": [{"name": f.name, "status": f.status, "error": f.error}
                      for f in job.files],
        }

    @app.get("/api/jobs/{job_id}/result")
    def job_result(job_id: str):
        resolved = manager.result_path(job_id)
        if resolved is None:
            return JSONResponse({"error": "not ready"}, status_code=404)
        path, media_type, filename = resolved
        return FileResponse(str(path), media_type=media_type, filename=filename)
```

- [ ] **Step 4: Write `server/app.py`**

```python
import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from server.jobs import JobManager
from server.routes import register_routes

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app(upscale_fn=None, work_dir=None):
    if upscale_fn is None:
        from engine.upscaler import upscale as upscale_fn  # lazy: keeps tests onnx-free
    if work_dir is None:
        work_dir = Path(tempfile.gettempdir()) / "image-upscaler"
    manager = JobManager(work_dir, upscale_fn)
    app = FastAPI(title="Local Image Upscaler")
    register_routes(app, manager)
    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app
```

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/test_api.py -v`
Expected: PASS (4 passed).

- [ ] **Step 6: Commit**

```bash
git add server/routes.py server/app.py tests/test_api.py
git commit -m "feat: FastAPI routes and app factory"
```

---

## Task 8: Frontend (`web/`)

**Files:**
- Create: `web/index.html`, `web/app.js`, `web/style.css`

No unit test (vanilla DOM); verified manually in Task 10. Keep it small and dependency-free. Render the file list with `textContent` (not `innerHTML`) so user-supplied filenames can't inject markup.

- [ ] **Step 1: Create `web/index.html`**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Local Image Upscaler</title>
  <link rel="stylesheet" href="/style.css" />
</head>
<body>
  <main>
    <h1>Local Image Upscaler</h1>
    <p class="device">Device: <span id="device">…</span></p>

    <form id="form">
      <input type="file" id="files" accept="image/*" multiple required />
      <label>Scale
        <select id="scale">
          <option value="4">4×</option>
          <option value="2">2×</option>
        </select>
      </label>
      <label>Content
        <select id="content">
          <option value="photo">Photo</option>
          <option value="anime">Anime / Art</option>
        </select>
      </label>
      <button type="submit">Upscale</button>
    </form>

    <section id="status" hidden>
      <progress id="bar" max="1" value="0"></progress>
      <ul id="files-list"></ul>
      <a id="download" hidden>Download result</a>
    </section>
  </main>
  <script src="/app.js"></script>
</body>
</html>
```

- [ ] **Step 2: Create `web/app.js`**

```javascript
const byId = (id) => document.getElementById(id);

async function loadDevice() {
  try {
    const response = await fetch("/api/device");
    const data = await response.json();
    byId("device").textContent = data.device;
  } catch {
    byId("device").textContent = "unknown";
  }
}

function renderFiles(files) {
  const list = byId("files-list");
  list.replaceChildren();
  for (const file of files) {
    const item = document.createElement("li");
    const suffix = file.error ? ` — ${file.error}` : "";
    item.textContent = `${file.name}: ${file.status}${suffix}`;
    list.appendChild(item);
  }
}

async function pollJob(jobId) {
  while (true) {
    const status = await (await fetch(`/api/jobs/${jobId}`)).json();
    byId("bar").value = status.progress;
    renderFiles(status.files);
    if (status.status === "done") return;
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
}

byId("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = byId("files").files;
  if (!files.length) return;

  const form = new FormData();
  for (const file of files) form.append("files", file);
  form.append("scale", byId("scale").value);
  form.append("content", byId("content").value);

  byId("status").hidden = false;
  byId("download").hidden = true;
  byId("bar").value = 0;

  const { job_id } = await (await fetch("/api/jobs", { method: "POST", body: form })).json();
  await pollJob(job_id);

  const download = byId("download");
  download.href = `/api/jobs/${job_id}/result`;
  download.hidden = false;
});

loadDevice();
```

- [ ] **Step 3: Create `web/style.css`**

```css
:root { color-scheme: light dark; font-family: system-ui, sans-serif; }
body { margin: 0; display: grid; place-items: start center; padding: 2rem; }
main { width: min(640px, 100%); }
h1 { font-size: 1.4rem; }
.device { opacity: 0.8; }
form { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: end; margin: 1rem 0; }
label { display: flex; flex-direction: column; gap: 0.25rem; font-size: 0.85rem; }
select, button, input { padding: 0.5rem; font-size: 1rem; }
button { cursor: pointer; }
progress { width: 100%; height: 1rem; }
ul { padding-left: 1.2rem; }
a#download { display: inline-block; margin-top: 0.5rem; }
```

- [ ] **Step 4: Commit**

```bash
git add web/index.html web/app.js web/style.css
git commit -m "feat: minimal browser UI"
```

---

## Task 9: Model sourcing — convert official weights to ONNX (`scripts/convert_to_onnx.py`)

**Files:**
- Create: `scripts/convert_to_onnx.py`

This is the concrete resolution of the spec's "ONNX model sourcing" open question. Architectures match the official Real-ESRGAN configs: `realesr-general-x4v3` = `SRVGGNetCompact` (num_conv=32, prelu); `RealESRGAN_x4plus_anime_6B` = `RRDBNet` (num_block=6). Run once on an x64 machine with PyTorch.

- [ ] **Step 1: Create the conversion script**

`scripts/convert_to_onnx.py`:
```python
"""One-time: convert official Real-ESRGAN .pth weights to ONNX into models/.

Usage (on an x64 machine):
    pip install torch realesrgan basicsr
    python scripts/convert_to_onnx.py

Then either copy models/*.onnx to the other machine, or upload them to a release
and fill `url` + `sha256` in engine/models.py for download-on-first-run.
"""
import urllib.request
from pathlib import Path

import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan.archs.srvgg_arch import SRVGGNetCompact

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "realesr-general-x4v3.onnx": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "build": lambda: SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64,
                                         num_conv=32, upscale=4, act_type="prelu"),
    },
    "realesrgan-x4plus-anime.onnx": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "build": lambda: RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                                 num_block=6, num_grow_ch=32, scale=4),
    },
}


def _load_state_dict(url):
    pth = MODELS_DIR / Path(url).name
    if not pth.exists():
        urllib.request.urlretrieve(url, pth)
    state = torch.load(pth, map_location="cpu", weights_only=True)
    return state.get("params_ema") or state.get("params") or state


def main():
    for out_name, spec in SOURCES.items():
        model = spec["build"]()
        model.load_state_dict(_load_state_dict(spec["url"]), strict=True)
        model.train(False)   # inference mode
        dummy = torch.rand(1, 3, 64, 64)
        out_path = MODELS_DIR / out_name
        torch.onnx.export(
            model, dummy, str(out_path),
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {0: "n", 2: "h", 3: "w"},
                          "output": {0: "n", 2: "h", 3: "w"}},
            opset_version=17,
        )
        print("wrote", out_path)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the conversion (manual)**

Run in a throwaway/torch-enabled environment:
```bash
pip install torch realesrgan basicsr
python scripts/convert_to_onnx.py
```
Expected: `models/realesr-general-x4v3.onnx` and `models/realesrgan-x4plus-anime.onnx` are written. `models/` is gitignored, so the files stay local.

- [ ] **Step 3: (Optional) Record checksums for download-on-first-run**

If you want auto-download instead of copying files between machines, upload the two `.onnx` to a GitHub release, then compute and paste `url` + `sha256` into `MODELS` in `engine/models.py`:
```bash
python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" models/realesr-general-x4v3.onnx
```

- [ ] **Step 4: Commit**

```bash
git add scripts/convert_to_onnx.py
git commit -m "feat: script to convert Real-ESRGAN weights to ONNX"
```

---

## Task 10: Launcher + end-to-end manual run (`main.py`, `run.ps1`)

**Files:**
- Create: `main.py`, `run.ps1`

- [ ] **Step 1: Create `main.py`**

```python
import threading
import webbrowser

import uvicorn

from server.app import create_app


def main(host="127.0.0.1", port=8000):
    app = create_app()
    threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Create `run.ps1`**

```powershell
# Setup + launch on Windows. Detects CPU arch and installs the matching ONNX Runtime.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)

if (-not (Test-Path ".venv")) { python -m venv .venv }
& ".venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip

if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
    pip install -r requirements/arm64.txt
} else {
    pip install -r requirements/x64.txt
}

python main.py
```

- [ ] **Step 3: Manual end-to-end verification**

Pre-req: Task 9 produced the `.onnx` files in `models/`.
Run: `.\run.ps1`
Expected:
1. Browser opens at `http://127.0.0.1:8000/`.
2. "Device:" shows `GPU (DirectML)` on x64 (or `CPU` on ARM until Plan 2).
3. Upload a photo, choose 4× + Photo, click Upscale → progress bar fills, a download link appears, and the downloaded PNG is 4× the input dimensions and visibly sharper.
4. Select two images at once → result downloads as `results.zip`.

- [ ] **Step 4: Commit**

```bash
git add main.py run.ps1
git commit -m "feat: launcher and Windows run script"
```

---

## Task 11: Real model end-to-end test on CPU (`tests/test_e2e_real_model.py`)

**Files:**
- Create: `tests/test_e2e_real_model.py`

Validates the real ONNX I/O assumption (RGB, NCHW, 0..1) end-to-end. Skips cleanly when models aren't present, so the suite stays green without them.

- [ ] **Step 1: Write the test**

`tests/test_e2e_real_model.py`:
```python
import numpy as np
import pytest
from PIL import Image

from engine import models
from engine.upscaler import upscale


def _models_available():
    try:
        models.ensure_model("photo")
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _models_available(),
                    reason="ONNX models not present; run scripts/convert_to_onnx.py")
def test_real_photo_upscale_4x():
    img = Image.new("RGB", (32, 32), (128, 64, 32))
    out = upscale(img, "photo", scale=4)
    assert out.size == (128, 128)
    assert np.array(out).std() < 30  # a solid-colour input stays roughly solid
```

- [ ] **Step 2: Run with models present**

Run: `.venv/Scripts/pytest tests/test_e2e_real_model.py -v`
Expected: PASS if `models/` is populated (Task 9); otherwise SKIPPED.

- [ ] **Step 3: Run the full suite**

Run: `.venv/Scripts/pytest -v`
Expected: all tests PASS (Task 11 may show SKIPPED if no models).

- [ ] **Step 4: Commit**

```bash
git add tests/test_e2e_real_model.py
git commit -m "test: real-model end-to-end upscale on CPU"
```

---

## Spec coverage (self-review)

| Spec section | Covered by |
|---|---|
| §3 local web app / FastAPI / static frontend | Tasks 7, 8, 10 |
| §3 single + batch | Tasks 6, 7 (zip for batch) |
| §3 Scale + Content controls | Tasks 5, 8 |
| §3/§7 ONNX Runtime, per-machine providers | Task 2 |
| §1/§7 DirectML on x64, CPU on ARM | Task 2 (QNN/NPU → Plan 2) |
| §7 models: download-on-first-run + manual placement | Tasks 4, 9 |
| §7 scale: native 4x then Lanczos downscale to 2x | Task 5 |
| §9 provider init failure → CPU fallback | Task 2 (ordered providers) |
| §9 bad file → skip & report in batch | Task 6 |
| §9 model missing → clear error | Task 4 |
| §9 large image → tiling | Task 3 |
| §10 engine tested on CPU; API tests | Tasks 2–7, 11 |

**Deferred from spec (intentional, with rationale):**
- **ARM NPU (QNN)** — Plan 2, per the scope split.
- **SSE progress** — replaced with simple polling (Task 8); the GET status snapshot satisfies the requirement for a local single-user app. SSE can be added later.
- **OOM shrink-and-retry** — fixed-size tiling (Task 3) already bounds per-tile memory; adaptive tile sizing is a v2 enhancement.
- **Temp-result TTL cleanup** — single-user local app; cleanup-on-restart is sufficient for v1.
