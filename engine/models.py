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
