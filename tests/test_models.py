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
