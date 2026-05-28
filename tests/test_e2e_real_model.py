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
    color = (128, 64, 32)
    img = Image.new("RGB", (32, 32), color)
    out = upscale(img, "photo", scale=4)
    assert out.size == (128, 128)
    # A solid-colour input must stay spatially uniform with its colour preserved.
    # (Total std is dominated by inter-channel differences, not spatial variation,
    # so check per-channel spatial std is ~zero and the mean matches the input.)
    pixels = np.array(out).astype(np.float32).reshape(-1, 3)
    assert (pixels.std(axis=0) < 5).all()
    assert np.allclose(pixels.mean(axis=0), color, atol=10)
