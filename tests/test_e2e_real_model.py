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
