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
