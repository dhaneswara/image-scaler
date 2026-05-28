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
