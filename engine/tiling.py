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
