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
