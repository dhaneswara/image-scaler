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
