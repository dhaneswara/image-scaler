"""One-time: convert official Real-ESRGAN .pth weights to ONNX into models/.

Self-contained: the two model architectures are vendored below (adapted from the
BSD-3-licensed Real-ESRGAN / BasicSR projects), so this does NOT require the
`basicsr`/`realesrgan` packages, which fail to build on recent Python versions.

Usage:
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install onnx onnxscript            # required by torch's ONNX exporter
    python scripts/convert_to_onnx.py

Then either copy models/*.onnx to the other machine, or upload them to a release
and fill `url` + `sha256` in engine/models.py for download-on-first-run.
"""
import sys
import urllib.request
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

# torch.onnx's progress logger prints emoji; make stdout tolerate them on
# Windows consoles (cp1252) so the export doesn't die on a UnicodeEncodeError.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# --- Vendored architectures (Real-ESRGAN / BasicSR, BSD-3-Clause) ---

class SRVGGNetCompact(nn.Module):
    """Compact VGG-style super-resolution net (realesr-general-x4v3)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16,
                 upscale=4, act_type="prelu"):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(self._act(act_type, num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(self._act(act_type, num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    @staticmethod
    def _act(act_type, num_feat):
        if act_type == "relu":
            return nn.ReLU(inplace=True)
        if act_type == "prelu":
            return nn.PReLU(num_parameters=num_feat)
        if act_type == "leakyrelu":
            return nn.LeakyReLU(negative_slope=0.1, inplace=True)
        raise ValueError(f"unknown act_type: {act_type!r}")

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        out = out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Residual-in-Residual Dense Block net (RealESRGAN_x4plus_anime_6B)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                 num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(
            *[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


SOURCES = {
    "realesr-general-x4v3.onnx": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "build": lambda: SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64,
                                         num_conv=32, upscale=4, act_type="prelu"),
    },
    "realesrgan-x4plus-anime.onnx": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "build": lambda: RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                                 num_block=6, num_grow_ch=32),
    },
}


def _load_state_dict(url):
    pth = MODELS_DIR / Path(url).name
    if not pth.exists():
        urllib.request.urlretrieve(url, pth)
    state = torch.load(pth, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        state = state.get("params_ema") or state.get("params") or state
    return state


def main():
    for out_name, spec in SOURCES.items():
        model = spec["build"]()
        model.load_state_dict(_load_state_dict(spec["url"]), strict=True)
        model.train(False)  # inference mode
        dummy = torch.rand(1, 3, 64, 64)
        out_path = MODELS_DIR / out_name
        torch.onnx.export(
            model, dummy, str(out_path),
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {0: "n", 2: "h", 3: "w"},
                          "output": {0: "n", 2: "h", 3: "w"}},
            opset_version=17,
        )
        # The exporter may split weights into a sibling .onnx.data file; inline
        # them so each model is a single self-contained .onnx file.
        proto = onnx.load(str(out_path))
        onnx.save(proto, str(out_path), save_as_external_data=False)
        data_file = out_path.with_name(out_path.name + ".data")
        if data_file.exists():
            data_file.unlink()
        print("wrote", out_path)


if __name__ == "__main__":
    main()
