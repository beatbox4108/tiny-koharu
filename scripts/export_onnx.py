"""Export quantized .tkh2 models to standalone end-to-end ONNX files.

Graph signature:
  Input:  rgb_u8  (uint8,   shape [batch, H, W, 3], RGB in 0..255)
  Output: score   (float32, shape [batch],          NSFW score in 0.0..1.0)

The exact BT.601 integer-equivalent RGB->YCbCr conversion (and Y-only slicing
for 1ch comic models) and Sigmoid activation are embedded inside the ONNX graph,
so callers only need to pass resized RGB uint8 pixels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
import torch.nn as nn

from tiny_koharu.export.quantize_v2 import load_tkh2_into_model


class EndToEndOnnxWrapper(nn.Module):
    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, rgb_u8: torch.Tensor) -> torch.Tensor:
        rgb_f = rgb_u8.to(torch.float32)
        r = rgb_f[..., 0]
        g = rgb_f[..., 1]
        b = rgb_f[..., 2]
        y = torch.floor((77.0 * r + 150.0 * g + 29.0 * b) * (1.0 / 256.0)) - 128.0
        if self.core.stem.conv.in_channels == 1:
            x = y.unsqueeze(1) * (1.0 / 128.0)
        else:
            cb = torch.floor((-43.0 * r - 85.0 * g + 128.0 * b) * (1.0 / 256.0))
            cr = torch.floor((128.0 * r - 107.0 * g - 21.0 * b) * (1.0 / 256.0))
            x = torch.stack([y, cb, cr], dim=1) * (1.0 / 128.0)
        return torch.sigmoid(self.core(x))


def export_tkh2_to_onnx(model_path: Path, out_path: Path, img_size: int, opset: int = 18) -> None:
    core = load_tkh2_into_model(model_path)
    core.eval()
    wrapper = EndToEndOnnxWrapper(core).eval()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, img_size, img_size, 3), dtype=torch.uint8)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["rgb_u8"],
        output_names=["score"],
        dynamic_axes={"rgb_u8": {0: "batch"}, "score": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )

    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    print(f"Exported {out_path} ({out_path.stat().st_size:,} bytes, input=[B,{img_size},{img_size},3] uint8)")


def main() -> None:
    p = argparse.ArgumentParser(description="Export .tkh2 model to end-to-end ONNX")
    p.add_argument("--model", type=Path, required=True, help="Path to .tkh2 file")
    p.add_argument("--out", type=Path, required=True, help="Output .onnx path")
    p.add_argument("--img-size", type=int, required=True, help="Input square size (128 or 256)")
    p.add_argument("--opset", type=int, default=18, help="ONNX opset version (default: 18)")
    args = p.parse_args()
    export_tkh2_to_onnx(args.model, args.out, args.img_size, opset=args.opset)


if __name__ == "__main__":
    main()
