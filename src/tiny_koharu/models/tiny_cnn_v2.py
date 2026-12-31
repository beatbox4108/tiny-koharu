"""TinyKoharuV2: Deeper 2KB CNN with HardSwish, 5x5 DWConv, residual connections, and 2x2 SPP."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny_koharu.models.tiny_cnn import _fold_conv_bn, fake_quant_fp16, fake_quant_sym


@dataclass(frozen=True)
class V2Preset:
    name: str
    c0: int
    c1: int
    c2: int
    pw_bits: int  # 8 for pure INT8, 4 for hybrid (DW=INT8, PW=INT4)
    bias_bits: int = 8


V2_PRESETS: dict[str, V2Preset] = {
    # Pure INT8 weights + INT8 biases, 6 blocks (11 quantized layers), 2,041 bytes <= 2,048 bytes
    "v2_int8_2kb": V2Preset(name="v2_int8_2kb", c0=8, c1=12, c2=14, pw_bits=8, bias_bits=8),
    # Hybrid (DW/Stem/Head=INT8, PW=INT4) + INT8 biases, 1,991 bytes <= 2,048 bytes
    "v2_hybrid_2kb": V2Preset(name="v2_hybrid_2kb", c0=8, c1=14, c2=16, pw_bits=4, bias_bits=8),
    # Larger V2 baseline to check V2 architecture headroom
    "v2_baseline": V2Preset(name="v2_baseline", c0=16, c1=32, c2=48, pw_bits=8, bias_bits=16),
}


class QATConvV2(nn.Module):
    """Conv2d + optional BN + optional HardSwish with per-layer QAT bitwidth."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        use_bn: bool = True,
        act: bool = True,
        weight_bits: int = 8,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=not use_bn
        )
        self.bn: nn.BatchNorm2d | None = nn.BatchNorm2d(out_ch) if use_bn else None
        self.act = act
        self.weight_bits = weight_bits

    def fold_bn(self) -> None:
        if self.bn is not None:
            self.conv = _fold_conv_bn(self.conv, self.bn)
            self.bn = None

    def forward(self, x: torch.Tensor, qat: bool = False, bias_bits: int = 8) -> torch.Tensor:
        w = self.conv.weight
        b = self.conv.bias
        if qat:
            w = fake_quant_sym(w, self.weight_bits)
            if b is not None:
                b = fake_quant_fp16(b) if bias_bits == 16 else fake_quant_sym(b, bias_bits)
        out = F.conv2d(
            x,
            w,
            b,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        if self.bn is not None:
            out = self.bn(out)
        if self.act:
            out = F.hardswish(out)
        return out


class TinyKoharuV2(nn.Module):
    """Deeper 2KB-budget CNN for 64x64 YCbCr input.

    Architecture:
      0: stem   Conv3x3 (3 -> c0, s=2, p=1) + HardSwish        [32x32 x c0]
      1: dw1    DW3x3   (c0, s=2, p=1) + HardSwish             [16x16 x c0]
      2: pw1    PW1x1   (c0 -> c1) + HardSwish                 [16x16 x c1]
      3: dw2    DW5x5   (c1, s=1, p=2) + HardSwish             [16x16 x c1] (residual block)
      4: pw2    PW1x1   (c1 -> c1) + HardSwish + residual add  [16x16 x c1]
      5: dw3    DW3x3   (c1, s=2, p=1) + HardSwish             [8x8 x c1]
      6: pw3    PW1x1   (c1 -> c2) + HardSwish                 [8x8 x c2]
      7: dw4    DW5x5   (c2, s=1, p=2) + HardSwish             [8x8 x c2]   (residual block)
      8: pw4    PW1x1   (c2 -> c2) + HardSwish + residual add  [8x8 x c2]
      9: dw5    DW3x3   (c2, s=2, p=1) + HardSwish             [4x4 x c2]
     10: head   Linear(6 * c2 -> 1) over [GAP, GMP, 2x2 AvgPool]
    """

    def __init__(self, preset: V2Preset, use_bn: bool = True, in_channels: int = 3) -> None:
        super().__init__()
        self.preset = preset
        self.in_channels = int(in_channels)
        c0, c1, c2 = preset.c0, preset.c1, preset.c2
        pwb = preset.pw_bits

        self.qat_enabled = False
        self.qat_bias_bits = preset.bias_bits

        self.stem = QATConvV2(in_channels, c0, kernel_size=3, stride=2, padding=1, use_bn=use_bn, act=True, weight_bits=8)

        self.dw1 = QATConvV2(c0, c0, kernel_size=3, stride=2, padding=1, groups=c0, use_bn=use_bn, act=True, weight_bits=8)
        self.pw1 = QATConvV2(c0, c1, kernel_size=1, stride=1, padding=0, use_bn=use_bn, act=True, weight_bits=pwb)

        self.dw2 = QATConvV2(c1, c1, kernel_size=5, stride=1, padding=2, groups=c1, use_bn=use_bn, act=True, weight_bits=8)
        self.pw2 = QATConvV2(c1, c1, kernel_size=1, stride=1, padding=0, use_bn=use_bn, act=False, weight_bits=pwb)

        self.dw3 = QATConvV2(c1, c1, kernel_size=3, stride=2, padding=1, groups=c1, use_bn=use_bn, act=True, weight_bits=8)
        self.pw3 = QATConvV2(c1, c2, kernel_size=1, stride=1, padding=0, use_bn=use_bn, act=True, weight_bits=pwb)

        self.dw4 = QATConvV2(c2, c2, kernel_size=5, stride=1, padding=2, groups=c2, use_bn=use_bn, act=True, weight_bits=8)
        self.pw4 = QATConvV2(c2, c2, kernel_size=1, stride=1, padding=0, use_bn=use_bn, act=False, weight_bits=pwb)

        self.dw5 = QATConvV2(c2, c2, kernel_size=3, stride=2, padding=1, groups=c2, use_bn=use_bn, act=True, weight_bits=8)

        # Head features: GAP (c2) + GMP (c2) + 2x2 AvgPool (4*c2) = 6*c2
        self.head = nn.Linear(6 * c2, 1, bias=True)

    @property
    def conv_blocks(self) -> list[QATConvV2]:
        return [
            self.stem,
            self.dw1, self.pw1,
            self.dw2, self.pw2,
            self.dw3, self.pw3,
            self.dw4, self.pw4,
            self.dw5,
        ]

    def fold_bn_inplace(self) -> None:
        self.eval()
        for blk in self.conv_blocks:
            blk.fold_bn()

    def clone_folded(self) -> TinyKoharuV2:
        cloned = copy.deepcopy(self)
        cloned.fold_bn_inplace()
        return cloned

    def enable_qat(self) -> None:
        self.fold_bn_inplace()
        self.qat_enabled = True
        self.qat_bias_bits = self.preset.bias_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.qat_enabled
        bb = self.qat_bias_bits

        x = self.stem(x, qat=q, bias_bits=bb)
        x = self.pw1(self.dw1(x, qat=q, bias_bits=bb), qat=q, bias_bits=bb)
        x = F.hardswish(x + self.pw2(self.dw2(x, qat=q, bias_bits=bb), qat=q, bias_bits=bb))
        x = self.pw3(self.dw3(x, qat=q, bias_bits=bb), qat=q, bias_bits=bb)
        x = F.hardswish(x + self.pw4(self.dw4(x, qat=q, bias_bits=bb), qat=q, bias_bits=bb))
        x = self.dw5(x, qat=q, bias_bits=bb)

        gap = x.mean(dim=(2, 3))
        gmp = x.amax(dim=(2, 3))
        spp2 = F.adaptive_avg_pool2d(x, (2, 2)).flatten(1)
        feat = torch.cat([gap, gmp, spp2], dim=1)

        w = self.head.weight
        b = self.head.bias
        if q:
            w = fake_quant_sym(w, 8)
            b = fake_quant_fp16(b) if bb == 16 else fake_quant_sym(b, bb)
        return F.linear(feat, w, b).squeeze(-1)


def build_v2_model(preset_name: str, use_bn: bool = True) -> tuple[TinyKoharuV2, V2Preset]:
    if preset_name not in V2_PRESETS:
        raise ValueError(f"Unknown V2 preset '{preset_name}'. Available: {list(V2_PRESETS)}")
    preset = V2_PRESETS[preset_name]
    return TinyKoharuV2(preset=preset, use_bn=use_bn), preset
