"""Ultra-tiny Depthwise Separable CNN with BatchNorm folding and QAT (INT8/INT4)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelPreset:
    name: str
    channels: tuple[int, int, int, int]
    weight_bits: Literal[4, 8]
    bias_bits: Literal[8, 16]


MODEL_PRESETS: dict[str, ModelPreset] = {
    # Strict <= 2,048 bytes (1,947 bytes serialized with INT8 weights + INT8 biases)
    "int8_2kb": ModelPreset(name="int8_2kb", channels=(8, 16, 24, 24), weight_bits=8, bias_bits=8),
    # Strict <= 2,048 bytes (1,980 bytes serialized with INT4 packed weights + FP16 biases, 3,216 params)
    "int4_2kb": ModelPreset(name="int4_2kb", channels=(12, 24, 32, 36), weight_bits=4, bias_bits=16),
    # Medium ~15k param baseline to measure 64x64 upper-bound accuracy (~60KB in FP32)
    "baseline_64kb": ModelPreset(name="baseline_64kb", channels=(16, 32, 64, 96), weight_bits=8, bias_bits=16),
}


def fake_quant_sym(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-tensor fake quantization with Straight-Through Estimator (STE)."""
    qmax = (1 << (bits - 1)) - 1  # 127 for INT8, 7 for INT4
    max_val = x.detach().abs().max().clamp(min=1e-6)
    # Match FP16 scale precision used in .tkh binary format
    scale = (max_val / qmax).to(torch.float16).to(x.dtype).clamp(min=1e-6)
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    x_q = q * scale
    return x + (x_q - x).detach()


def fake_quant_fp16(x: torch.Tensor) -> torch.Tensor:
    """FP16 rounding STE for bias values stored as FP16."""
    x_q = x.to(torch.float16).to(x.dtype)
    return x + (x_q - x).detach()


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold Conv2d + BatchNorm2d into a single Conv2d with bias."""
    folded = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(conv.weight.device)

    w = conv.weight.detach()
    b = conv.bias.detach() if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)

    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    inv_std = torch.rsqrt(var + bn.eps)

    scale = gamma * inv_std
    folded.weight.data.copy_(w * scale.reshape(-1, 1, 1, 1))
    folded.bias.data.copy_((b - mean) * scale + beta)
    return folded


class QATConv2d(nn.Module):
    """Conv2d wrapper supporting optional BN (pre-fold) and QAT fake quantization (post-fold)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=not use_bn
        )
        self.bn: nn.BatchNorm2d | None = nn.BatchNorm2d(out_ch) if use_bn else None

    def fold_bn(self) -> None:
        if self.bn is not None:
            self.conv = _fold_conv_bn(self.conv, self.bn)
            self.bn = None

    def forward(self, x: torch.Tensor, qat_w_bits: int | None = None, qat_b_bits: int | None = None) -> torch.Tensor:
        w = self.conv.weight
        b = self.conv.bias
        if qat_w_bits is not None:
            w = fake_quant_sym(w, qat_w_bits)
        if b is not None and qat_b_bits is not None:
            b = fake_quant_fp16(b) if qat_b_bits == 16 else fake_quant_sym(b, qat_b_bits)
        out = F.conv2d(
            x, w, b,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        if self.bn is not None:
            out = self.bn(out)
        return F.relu(out, inplace=True)


class TinyKoharuNet(nn.Module):
    """4-stage Depthwise Separable CNN with GAP+GMP head for 64x64 YCbCr input.

    Layer order (8 quantized layers total):
      0: stem Conv3x3 (3 -> c0, s=2)
      1: dw1  DW3x3   (c0, s=2)
      2: pw1  PW1x1   (c0 -> c1)
      3: dw2  DW3x3   (c1, s=2)
      4: pw2  PW1x1   (c1 -> c2)
      5: dw3  DW3x3   (c2, s=2)
      6: pw3  PW1x1   (c2 -> c3)
      7: head Linear  (2*c3 -> 1)
    """

    def __init__(self, channels: tuple[int, int, int, int] = (8, 16, 24, 24), use_bn: bool = True) -> None:
        super().__init__()
        c0, c1, c2, c3 = channels
        self.channels = (int(c0), int(c1), int(c2), int(c3))
        self.qat_weight_bits: int | None = None
        self.qat_bias_bits: int | None = None

        self.stem = QATConv2d(3, c0, kernel_size=3, stride=2, padding=1, use_bn=use_bn)
        self.dw1 = QATConv2d(c0, c0, kernel_size=3, stride=2, padding=1, groups=c0, use_bn=use_bn)
        self.pw1 = QATConv2d(c0, c1, kernel_size=1, stride=1, padding=0, use_bn=use_bn)
        self.dw2 = QATConv2d(c1, c1, kernel_size=3, stride=2, padding=1, groups=c1, use_bn=use_bn)
        self.pw2 = QATConv2d(c1, c2, kernel_size=1, stride=1, padding=0, use_bn=use_bn)
        self.dw3 = QATConv2d(c2, c2, kernel_size=3, stride=2, padding=1, groups=c2, use_bn=use_bn)
        self.pw3 = QATConv2d(c2, c3, kernel_size=1, stride=1, padding=0, use_bn=use_bn)
        self.head = nn.Linear(2 * c3, 1, bias=True)

    @property
    def conv_blocks(self) -> list[QATConv2d]:
        return [self.stem, self.dw1, self.pw1, self.dw2, self.pw2, self.dw3, self.pw3]

    def fold_bn_inplace(self) -> None:
        """Fold all BatchNorm layers into their preceding Conv2d layers."""
        self.eval()
        for blk in self.conv_blocks:
            blk.fold_bn()

    def clone_folded(self) -> TinyKoharuNet:
        cloned = copy.deepcopy(self)
        cloned.fold_bn_inplace()
        return cloned

    def enable_qat(self, weight_bits: int = 8, bias_bits: int = 8) -> None:
        """Fold BN if needed and enable fake-quantization STE for QAT fine-tuning."""
        self.fold_bn_inplace()
        self.qat_weight_bits = weight_bits
        self.qat_bias_bits = bias_bits

    def disable_qat(self) -> None:
        self.qat_weight_bits = None
        self.qat_bias_bits = None

    def count_folded_params(self) -> tuple[int, int]:
        """Return (num_weights, num_biases) after BN folding."""
        c0, c1, c2, c3 = self.channels
        w = (
            3 * c0 * 9
            + c0 * 9 + c0 * c1
            + c1 * 9 + c1 * c2
            + c2 * 9 + c2 * c3
            + (2 * c3) * 1
        )
        b = c0 + c0 + c1 + c1 + c2 + c2 + c3 + 1
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits of shape (B,)."""
        wb = self.qat_weight_bits
        bb = self.qat_bias_bits
        for blk in self.conv_blocks:
            x = blk(x, qat_w_bits=wb, qat_b_bits=bb)

        # GAP + GMP over spatial dimensions (4x4)
        gap = x.mean(dim=(2, 3))
        gmp = x.amax(dim=(2, 3))
        feat = torch.cat([gap, gmp], dim=1)

        w = self.head.weight
        b = self.head.bias
        if wb is not None:
            w = fake_quant_sym(w, wb)
        if bb is not None:
            b = fake_quant_fp16(b) if bb == 16 else fake_quant_sym(b, bb)
        logits = F.linear(feat, w, b).squeeze(-1)
        return logits


def build_model(preset_name: str, use_bn: bool = True) -> tuple[TinyKoharuNet, ModelPreset]:
    if preset_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Available: {list(MODEL_PRESETS)}")
    preset = MODEL_PRESETS[preset_name]
    return TinyKoharuNet(channels=preset.channels, use_bn=use_bn), preset
