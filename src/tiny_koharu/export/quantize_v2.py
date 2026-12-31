"""Export and decode TinyKoharuV2 weights in compact .tkh2 binary format (<= 2,048 bytes).

Binary layout (little-endian):
  Header (12 bytes):
    [0..3]  Magic: b"TKH2"
    [4]     Flags: bits 0..3 = pw_bits (4 or 8), bit 4 = bias_is_int8 (0=fp16, 1=int8)
    [5..7]  Channels: c0, c1, c2 (3 x uint8)
    [8..11] Reserved (0)

  11 layers in order (stem, dw1, pw1, dw2, pw2, dw3, pw3, dw4, pw4, dw5, head):
    - weight_scale: float16 (2 bytes)
    - bias (same as TKH1: either bias_scale fp16 + int8[out_ch], or fp16[out_ch])
    - weights (INT8 for stem/dw/head, pw_bits for pw1..pw4)
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

from tiny_koharu.export.quantize import _pack_int4, _quantize_sym, _unpack_int4
from tiny_koharu.models.tiny_cnn_v2 import TinyKoharuV2, V2Preset

MAGIC_V2 = b"TKH2"


def _iter_v2_layers(model: TinyKoharuV2):
    for blk in model.conv_blocks:
        if blk.bn is not None:
            raise RuntimeError("BatchNorm must be folded before exporting TKH2")
        assert blk.conv.bias is not None
        yield blk.conv.weight, blk.conv.bias, blk.weight_bits
    yield model.head.weight, model.head.bias, 8


def export_tkh2(model: TinyKoharuV2, out_path: Path, max_bytes: int | None = 2048) -> int:
    folded = model.clone_folded().cpu()
    preset = folded.preset
    bias_is_int8 = 1 if preset.bias_bits == 8 else 0
    flags = (preset.pw_bits & 0x0F) | (bias_is_int8 << 4)

    buf = bytearray()
    buf.extend(MAGIC_V2)
    # Header byte [8] stores in_channels (1 or 3; 0 is treated as 3 for backward compatibility)
    buf.extend(struct.pack("<8B", flags, preset.c0, preset.c1, preset.c2, folded.in_channels, 0, 0, 0))

    for w_t, b_t, w_bits in _iter_v2_layers(folded):
        w = w_t.detach().numpy().astype(np.float32)
        b = b_t.detach().numpy().astype(np.float32)

        w_scale, w_q = _quantize_sym(w, w_bits)
        buf.extend(np.array([w_scale], dtype="<f2").tobytes())

        if bias_is_int8:
            b_scale, b_q = _quantize_sym(b, 8)
            buf.extend(np.array([b_scale], dtype="<f2").tobytes())
            buf.extend(b_q.tobytes())
        else:
            buf.extend(b.astype("<f2").tobytes())

        if w_bits == 8:
            buf.extend(w_q.tobytes())
        else:
            buf.extend(_pack_int4(w_q))

    size = len(buf)
    if max_bytes is not None and size > max_bytes:
        raise ValueError(f"Serialized TKH2 size {size} bytes exceeds limit {max_bytes} bytes")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    return size


def load_tkh2_into_model(path: Path) -> TinyKoharuV2:
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != MAGIC_V2:
        raise ValueError(f"Invalid .tkh2 file: {path}")

    flags, c0, c1, c2, in_ch, _, _, _ = struct.unpack("<8B", data[4:12])
    if in_ch == 0:
        in_ch = 3
    pw_bits = flags & 0x0F
    bias_is_int8 = bool((flags >> 4) & 1)
    preset = V2Preset(
        name=f"v2_c{c0}_{c1}_{c2}_pw{pw_bits}",
        c0=c0,
        c1=c1,
        c2=c2,
        pw_bits=pw_bits,
        bias_bits=8 if bias_is_int8 else 16,
    )
    model = TinyKoharuV2(preset=preset, use_bn=False, in_channels=in_ch)
    offset = 12

    for w_t, b_t, w_bits in _iter_v2_layers(model):
        w_scale = float(np.frombuffer(data, dtype="<f2", count=1, offset=offset)[0])
        offset += 2

        out_ch = b_t.numel()
        if bias_is_int8:
            b_scale = float(np.frombuffer(data, dtype="<f2", count=1, offset=offset)[0])
            offset += 2
            b_q = np.frombuffer(data, dtype=np.int8, count=out_ch, offset=offset)
            offset += out_ch
            b_deq = b_q.astype(np.float32) * b_scale
        else:
            b_deq = np.frombuffer(data, dtype="<f2", count=out_ch, offset=offset).astype(np.float32)
            offset += out_ch * 2

        num_w = w_t.numel()
        if w_bits == 8:
            w_q = np.frombuffer(data, dtype=np.int8, count=num_w, offset=offset)
            offset += num_w
        else:
            n_bytes = (num_w + 1) // 2
            w_q = _unpack_int4(data[offset : offset + n_bytes], num_w)
            offset += n_bytes

        w_deq = (w_q.astype(np.float32) * w_scale).reshape(tuple(w_t.shape))
        with torch.no_grad():
            w_t.copy_(torch.from_numpy(w_deq))
            b_t.copy_(torch.from_numpy(b_deq.copy()))

    if offset != len(data):
        raise ValueError(f"Trailing bytes in TKH2: parsed {offset} != total {len(data)}")

    model.eval()
    return model
