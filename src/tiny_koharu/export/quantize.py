"""Export and decode TinyKoharuNet weights in compact .tkh binary format (<= 2,048 bytes).

Binary layout (little-endian):
  Header (10 bytes):
    [0..3]  Magic: b"TKH1"
    [4]     Flags: bits 0..3 = weight_bits (4 or 8), bit 4 = bias_is_int8 (0=fp16, 1=int8)
    [5..8]  Channels: c0, c1, c2, c3 (4 x uint8)
    [9]     Reserved (0)

  For each of the 8 layers (stem, dw1, pw1, dw2, pw2, dw3, pw3, head):
    - weight_scale: float16 (2 bytes)
    - if bias_is_int8:
        bias_scale: float16 (2 bytes)
        bias_q:     int8[out_ch] (out_ch bytes)
      else:
        bias_fp16:  float16[out_ch] (2 * out_ch bytes)
    - if weight_bits == 8:
        weight_q:   int8[num_w] (num_w bytes)
      elif weight_bits == 4:
        weight_q:   uint8[ceil(num_w / 2)]
                    Low nibble = (w[2i] + 8) & 0xF, High nibble = (w[2i+1] + 8) & 0xF
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

from tiny_koharu.models.tiny_cnn import TinyKoharuNet

MAGIC = b"TKH1"


def _quantize_sym(arr: np.ndarray, bits: int) -> tuple[np.float16, np.ndarray]:
    qmax = (1 << (bits - 1)) - 1
    max_val = float(np.max(np.abs(arr)))
    scale = np.float16(max(max_val / qmax, 1e-6))
    scale_f32 = float(scale)
    if scale_f32 == 0.0:
        scale = np.float16(1e-6)
        scale_f32 = float(scale)
    q = np.clip(np.round(arr / scale_f32), -qmax, qmax).astype(np.int8)
    return scale, q


def _pack_int4(q: np.ndarray) -> bytes:
    """Pack signed int8 array with values in [-7, 7] into nibbles (offset +8 -> [1, 15])."""
    flat = q.reshape(-1)
    if flat.size % 2 != 0:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
    u = (flat.astype(np.int16) + 8).astype(np.uint8)
    packed = (u[0::2] & 0x0F) | ((u[1::2] & 0x0F) << 4)
    return packed.tobytes()


def _unpack_int4(data: bytes, count: int) -> np.ndarray:
    u = np.frombuffer(data, dtype=np.uint8)
    lo = (u & 0x0F).astype(np.int16) - 8
    hi = ((u >> 4) & 0x0F).astype(np.int16) - 8
    out = np.empty(u.size * 2, dtype=np.int8)
    out[0::2] = lo
    out[1::2] = hi
    return out[:count]


def _iter_folded_layers(model: TinyKoharuNet):
    for blk in model.conv_blocks:
        if blk.bn is not None:
            raise RuntimeError("BatchNorm must be folded before exporting .tkh")
        assert blk.conv.bias is not None
        yield blk.conv.weight, blk.conv.bias
    yield model.head.weight, model.head.bias


def export_tkh(
    model: TinyKoharuNet,
    out_path: Path,
    weight_bits: int = 8,
    bias_bits: int = 8,
    max_bytes: int | None = 2048,
) -> int:
    """Fold BN (on a clone), quantize, and serialize model to .tkh binary format.

    Returns serialized byte size. Raises ValueError if max_bytes is exceeded.
    """
    if weight_bits not in (4, 8):
        raise ValueError(f"weight_bits must be 4 or 8, got {weight_bits}")
    if bias_bits not in (8, 16):
        raise ValueError(f"bias_bits must be 8 or 16, got {bias_bits}")

    folded = model.clone_folded().cpu()
    bias_is_int8 = 1 if bias_bits == 8 else 0
    flags = (weight_bits & 0x0F) | (bias_is_int8 << 4)
    c0, c1, c2, c3 = folded.channels

    buf = bytearray()
    buf.extend(MAGIC)
    buf.extend(struct.pack("<6B", flags, c0, c1, c2, c3, 0))

    for w_t, b_t in _iter_folded_layers(folded):
        w = w_t.detach().numpy().astype(np.float32)
        b = b_t.detach().numpy().astype(np.float32)

        w_scale, w_q = _quantize_sym(w, weight_bits)
        buf.extend(np.array([w_scale], dtype="<f2").tobytes())

        if bias_is_int8:
            b_scale, b_q = _quantize_sym(b, 8)
            buf.extend(np.array([b_scale], dtype="<f2").tobytes())
            buf.extend(b_q.tobytes())
        else:
            buf.extend(b.astype("<f2").tobytes())

        if weight_bits == 8:
            buf.extend(w_q.tobytes())
        else:
            buf.extend(_pack_int4(w_q))

    size = len(buf)
    if max_bytes is not None and size > max_bytes:
        raise ValueError(f"Serialized model size {size} bytes exceeds limit {max_bytes} bytes")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    return size


def load_tkh_into_model(path: Path) -> TinyKoharuNet:
    """Reference decoder: reconstruct a folded FP32 TinyKoharuNet with exact dequantized weights."""
    data = path.read_bytes()
    if len(data) < 10 or data[:4] != MAGIC:
        raise ValueError(f"Invalid .tkh file: {path}")

    flags, c0, c1, c2, c3, _ = struct.unpack("<6B", data[4:10])
    weight_bits = flags & 0x0F
    bias_is_int8 = bool((flags >> 4) & 1)

    model = TinyKoharuNet(channels=(c0, c1, c2, c3), use_bn=False)
    offset = 10

    for w_t, b_t in _iter_folded_layers(model):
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
        if weight_bits == 8:
            w_q = np.frombuffer(data, dtype=np.int8, count=num_w, offset=offset)
            offset += num_w
        elif weight_bits == 4:
            n_bytes = (num_w + 1) // 2
            w_q = _unpack_int4(data[offset : offset + n_bytes], num_w)
            offset += n_bytes
        else:
            raise ValueError(f"Unsupported weight_bits={weight_bits}")

        w_deq = (w_q.astype(np.float32) * w_scale).reshape(tuple(w_t.shape))
        with torch.no_grad():
            w_t.copy_(torch.from_numpy(w_deq))
            b_t.copy_(torch.from_numpy(b_deq.copy()))

    if offset != len(data):
        raise ValueError(f"Trailing bytes in .tkh: parsed {offset} != total {len(data)}")

    model.eval()
    return model
