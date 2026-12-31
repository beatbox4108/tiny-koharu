"""tiny_koharu_lite.py - Zero-PyTorch / Zero-ONNXRuntime Python loader for tiny-koharu.

Dependencies:
  - numpy (required)
  - Pillow (optional, only needed for score_path / score_pil)

Uses the zero-dependency native C library (tiny_koharu.dll / libtiny_koharu.so)
directly via ctypes with thread-safe per-worker workspaces.

Example:
    from tiny_koharu_lite import TinyKoharuLite

    scorer = TinyKoharuLite("release/models/tiny-koharu-30k.tkh2", img_size=256)
    print(scorer.score_path("sample.png"))
"""

from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np


class TinyKoharuLite:
    def __init__(
        self,
        model_path: str | Path,
        img_size: int = 128,
        dll_path: str | Path | None = None,
        num_threads: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.img_size = int(img_size)

        if dll_path is None:
            default_name = "tiny_koharu.dll" if os.name == "nt" else "libtiny_koharu.so"
            candidates = [
                Path(__file__).resolve().parent.parent / "native" / default_name,
                Path(__file__).resolve().parent / default_name,
                Path(default_name),
            ]
            for c in candidates:
                if c.exists():
                    dll_path = c
                    break
        if dll_path is None or not Path(dll_path).exists():
            raise FileNotFoundError(
                f"Native library not found. Pass dll_path=... or build release/native/tiny_koharu.dll."
            )

        dll = ctypes.CDLL(str(dll_path))
        dll.tkh_ws_create.restype = ctypes.c_void_p
        dll.tkh_ws_free.argtypes = [ctypes.c_void_p]
        dll.tkh_score_batch_ws.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        dll.tkh_score_batch_ws.restype = None

        raw = self.model_path.read_bytes()
        self._dll = dll
        self._model_buf = ctypes.create_string_buffer(raw, len(raw))
        self._model_len = len(raw)

        n_workers = max(1, int(num_threads)) if num_threads is not None else min(16, os.cpu_count() or 1)
        self._workspaces = [dll.tkh_ws_create() for _ in range(n_workers)]
        self._pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for ws in self._workspaces:
            self._dll.tkh_ws_free(ws)
        self._workspaces.clear()

    def __enter__(self) -> "TinyKoharuLite":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def score_rgb(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Score a single (H, W, 3) or batch (B, H, W, 3) uint8 RGB array. Returns float32 scores."""
        single = rgb_u8.ndim == 3
        if single:
            rgb_u8 = rgb_u8[None, ...]
        if rgb_u8.dtype != np.uint8:
            raise ValueError(f"Expected uint8 array, got {rgb_u8.dtype}")
        if rgb_u8.shape[1:] != (self.img_size, self.img_size, 3):
            raise ValueError(f"Expected (*, {self.img_size}, {self.img_size}, 3), got {rgb_u8.shape}")
        if not rgb_u8.flags["C_CONTIGUOUS"]:
            rgb_u8 = np.ascontiguousarray(rgb_u8)

        n = rgb_u8.shape[0]
        scores = np.empty((n,), dtype=np.float32)
        n_w = len(self._workspaces)

        if self._pool is None or n < 4 or n_w == 1:
            self._dll.tkh_score_batch_ws(
                self._workspaces[0],
                rgb_u8.ctypes.data,
                n,
                self.img_size,
                self._model_buf,
                self._model_len,
                scores.ctypes.data,
            )
        else:
            stride = self.img_size * self.img_size * 3
            chunk = (n + n_w - 1) // n_w
            futs = []
            for wi in range(n_w):
                s = wi * chunk
                if s >= n:
                    break
                cnt = min(chunk, n - s)
                futs.append(
                    self._pool.submit(
                        self._dll.tkh_score_batch_ws,
                        self._workspaces[wi],
                        rgb_u8.ctypes.data + s * stride,
                        cnt,
                        self.img_size,
                        self._model_buf,
                        self._model_len,
                        scores.ctypes.data + s * 4,
                    )
                )
            for f in futs:
                f.result()

        return scores[0:1] if single else scores

    def score_pil(self, images: Sequence[object]) -> np.ndarray:
        """Score a sequence of PIL.Image.Image objects (composited onto white background)."""
        from PIL import Image

        arr = np.empty((len(images), self.img_size, self.img_size, 3), dtype=np.uint8)
        for i, im in enumerate(images):
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            else:
                rgb = im.convert("RGB")
            arr[i] = np.asarray(rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR), dtype=np.uint8)
        return self.score_rgb(arr)

    def score_path(self, path: str | Path) -> float:
        """Score a single image file path and return a float in [0.0, 1.0]."""
        from PIL import Image

        with Image.open(path) as im:
            return float(self.score_pil([im])[0])
