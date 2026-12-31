"""High-speed Python inference engine for TinyKoharuV2 (.tkh2) models.

Supports multiple backends (all producing identical scores to the quantized .tkh2 model):
  - 'ort_cpu':   ONNX Runtime CPU (fastest single-image & small-batch CPU latency)
  - 'ort_gpu':   ONNX Runtime CUDAExecutionProvider
  - 'torch_cpu': PyTorch CPU (channels_last + inference_mode)
  - 'torch_gpu': PyTorch CUDA (channels_last + inference_mode, fastest large-batch throughput)
"""

from __future__ import annotations

import ctypes
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image

from tiny_koharu.data.teacher import _register_torch_cuda_dlls, load_rgb_white_bg
from tiny_koharu.export.quantize_v2 import load_tkh2_into_model
from tiny_koharu.utils import rgb_uint8_to_ycbcr_torch

BackendType = Literal["c_dll", "ort_cpu", "ort_gpu", "torch_cpu", "torch_gpu"]


class _EndToEndModule(nn.Module):
    """Wraps RGB uint8 (B, H, W, 3) -> exact YCbCr -> TinyKoharuV2 -> Sigmoid score."""

    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, rgb_u8: torch.Tensor) -> torch.Tensor:
        # Use float math equivalent to exact integer >> 8? Keep exact integer shift for PyTorch;
        # for ONNX export (which lacks bitwise_right_shift on older opsets), use floor(x / 256.0).
        rgb_f = rgb_u8.to(torch.float32)
        r = rgb_f[..., 0]
        g = rgb_f[..., 1]
        b = rgb_f[..., 2]
        y = torch.floor((77.0 * r + 150.0 * g + 29.0 * b) * (1.0 / 256.0)) - 128.0
        cb = torch.floor((-43.0 * r - 85.0 * g + 128.0 * b) * (1.0 / 256.0))
        cr = torch.floor((128.0 * r - 107.0 * g - 21.0 * b) * (1.0 / 256.0))
        x = torch.stack([y, cb, cr], dim=1) * (1.0 / 128.0)
        if self.core.stem.conv.in_channels == 1:
            x = x[:, :1]
        return torch.sigmoid(self.core(x))


def _decode_image_fast(path: Path, img_size: int) -> np.ndarray:
    """Fast image decode & resize to (img_size, img_size, 3) uint8 using JPEG draft() when available."""
    with Image.open(path) as img:
        if img.format == "JPEG":
            try:
                img.draft("RGB", (img_size * 2, img_size * 2))
            except Exception:
                pass
        rgb = load_rgb_white_bg(img)
        resized = rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)


class TinyKoharuEngine:
    """Fast Python inference engine for .tkh2 models."""

    def __init__(
        self,
        model_path: str | Path,
        img_size: int = 128,
        backend: BackendType = "ort_cpu",
        num_threads: int | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.img_size = int(img_size)
        self.backend = backend

        core = load_tkh2_into_model(self.model_path)
        core.eval()
        self._core = core
        self._e2e = _EndToEndModule(core).eval()

        self._session: ort.InferenceSession | None = None
        self._device: torch.device | None = None
        self._dll = None
        self._model_buf = None
        self._model_len = 0
        self._workspaces: list[int] = []
        self._c_pool: ThreadPoolExecutor | None = None

        if backend == "c_dll":
            self._init_c_dll(num_threads=num_threads)
        elif backend in ("ort_cpu", "ort_gpu"):
            self._init_ort(use_gpu=(backend == "ort_gpu"), num_threads=num_threads)
        elif backend in ("torch_cpu", "torch_gpu"):
            self._init_torch(use_gpu=(backend == "torch_gpu"), num_threads=num_threads)
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def _export_onnx_bytes(self) -> bytes:
        buf = io.BytesIO()
        dummy = torch.zeros((1, self.img_size, self.img_size, 3), dtype=torch.uint8)
        torch.onnx.export(
            self._e2e,
            (dummy,),
            buf,
            input_names=["rgb_u8"],
            output_names=["score"],
            dynamic_axes={"rgb_u8": {0: "batch"}, "score": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
        return buf.getvalue()

    def _init_ort(self, use_gpu: bool, num_threads: int | None) -> None:
        onnx_bytes = self._export_onnx_bytes()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads is not None:
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1

        providers: list[str] = []
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            _register_torch_cuda_dlls()
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self._session = ort.InferenceSession(onnx_bytes, sess_options=opts, providers=providers)
        self.active_providers = self._session.get_providers()

    def _init_c_dll(self, num_threads: int | None) -> None:
        dll_path = Path(__file__).resolve().parents[2] / "engine" / "tiny_koharu.dll"
        if not dll_path.exists():
            raise FileNotFoundError(f"Native C DLL not found at {dll_path}. Run engine/build.ps1 first.")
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
        self._dll = dll
        raw = self.model_path.read_bytes()
        self._model_len = len(raw)
        self._model_buf = (ctypes.c_uint8 * self._model_len).from_buffer_copy(raw)
        n_workers = num_threads if num_threads is not None else max(1, min(os.cpu_count() or 8, 16))
        self._workspaces = [dll.tkh_ws_create() for _ in range(n_workers)]
        self._c_pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None

    def _init_torch(self, use_gpu: bool, num_threads: int | None) -> None:
        if num_threads is not None and not use_gpu:
            torch.set_num_threads(num_threads)
        self._device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self._core = self._core.to(self._device, memory_format=torch.channels_last)
        self._core.eval()

    def predict_uint8(self, rgb_u8: np.ndarray) -> np.ndarray:
        """Score a batch of RGB uint8 images shaped (B, H, W, 3) or single (H, W, 3).

        Returns float32 array of shape (B,) in [0, 1].
        """
        single = rgb_u8.ndim == 3
        if single:
            rgb_u8 = rgb_u8[None, ...]
        if rgb_u8.dtype != np.uint8:
            raise ValueError(f"Expected uint8 array, got {rgb_u8.dtype}")
        if not rgb_u8.flags["C_CONTIGUOUS"]:
            rgb_u8 = np.ascontiguousarray(rgb_u8)

        if self._dll is not None:
            n = rgb_u8.shape[0]
            scores = np.empty((n,), dtype=np.float32)
            n_w = len(self._workspaces)
            if self._c_pool is None or n < 4 or n_w == 1:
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
                stride_bytes = self.img_size * self.img_size * 3
                chunk = (n + n_w - 1) // n_w
                futs = []
                for wi in range(n_w):
                    s = wi * chunk
                    if s >= n:
                        break
                    cnt = min(chunk, n - s)
                    futs.append(
                        self._c_pool.submit(
                            self._dll.tkh_score_batch_ws,
                            self._workspaces[wi],
                            rgb_u8.ctypes.data + s * stride_bytes,
                            cnt,
                            self.img_size,
                            self._model_buf,
                            self._model_len,
                            scores.ctypes.data + s * 4,
                        )
                    )
                for f in futs:
                    f.result()
        elif self._session is not None:
            scores = self._session.run(["score"], {"rgb_u8": rgb_u8})[0]
            scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        else:
            assert self._device is not None
            with torch.inference_mode():
                t = torch.from_numpy(rgb_u8).to(self._device, non_blocking=True)
                x = rgb_uint8_to_ycbcr_torch(t)
                if self._core.stem.conv.in_channels == 1:
                    x = x[:, :1]
                x = x.to(memory_format=torch.channels_last)
                scores = torch.sigmoid(self._core(x)).cpu().numpy().astype(np.float32)

        return scores[0:1] if single else scores

    def predict_pil(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Score a list of PIL Images."""
        if not images:
            return np.empty((0,), dtype=np.float32)
        arr = np.empty((len(images), self.img_size, self.img_size, 3), dtype=np.uint8)
        for i, img in enumerate(images):
            rgb = load_rgb_white_bg(img)
            arr[i] = np.asarray(rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR), dtype=np.uint8)
        return self.predict_uint8(arr)

    def predict_paths(
        self,
        paths: Sequence[str | Path],
        batch_size: int = 64,
        decode_workers: int = 8,
    ) -> np.ndarray:
        """Decode and score image files in parallel."""
        path_objs = [Path(p) for p in paths]
        n = len(path_objs)
        if n == 0:
            return np.empty((0,), dtype=np.float32)

        out = np.empty((n,), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as pool:
            for start in range(0, n, batch_size):
                chunk = path_objs[start : start + batch_size]
                imgs = list(pool.map(lambda p: _decode_image_fast(p, self.img_size), chunk))
                batch = np.stack(imgs, axis=0)
                out[start : start + len(chunk)] = self.predict_uint8(batch)
        return out
