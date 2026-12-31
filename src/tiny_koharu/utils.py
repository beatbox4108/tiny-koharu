"""Shared constants, rating conversions, and C/Wasm-exact RGB -> YCbCr conversion."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

DEFAULT_HDD_LOCK_PATH = Path(r"W:\Danbooru2024\.hdd_read.lock")


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def is_hdd_read_locked(lock_path: Path = DEFAULT_HDD_LOCK_PATH) -> bool:
    """Return True if another live process currently holds the cooperative HDD read lock."""
    if not lock_path.exists():
        return False
    try:
        text = lock_path.read_text(encoding="utf-8").strip()
        if text.isdigit():
            if not _pid_is_alive(int(text)):
                # Clean up stale lock left by a crashed process
                lock_path.unlink(missing_ok=True)
                return False
        return True
    except OSError:
        return False


def wait_while_hdd_read_locked(lock_path: Path = DEFAULT_HDD_LOCK_PATH, poll_sec: float = 1.0) -> None:
    """Pause disk writes while a reader (training/preprocessing) holds the HDD read lock."""
    warned = False
    while is_hdd_read_locked(lock_path):
        if not warned:
            print(f"[io-yield] Pausing write while {lock_path.name} is active...", flush=True)
            warned = True
        time.sleep(poll_sec)


@contextmanager
def hdd_read_priority(lock_path: Path = DEFAULT_HDD_LOCK_PATH) -> Iterator[None]:
    """Signal downloaders to pause HDD writes during sequential reads."""
    created = False
    try:
        if lock_path.parent.exists():
            lock_path.write_text(str(os.getpid()), encoding="utf-8")
            created = True
        yield
    finally:
        if created:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass

# Danbooru rating mapping
RATING_TO_IDX: dict[str, int] = {"g": 0, "s": 1, "q": 2, "e": 3}
IDX_TO_RATING: tuple[str, ...] = ("g", "s", "q", "e")
RATING_NAMES: tuple[str, ...] = ("general", "sensitive", "questionable", "explicit")

# Continuous target score weights per class [g, s, q, e]
RATING_WEIGHTS: tuple[float, float, float, float] = (0.0, 0.3, 0.7, 1.0)
RATING_WEIGHTS_NP = np.array(RATING_WEIGHTS, dtype=np.float32)

# Tags to exclude during dataset filtering
EXCLUDED_TAGS: frozenset[str] = frozenset({"monochrome", "greyscale", "grayscale"})


def probs_to_score_np(probs: np.ndarray) -> np.ndarray:
    """Convert (..., 4) class probabilities [g, s, q, e] to continuous score in [0, 1]."""
    return np.asarray(probs, dtype=np.float32) @ RATING_WEIGHTS_NP


def probs_to_score_torch(probs: torch.Tensor) -> torch.Tensor:
    """Convert (..., 4) class probabilities [g, s, q, e] to continuous score in [0, 1]."""
    w = torch.tensor(RATING_WEIGHTS, dtype=probs.dtype, device=probs.device)
    return torch.matmul(probs, w)


def rgb_uint8_to_ycbcr_np(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 (..., H, W, 3) to normalized YCbCr float32 (..., 3, H, W) in [-1, 1].

    Uses exact integer BT.601 approximation (div by 256 via >> 8) so the C/Wasm
    inference engine reproduces bit-identical input tensors with zero division.
    """
    if rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB input, got {rgb.dtype}")
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)

    y = ((77 * r + 150 * g + 29 * b) >> 8) - 128
    cb = (-43 * r - 85 * g + 128 * b) >> 8
    cr = (128 * r - 107 * g - 21 * b) >> 8

    # Stack as (..., 3, H, W) and scale by 1/128
    ycbcr = np.stack([y, cb, cr], axis=-3).astype(np.float32) * (1.0 / 128.0)
    return ycbcr


def rgb_uint8_to_ycbcr_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB uint8 tensor (B, H, W, 3) to normalized YCbCr float32 (B, 3, H, W) in [-1, 1].

    Matches rgb_uint8_to_ycbcr_np and the C/Wasm fixed-point formula exactly.
    """
    if rgb.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 RGB tensor, got {rgb.dtype}")
    rgb_i32 = rgb.to(torch.int32)
    r = rgb_i32[..., 0]
    g = rgb_i32[..., 1]
    b = rgb_i32[..., 2]

    # Arithmetic right shift by 8 (floor division by 256)
    y = torch.bitwise_right_shift(77 * r + 150 * g + 29 * b, 8) - 128
    cb = torch.bitwise_right_shift(-43 * r - 85 * g + 128 * b, 8)
    cr = torch.bitwise_right_shift(128 * r - 107 * g - 21 * b, 8)

    ycbcr = torch.stack([y, cb, cr], dim=1).to(torch.float32) * (1.0 / 128.0)
    return ycbcr
