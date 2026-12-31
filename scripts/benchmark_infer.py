"""Benchmark TinyKoharuEngine across backends (ort_cpu, ort_gpu, torch_cpu, torch_gpu) and verify parity."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from tiny_koharu.infer import BackendType, TinyKoharuEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TinyKoharuEngine inference speed & parity.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(r"f:\Programs\tiny-koharu\runs\128_v2_int8_2kb\v2_int8_2kb.tkh2"),
    )
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    ref_batch = rng.integers(0, 256, size=(32, args.img_size, args.img_size, 3), dtype=np.uint8)
    ref_scores = None

    backends: list[BackendType] = ["ort_cpu", "torch_cpu", "ort_gpu", "torch_gpu"]
    print(f"Model: {args.model} ({args.model.stat().st_size:,} bytes), img_size={args.img_size}\n")

    for be in backends:
        try:
            eng = TinyKoharuEngine(args.model, img_size=args.img_size, backend=be)
        except Exception as e:
            print(f"[{be}] unavailable: {e}")
            continue

        scores = eng.predict_uint8(ref_batch)
        if ref_scores is None:
            ref_scores = scores
            max_diff = 0.0
        else:
            max_diff = float(np.max(np.abs(scores - ref_scores)))

        print(f"=== {be} (max_diff vs ref = {max_diff:.2e}) ===")
        for bs in args.batch_sizes:
            x = rng.integers(0, 256, size=(bs, args.img_size, args.img_size, 3), dtype=np.uint8)
            # Warmup
            for _ in range(5):
                _ = eng.predict_uint8(x)

            iters = max(5, args.iters if bs <= 32 else args.iters // 3)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = eng.predict_uint8(x)
            dt = (time.perf_counter() - t0) / iters
            ms_batch = dt * 1000.0
            ms_img = ms_batch / bs
            ips = bs / dt
            print(f"  bs={bs:3d}: {ms_batch:7.2f} ms/batch | {ms_img:6.3f} ms/img | {ips:9.1f} img/s")
        print()


if __name__ == "__main__":
    main()
