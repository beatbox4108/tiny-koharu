"""Benchmark CPU video scanning speed on a folder of MP4 files using ffmpeg + TinyKoharuEngine.

Usage:
    python scripts/scan_videos.py "X:\\Animes\\魔女の旅々" --backend torch_cpu --batch-size 32
    python scripts/scan_videos.py "X:\\Animes\\魔女の旅々" --fps 1
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from tiny_koharu.infer import TinyKoharuEngine


def _natural_sort_key(p: Path) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def _fmt_ts(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def scan_video(
    mp4_path: Path,
    engine: TinyKoharuEngine,
    img_size: int = 128,
    batch_size: int = 32,
    fps: float | None = None,
    source_fps: float = 23.976,
    hwaccel: str | None = None,
) -> dict:
    vf = f"scale={img_size}:{img_size}:flags=fast_bilinear"
    if fps is not None and fps > 0:
        vf = f"fps={fps}," + vf

    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel:
        cmd.extend(["-hwaccel", hwaccel])
    cmd.extend([
        "-i", str(mp4_path),
        "-an", "-sn", "-dn",
        "-vf", vf,
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1",
    ])

    frame_bytes = img_size * img_size * 3
    chunk_bytes = frame_bytes * batch_size

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=chunk_bytes * 2)
    assert proc.stdout is not None

    t_wall0 = time.perf_counter()
    t_infer = 0.0
    all_scores: list[np.ndarray] = []

    buf = bytearray(chunk_bytes)
    mv = memoryview(buf)

    while True:
        # Read up to chunk_bytes from pipe
        filled = 0
        while filled < chunk_bytes:
            n = proc.stdout.readinto(mv[filled:])
            if not n:
                break
            filled += n
        if filled < frame_bytes:
            break

        n_frames = filled // frame_bytes
        arr = np.frombuffer(mv[: n_frames * frame_bytes], dtype=np.uint8).reshape(
            n_frames, img_size, img_size, 3
        )
        t0 = time.perf_counter()
        scores = engine.predict_uint8(arr)
        t_infer += time.perf_counter() - t0
        all_scores.append(scores)

    proc.stdout.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    proc.wait()
    if proc.returncode != 0 and not all_scores:
        raise RuntimeError(f"ffmpeg failed on {mp4_path}: {err}")

    t_wall = time.perf_counter() - t_wall0
    scores_all = np.concatenate(all_scores, axis=0) if all_scores else np.empty(0, dtype=np.float32)
    n_total = len(scores_all)
    eff_fps = fps if (fps is not None and fps > 0) else source_fps
    peak_idx = int(np.argmax(scores_all)) if n_total > 0 else 0
    peak_score = float(scores_all[peak_idx]) if n_total > 0 else 0.0
    mean_score = float(scores_all.mean()) if n_total > 0 else 0.0
    gt05 = int((scores_all > 0.5).sum()) if n_total > 0 else 0

    return {
        "name": mp4_path.name,
        "frames": n_total,
        "wall_sec": t_wall,
        "infer_sec": t_infer,
        "wall_fps": n_total / max(t_wall, 1e-6),
        "infer_fps": n_total / max(t_infer, 1e-6),
        "mean_score": mean_score,
        "peak_score": peak_score,
        "peak_ts": _fmt_ts(peak_idx / eff_fps),
        "gt05_frames": gt05,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU video scanning with TinyKoharuEngine.")
    parser.add_argument("target", type=Path, help="MP4 file or directory containing MP4 files")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(r"f:\Programs\tiny-koharu\runs\128_v2_int8_2kb\v2_int8_2kb.tkh2"),
    )
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--backend", default="torch_cpu", choices=["c_dll", "torch_cpu", "ort_cpu", "torch_gpu", "ort_gpu"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=None, help="Optional thread count for CPU backends")
    parser.add_argument("--fps", type=float, default=None, help="Optional sampling FPS (default: ALL frames)")
    parser.add_argument("--hwaccel", default=None, help="Optional ffmpeg hwaccel (e.g. cuda, d3d11va)")
    args = parser.parse_args()

    if args.target.is_file():
        files = [args.target]
    else:
        files = sorted(args.target.glob("*.mp4"), key=_natural_sort_key)
    if not files:
        raise SystemExit(f"No .mp4 files found in {args.target}")

    engine = TinyKoharuEngine(args.model, img_size=args.img_size, backend=args.backend, num_threads=args.threads)
    # Warmup
    _ = engine.predict_uint8(np.zeros((args.batch_size, args.img_size, args.img_size, 3), dtype=np.uint8))

    mode_str = f"{args.fps} fps" if args.fps else "ALL frames"
    print(f"Engine: {args.backend} | Model: {args.model.name} ({args.model.stat().st_size:,} B) | Mode: {mode_str} | bs={args.batch_size}\n", flush=True)

    total_frames = 0
    total_wall = 0.0
    total_infer = 0.0

    for mp4 in files:
        r = scan_video(
            mp4, engine, img_size=args.img_size, batch_size=args.batch_size, fps=args.fps, hwaccel=args.hwaccel
        )
        total_frames += r["frames"]
        total_wall += r["wall_sec"]
        total_infer += r["infer_sec"]
        print(
            f"{r['name']}\n"
            f"  frames={r['frames']:,} | wall={r['wall_sec']:.2f}s ({r['wall_fps']:.0f} fps) | "
            f"infer={r['infer_sec']:.2f}s ({r['infer_fps']:.0f} fps) | "
            f"mean={r['mean_score']:.3f} peak={r['peak_score']:.3f}@{r['peak_ts']} (>0.5: {r['gt05_frames']})",
            flush=True,
        )

    print(
        f"\n=== TOTAL ({len(files)} episodes) ===\n"
        f"  frames={total_frames:,} | wall={total_wall:.2f}s ({total_frames/max(total_wall,1e-6):.0f} fps) | "
        f"infer={total_infer:.2f}s ({total_frames/max(total_infer,1e-6):.0f} fps)",
        flush=True,
    )


if __name__ == "__main__":
    main()
