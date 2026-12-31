"""Build 128x128 uint8 images_128.npy aligned 1:1 with existing merged/ids.npy (no teacher rerun).

Reuses existing teacher_probs.npy, ratings.npy, ids.npy, and part_ids.npy from W:\\tiny-koharu-data\\merged.
Reads each .tar strictly sequentially and decodes/resizes in parallel on CPU.
"""

from __future__ import annotations

import argparse
import io
import tarfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile
from tqdm import tqdm

from tiny_koharu.data.prepare_dataset import parse_post_id
from tiny_koharu.data.teacher import load_rgb_white_bg

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 100_000_000


def decode_resize(raw: bytes, idx: int, img_size: int) -> tuple[int, np.ndarray]:
    with Image.open(io.BytesIO(raw)) as pil_raw:
        pil_rgb = load_rgb_white_bg(pil_raw)
        resized = pil_rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
        return idx, np.asarray(resized, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 128x128 .npy aligned with existing merged dataset.")
    parser.add_argument("--tar-dir", type=Path, default=Path(r"W:\Danbooru2024"))
    parser.add_argument("--merged-dir", type=Path, default=Path(r"W:\tiny-koharu-data\merged"))
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    ids = np.load(args.merged_dir / "ids.npy")
    part_ids = np.load(args.merged_dir / "part_ids.npy")
    n = len(ids)
    out_path = args.merged_dir / f"images_{args.img_size}.npy"
    tmp_path = out_path.with_suffix(".npy.tmp")

    print(
        f"[build] Target: {out_path} ({n:,} x {args.img_size}x{args.img_size}x3 uint8 = "
        f"{n * args.img_size * args.img_size * 3 / (1024**3):.2f} GB)",
        flush=True,
    )

    # Group target indices by part_id -> {post_id: global_index}
    unique_parts = sorted(int(p) for p in np.unique(part_ids))
    part_maps: dict[int, dict[int, int]] = {}
    for p in unique_parts:
        idxs = np.flatnonzero(part_ids == p)
        part_maps[p] = {int(ids[i]): int(i) for i in idxs}

    mm = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(n, args.img_size, args.img_size, 3))
    filled = 0
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for p in unique_parts:
            tar_path = args.tar_dir / f"{p:04d}.tar"
            pmap = part_maps[p]
            in_flight: deque[Future] = deque()
            max_in_flight = args.workers * 8
            part_filled = 0

            with tarfile.open(tar_path, mode="r|*") as tf:
                pbar = tqdm(total=len(pmap), desc=f"{tar_path.name} -> {args.img_size}px", unit="img")
                for member in tf:
                    if not member.isfile():
                        continue
                    pid = parse_post_id(member.name)
                    if pid is None:
                        continue
                    g_idx = pmap.get(pid)
                    if g_idx is None:
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    in_flight.append(pool.submit(decode_resize, raw, g_idx, args.img_size))

                    while len(in_flight) >= max_in_flight:
                        idx_out, arr = in_flight.popleft().result()
                        mm[idx_out] = arr
                        part_filled += 1
                        pbar.update(1)

                while in_flight:
                    idx_out, arr = in_flight.popleft().result()
                    mm[idx_out] = arr
                    part_filled += 1
                    pbar.update(1)
                pbar.close()

            filled += part_filled
            print(f"[part {p:04d}] {part_filled:,}/{len(pmap):,} filled (total {filled:,}/{n:,})", flush=True)

    mm.flush()
    del mm
    if filled != n:
        raise RuntimeError(f"Mismatch: filled {filled} != expected {n}")
    tmp_path.replace(out_path)
    print(f"[done] Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
