"""Build 256x256 uint8 arrays for the 20-part color + monochrome datasets (no teacher rerun).

Generates:
  - W:\\tiny-koharu-data\\merged\\images_256.npy        (147,988 x 256x256x3 = 27.1 GB)
  - W:\\tiny-koharu-data\\mono_trainval\\images_256.npy ( 10,886 x 256x256x3 =  2.0 GB)
  - W:\\tiny-koharu-data\\mono_test\\images_256.npy     (  1,177 x 256x256x3 =  0.2 GB)

Reads each of the 20 .tar files in a single sequential pass and populates both color and mono
memmaps simultaneously using 8 CPU decode/resize threads.
"""

from __future__ import annotations

import io
import re
import tarfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile
from tqdm import tqdm

from tiny_koharu.data.prepare_dataset import parse_post_id
from tiny_koharu.data.teacher import load_rgb_white_bg
from tiny_koharu.utils import EXCLUDED_TAGS, RATING_TO_IDX

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 100_000_000

IMG_SIZE = 256


def decode_resize(raw: bytes, target_tag: int, idx: int) -> tuple[int, int, np.ndarray]:
    with Image.open(io.BytesIO(raw)) as pil_raw:
        pil_rgb = load_rgb_white_bg(pil_raw)
        resized = pil_rgb.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        return target_tag, idx, np.asarray(resized, dtype=np.uint8)


def main() -> None:
    tar_dir = Path(r"W:\Danbooru2024")
    base = Path(r"W:\tiny-koharu-data")
    merged_dir = base / "merged"
    mono_tv_dir = base / "mono_trainval"
    mono_test_dir = base / "mono_test"

    c_ids = np.load(merged_dir / "ids.npy")
    c_parts = np.load(merged_dir / "part_ids.npy")

    # Build color lookup: part -> {post_id: idx}
    parts = sorted(int(p) for p in np.unique(c_parts))
    c_maps: dict[int, dict[int, int]] = {}
    for p in parts:
        idxs = np.flatnonzero(c_parts == p)
        c_maps[p] = {int(c_ids[i]): int(i) for i in idxs}

    # Note: mono_trainval & mono_test did not save ids.npy; reconstruct their exact extraction order
    # by matching metadata lookup order in each tar (identical to build_mono_train.py / build_mono_test.py).
    pf = pq.ParquetFile(tar_dir / "metadata.parquet")
    mono_pat = re.compile(r"\b(?:" + "|".join(sorted(EXCLUDED_TAGS)) + r")\b")
    mono_eligible: set[int] = set()
    part_set = set(parts)
    for rg in tqdm(range(pf.num_row_groups), desc="scan metadata (mono ids)"):
        t = pf.read_row_group(rg, columns=["id", "rating", "tag_string_general"])
        for pid, r, tags in zip(t["id"].to_pylist(), t["rating"].to_pylist(), t["tag_string_general"].to_pylist()):
            if pid is None or r is None or tags is None:
                continue
            pid = int(pid)
            if (pid % 1000) not in part_set:
                continue
            if RATING_TO_IDX.get(str(r).strip().lower()[0]) is None:
                continue
            if mono_pat.search(str(tags).lower()):
                mono_eligible.add(pid)

    n_c = len(c_ids)
    n_mtv = len(np.load(mono_tv_dir / "ratings.npy"))
    n_mtest = len(np.load(mono_test_dir / "ratings.npy"))
    print(f"[256px] Targets: color={n_c:,}, mono_tv={n_mtv:,}, mono_test={n_mtest:,} (total {(n_c+n_mtv+n_mtest)*256*256*3/(1024**3):.2f} GB)", flush=True)

    c_tmp = merged_dir / "images_256.npy.tmp"
    mtv_tmp = mono_tv_dir / "images_256.npy.tmp"
    mtest_tmp = mono_test_dir / "images_256.npy.tmp"

    mm_c = np.lib.format.open_memmap(c_tmp, mode="w+", dtype=np.uint8, shape=(n_c, IMG_SIZE, IMG_SIZE, 3))
    mm_mtv = np.lib.format.open_memmap(mtv_tmp, mode="w+", dtype=np.uint8, shape=(n_mtv, IMG_SIZE, IMG_SIZE, 3))
    mm_mtest = np.lib.format.open_memmap(mtest_tmp, mode="w+", dtype=np.uint8, shape=(n_mtest, IMG_SIZE, IMG_SIZE, 3))

    c_filled = 0
    mtv_idx = 0
    mtest_idx = 0
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=8) as pool:
        for p in parts:
            tar_path = tar_dir / f"{p:04d}.tar"
            cmap = c_maps[p]
            is_test_part = p in (0, 50)
            in_flight: deque[Future] = deque()
            part_c = 0
            part_m = 0

            with tarfile.open(tar_path, mode="r|*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    pid = parse_post_id(member.name)
                    if pid is None:
                        continue

                    c_idx = cmap.get(pid)
                    is_mono = pid in mono_eligible
                    if c_idx is None and not is_mono:
                        continue

                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()

                    if c_idx is not None:
                        in_flight.append(pool.submit(decode_resize, raw, 0, c_idx))
                    elif is_mono:
                        if is_test_part:
                            if mtest_idx < n_mtest:
                                in_flight.append(pool.submit(decode_resize, raw, 2, mtest_idx))
                                mtest_idx += 1
                        else:
                            if mtv_idx < n_mtv:
                                in_flight.append(pool.submit(decode_resize, raw, 1, mtv_idx))
                                mtv_idx += 1

                    while len(in_flight) >= 64:
                        try:
                            tag, idx_out, arr = in_flight.popleft().result()
                            if tag == 0:
                                mm_c[idx_out] = arr
                                part_c += 1
                            elif tag == 1:
                                mm_mtv[idx_out] = arr
                                part_m += 1
                            else:
                                mm_mtest[idx_out] = arr
                                part_m += 1
                        except Exception:
                            pass

                while in_flight:
                    try:
                        tag, idx_out, arr = in_flight.popleft().result()
                        if tag == 0:
                            mm_c[idx_out] = arr
                            part_c += 1
                        elif tag == 1:
                            mm_mtv[idx_out] = arr
                            part_m += 1
                        else:
                            mm_mtest[idx_out] = arr
                            part_m += 1
                    except Exception:
                        pass

            c_filled += part_c
            print(f"[part {p:04d}] color={part_c:,}, mono={part_m:,} (elapsed {time.perf_counter()-t0:.0f}s)", flush=True)

    mm_c.flush(); del mm_c
    mm_mtv.flush(); del mm_mtv
    mm_mtest.flush(); del mm_mtest

    c_tmp.replace(merged_dir / "images_256.npy")
    mtv_tmp.replace(mono_tv_dir / "images_256.npy")
    mtest_tmp.replace(mono_test_dir / "images_256.npy")
    print(f"[DONE] Saved 256px datasets in {time.perf_counter()-t0:.1f}s (c={c_filled:,}, mtv={mtv_idx:,}, mtest={mtest_idx:,})", flush=True)


if __name__ == "__main__":
    main()
