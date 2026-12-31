"""Extract all monochrome/greyscale/manga images from parts 0100..0950 (18 parts) with swinv2pv3 GPU teacher."""

from __future__ import annotations

import io
import re
import tarfile
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile
from tqdm import tqdm

from tiny_koharu.data.prepare_dataset import parse_post_id
from tiny_koharu.data.teacher import AnimeDBRatingTeacher, load_rgb_white_bg
from tiny_koharu.utils import EXCLUDED_TAGS, RATING_TO_IDX

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 100_000_000


def main() -> None:
    tar_dir = Path(r"W:\Danbooru2024")
    out_dir = Path(r"W:\tiny-koharu-data\mono_trainval")
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "images_128.npy").exists() and (out_dir / "teacher_probs.npy").exists():
        print(f"[skip] Already exists: {out_dir}")
        return

    parts = list(range(100, 1000, 50))  # 18 parts: 0100..0950
    part_set = set(parts)

    pf = pq.ParquetFile(tar_dir / "metadata.parquet")
    mono_pat = re.compile(r"\b(?:" + "|".join(sorted(EXCLUDED_TAGS)) + r")\b")
    manga_pat = re.compile(r"\b(?:manga|comic|4koma|monochrome_manga)\b")

    lookup: dict[int, tuple[int, bool]] = {}
    for rg in tqdm(range(pf.num_row_groups), desc="scan metadata (mono 18 parts)"):
        t = pf.read_row_group(rg, columns=["id", "rating", "tag_string_general"])
        for pid, r, tags in zip(t["id"].to_pylist(), t["rating"].to_pylist(), t["tag_string_general"].to_pylist()):
            if pid is None or r is None or tags is None:
                continue
            pid = int(pid)
            if (pid % 1000) not in part_set:
                continue
            r_idx = RATING_TO_IDX.get(str(r).strip().lower()[0])
            if r_idx is None:
                continue
            t_low = str(tags).lower()
            if mono_pat.search(t_low):
                lookup[pid] = (r_idx, bool(manga_pat.search(t_low)))

    print(f"[mono_trainval] Found {len(lookup):,} eligible monochrome posts across 18 parts", flush=True)
    teacher = AnimeDBRatingTeacher("swinv2pv3_v0_ls0.2", use_gpu=True)

    imgs_128: list[np.ndarray] = []
    ratings: list[int] = []
    part_ids: list[int] = []
    is_manga_list: list[bool] = []
    probs_list: list[np.ndarray] = []
    pending_t: list[np.ndarray] = []

    def decode_one(raw: bytes, r_idx: int, is_manga: bool, part: int):
        try:
            with Image.open(io.BytesIO(raw)) as raw_img:
                rgb = load_rgb_white_bg(raw_img)
                arr_128 = np.asarray(rgb.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.uint8)
                arr_t = teacher.preprocess_image(rgb)
                return arr_128, arr_t, r_idx, is_manga, part
        except Exception:
            return None

    def flush() -> None:
        if not pending_t:
            return
        probs_list.append(teacher.predict_tensor_batch(np.stack(pending_t, axis=0)).astype(np.float16))
        pending_t.clear()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for part in parts:
            tar_path = tar_dir / f"{part:04d}.tar"
            in_flight: deque[Future] = deque()
            cnt = 0
            with tarfile.open(tar_path, mode="r|*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    pid = parse_post_id(member.name)
                    if pid is None or pid not in lookup:
                        continue
                    r_idx, is_manga = lookup[pid]
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    in_flight.append(pool.submit(decode_one, fobj.read(), r_idx, is_manga, part))
                    while len(in_flight) >= 32:
                        res = in_flight.popleft().result()
                        if res is not None:
                            a128, at, ri, im, pt = res
                            imgs_128.append(a128)
                            ratings.append(ri)
                            is_manga_list.append(im)
                            part_ids.append(pt)
                            pending_t.append(at)
                            cnt += 1
                            if len(pending_t) >= 8:
                                flush()
            while in_flight:
                res = in_flight.popleft().result()
                if res is not None:
                    a128, at, ri, im, pt = res
                    imgs_128.append(a128)
                    ratings.append(ri)
                    is_manga_list.append(im)
                    part_ids.append(pt)
                    pending_t.append(at)
                    cnt += 1
                    if len(pending_t) >= 8:
                        flush()
            flush()
            print(f"[part {part:04d}] extracted {cnt:,} mono images (total {len(ratings):,})", flush=True)

    arr_img = np.stack(imgs_128, axis=0)
    arr_rat = np.asarray(ratings, dtype=np.uint8)
    arr_pids = np.asarray(part_ids, dtype=np.int16)
    arr_manga = np.asarray(is_manga_list, dtype=bool)
    arr_probs = np.concatenate(probs_list, axis=0).astype(np.float16)

    np.save(out_dir / "images_128.npy", arr_img)
    np.save(out_dir / "ratings.npy", arr_rat)
    np.save(out_dir / "part_ids.npy", arr_pids)
    np.save(out_dir / "is_manga.npy", arr_manga)
    np.save(out_dir / "teacher_probs.npy", arr_probs)

    counts = {k: int((arr_rat == v).sum()) for k, v in RATING_TO_IDX.items()}
    print(f"[done] Saved {len(arr_rat):,} mono train+val images (manga={int(arr_manga.sum()):,}), counts={counts}", flush=True)


if __name__ == "__main__":
    main()
