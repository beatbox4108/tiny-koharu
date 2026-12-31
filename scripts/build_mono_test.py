"""Extract a real monochrome/greyscale/manga test set from 0000.tar & 0050.tar with teacher scores."""

from __future__ import annotations

import io
import re
import tarfile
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
    out_dir = Path(r"W:\tiny-koharu-data\mono_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    if (out_dir / "images_128.npy").exists() and (out_dir / "teacher_probs.npy").exists():
        print(f"[skip] Already exists: {out_dir}")
        return

    # Load ONLY posts from parts 0 and 50 that HAVE monochrome/greyscale tags
    pf = pq.ParquetFile(tar_dir / "metadata.parquet")
    mono_pat = re.compile(r"\b(?:" + "|".join(sorted(EXCLUDED_TAGS)) + r")\b")
    manga_pat = re.compile(r"\b(?:manga|comic|4koma|monochrome_manga)\b")

    lookup: dict[int, tuple[int, bool]] = {}
    for rg in tqdm(range(pf.num_row_groups), desc="scan metadata (mono)"):
        t = pf.read_row_group(rg, columns=["id", "rating", "tag_string_general"])
        for pid, r, tags in zip(t["id"].to_pylist(), t["rating"].to_pylist(), t["tag_string_general"].to_pylist()):
            if pid is None or r is None or tags is None:
                continue
            pid = int(pid)
            if (pid % 1000) not in (0, 50):
                continue
            r_idx = RATING_TO_IDX.get(str(r).strip().lower()[0])
            if r_idx is None:
                continue
            t_low = str(tags).lower()
            if mono_pat.search(t_low):
                is_manga = bool(manga_pat.search(t_low))
                lookup[pid] = (r_idx, is_manga)

    print(f"[mono] Found {len(lookup):,} monochrome/greyscale posts in parts 0 & 50", flush=True)
    teacher = AnimeDBRatingTeacher("swinv2pv3_v0_ls0.2", use_gpu=True)

    imgs_128: list[np.ndarray] = []
    ratings: list[int] = []
    is_manga_list: list[bool] = []
    probs_list: list[np.ndarray] = []
    pending_t: list[np.ndarray] = []

    for part in (0, 50):
        tar_path = tar_dir / f"{part:04d}.tar"
        with tarfile.open(tar_path, mode="r|*") as tf:
            for member in tqdm(tf, desc=f"mono {tar_path.name}", unit="entry"):
                if not member.isfile():
                    continue
                pid = parse_post_id(member.name)
                if pid is None or pid not in lookup:
                    continue
                r_idx, is_manga = lookup[pid]
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                try:
                    with Image.open(io.BytesIO(fobj.read())) as raw_img:
                        rgb = load_rgb_white_bg(raw_img)
                        imgs_128.append(np.asarray(rgb.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.uint8))
                        pending_t.append(teacher.preprocess_image(rgb))
                except Exception:
                    continue
                ratings.append(r_idx)
                is_manga_list.append(is_manga)
                if len(pending_t) >= 8:
                    probs_list.append(teacher.predict_tensor_batch(np.stack(pending_t, axis=0)).astype(np.float16))
                    pending_t.clear()

    if pending_t:
        probs_list.append(teacher.predict_tensor_batch(np.stack(pending_t, axis=0)).astype(np.float16))
        pending_t.clear()

    arr_img = np.stack(imgs_128, axis=0)
    arr_rat = np.asarray(ratings, dtype=np.uint8)
    arr_manga = np.asarray(is_manga_list, dtype=bool)
    arr_probs = np.concatenate(probs_list, axis=0).astype(np.float16)

    np.save(out_dir / "images_128.npy", arr_img)
    np.save(out_dir / "ratings.npy", arr_rat)
    np.save(out_dir / "is_manga.npy", arr_manga)
    np.save(out_dir / "teacher_probs.npy", arr_probs)

    counts = {k: int((arr_rat == v).sum()) for k, v in RATING_TO_IDX.items()}
    print(f"[done] Saved {len(arr_rat):,} monochrome test images (manga_tagged={int(arr_manga.sum()):,}), counts={counts}")


if __name__ == "__main__":
    main()
