"""Watch for newly downloaded .tar parts and preprocess them in 128x128 (BOTH color & mono in 1 pass).

Designed to run concurrently alongside download_parts.py:
- Polls tar_dir for each target part's completed XXXX.tar (ignores .tmp).
- Keeps ALL valid images (both color and monochrome/greyscale) with is_mono & is_manga flags.
- Runs swinv2pv3_v0_ls0.2 GPU teacher (bs=8, 6 CPU decode workers) -> ~50 img/s.
- Saves per-part 128x128 .npy + .npz under out_dir/parts for resumability.
"""

from __future__ import annotations

import argparse
import io
import queue
import re
import tarfile
import threading
import time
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


def load_full_metadata_lookup(
    parquet_path: Path,
    allowed_mod1000: set[int],
) -> dict[int, tuple[int, bool, bool]]:
    """Return {post_id: (rating_idx, is_mono, is_manga)} for all posts in allowed_mod1000."""
    pf = pq.ParquetFile(parquet_path)
    mono_pat = re.compile(r"\b(?:" + "|".join(sorted(EXCLUDED_TAGS)) + r")\b")
    manga_pat = re.compile(r"\b(?:manga|comic|4koma|monochrome_manga)\b")

    lookup: dict[int, tuple[int, bool, bool]] = {}
    for rg in tqdm(range(pf.num_row_groups), desc="metadata.parquet (full)"):
        t = pf.read_row_group(rg, columns=["id", "rating", "tag_string_general"])
        for pid, r, tags in zip(
            t["id"].to_pylist(), t["rating"].to_pylist(), t["tag_string_general"].to_pylist()
        ):
            if pid is None or r is None:
                continue
            pid = int(pid)
            if (pid % 1000) not in allowed_mod1000:
                continue
            r_str = str(r).strip().lower()
            if not r_str:
                continue
            r_idx = RATING_TO_IDX.get(r_str[0])
            if r_idx is None:
                continue
            t_low = str(tags).lower() if tags is not None else ""
            is_mono = bool(mono_pat.search(t_low))
            is_manga = bool(manga_pat.search(t_low))
            lookup[pid] = (r_idx, is_mono, is_manga)
    print(f"[meta] Loaded {len(lookup):,} posts (color + mono) for {len(allowed_mod1000)} parts", flush=True)
    return lookup


def process_part_128(
    tar_path: Path,
    part_id: int,
    out_parts_dir: Path,
    lookup: dict[int, tuple[int, bool, bool]],
    teacher: AnimeDBRatingTeacher,
    img_size: int = 128,
    batch_size: int = 8,
    decode_workers: int = 6,
) -> None:
    img_out = out_parts_dir / f"{part_id:04d}_images128.npy"
    meta_out = out_parts_dir / f"{part_id:04d}_meta.npz"
    if img_out.exists() and meta_out.exists():
        print(f"[skip] Part {part_id:04d} already processed.", flush=True)
        return

    out_parts_dir.mkdir(parents=True, exist_ok=True)
    images_128: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    ratings_list: list[int] = []
    ids_list: list[int] = []
    is_mono_list: list[bool] = []
    is_manga_list: list[bool] = []

    def decode_one(raw: bytes, pid: int, r_idx: int, is_mono: bool, is_manga: bool):
        try:
            with Image.open(io.BytesIO(raw)) as pil_raw:
                pil_rgb = load_rgb_white_bg(pil_raw)
                arr_128 = np.asarray(pil_rgb.resize((img_size, img_size), Image.Resampling.BILINEAR), dtype=np.uint8)
                arr_t = teacher.preprocess_image(pil_rgb)
                return pid, r_idx, is_mono, is_manga, arr_128, arr_t
        except Exception:
            return None

    infer_q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=4)
    gpu_errors: list[BaseException] = []

    def gpu_worker() -> None:
        try:
            while True:
                bx = infer_q.get()
                if bx is None:
                    infer_q.task_done()
                    break
                probs_list.append(teacher.predict_tensor_batch(bx).astype(np.float16))
                infer_q.task_done()
        except BaseException as exc:
            gpu_errors.append(exc)

    gpu_thread = threading.Thread(target=gpu_worker, daemon=True)
    gpu_thread.start()

    pending_t: list[np.ndarray] = []

    def flush() -> None:
        if not pending_t:
            return
        if gpu_errors:
            raise gpu_errors[0]
        infer_q.put(np.stack(pending_t, axis=0))
        pending_t.clear()

    def collect(fut: Future) -> bool:
        res = fut.result()
        if res is None:
            return False
        pid, r_idx, is_mono, is_manga, arr_128, arr_t = res
        images_128.append(arr_128)
        ratings_list.append(r_idx)
        ids_list.append(pid)
        is_mono_list.append(is_mono)
        is_manga_list.append(is_manga)
        pending_t.append(arr_t)
        if len(pending_t) >= batch_size:
            flush()
        return True

    t0 = time.perf_counter()
    in_flight: deque[Future] = deque()
    max_in_flight = max(batch_size * 4, decode_workers * 4)

    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        with tarfile.open(tar_path, mode="r|*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                pid = parse_post_id(member.name)
                if pid is None:
                    continue
                info = lookup.get(pid)
                if info is None:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                in_flight.append(pool.submit(decode_one, fobj.read(), pid, info[0], info[1], info[2]))
                while len(in_flight) >= max_in_flight:
                    collect(in_flight.popleft())
            while in_flight:
                collect(in_flight.popleft())
            flush()

    infer_q.put(None)
    gpu_thread.join()
    if gpu_errors:
        raise gpu_errors[0]

    n = len(ids_list)
    arr_img = np.stack(images_128, axis=0)
    arr_probs = np.concatenate(probs_list, axis=0).astype(np.float16)
    arr_rat = np.asarray(ratings_list, dtype=np.uint8)
    arr_ids = np.asarray(ids_list, dtype=np.int64)
    arr_pids = np.full(n, part_id, dtype=np.int16)
    arr_mono = np.asarray(is_mono_list, dtype=bool)
    arr_manga = np.asarray(is_manga_list, dtype=bool)

    tmp_img = img_out.with_suffix(".npy.tmp")
    with tmp_img.open("wb") as f:
        np.save(f, arr_img)
    tmp_img.replace(img_out)

    tmp_meta = meta_out.with_suffix(".npz.tmp")
    with tmp_meta.open("wb") as f:
        np.savez(
            f,
            teacher_probs=arr_probs,
            ratings=arr_rat,
            ids=arr_ids,
            part_ids=arr_pids,
            is_mono=arr_mono,
            is_manga=arr_manga,
        )
    tmp_meta.replace(meta_out)

    dt = time.perf_counter() - t0
    print(
        f"[part {part_id:04d}] saved {n:,} imgs (color={int((~arr_mono).sum()):,}, mono={int(arr_mono.sum()):,}) "
        f"in {dt:.1f}s ({n / max(dt, 1e-6):.1f} img/s)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch & preprocess newly downloaded tar parts in 128x128.")
    parser.add_argument("--tar-dir", type=Path, default=Path(r"W:\Danbooru2024"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"W:\tiny-koharu-data\extra40"))
    parser.add_argument("--parts", type=int, nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--decode-workers", type=int, default=6)
    args = parser.parse_args()

    parts_dir = args.out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_set = set(args.parts)

    lookup = load_full_metadata_lookup(args.tar_dir / "metadata.parquet", part_set)
    teacher = AnimeDBRatingTeacher("swinv2pv3_v0_ls0.2", use_gpu=True)
    print(f"[teacher] {teacher.model_name} ready ({teacher.active_providers})", flush=True)

    pending = list(args.parts)
    done_cnt = 0
    total = len(pending)

    while pending:
        progressed = False
        for p in list(pending):
            img_out = parts_dir / f"{p:04d}_images128.npy"
            meta_out = parts_dir / f"{p:04d}_meta.npz"
            if img_out.exists() and meta_out.exists():
                pending.remove(p)
                done_cnt += 1
                print(f"[skip] Part {p:04d} already done ({done_cnt}/{total})", flush=True)
                progressed = True
                continue
            tar_path = args.tar_dir / f"{p:04d}.tar"
            if tar_path.exists() and tar_path.stat().st_size > 0:
                process_part_128(
                    tar_path=tar_path,
                    part_id=p,
                    out_parts_dir=parts_dir,
                    lookup=lookup,
                    teacher=teacher,
                    batch_size=args.batch_size,
                    decode_workers=args.decode_workers,
                )
                pending.remove(p)
                done_cnt += 1
                print(f"[progress] {done_cnt}/{total} parts completed", flush=True)
                progressed = True
                break
        if pending and not progressed:
            time.sleep(5.0)

    print(f"[ALL DONE] Completed all {total} parts in {parts_dir}", flush=True)


if __name__ == "__main__":
    main()
