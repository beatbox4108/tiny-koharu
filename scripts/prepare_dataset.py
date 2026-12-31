"""CLI to build 64x64 uint8 .npy dataset + teacher soft labels from Danbooru2024 .tar files.

Usage:
    python scripts/prepare_dataset.py --tar-dir W:\\Danbooru2024 --out-dir W:\\tiny-koharu-data
    python scripts/prepare_dataset.py --parts 0 50 --max-samples-per-tar 1000  # quick smoke test
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tiny_koharu.data.prepare_dataset import (
    discover_tar_files,
    load_metadata_lookup,
    merge_parts,
    parse_part_id,
    process_single_tar,
)
from tiny_koharu.data.teacher import AnimeDBRatingTeacher


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 64x64 .npy dataset with teacher soft labels.")
    parser.add_argument("--tar-dir", type=Path, default=Path(r"W:\Danbooru2024"))
    parser.add_argument("--metadata", type=Path, default=None, help="Path to metadata.parquet (default: <tar-dir>/metadata.parquet)")
    parser.add_argument("--out-dir", type=Path, default=Path(r"W:\tiny-koharu-data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(r"W:\cache\hf"))
    parser.add_argument("--teacher", default="swinv2pv3_v0_ls0.2", help="Model name in deepghs/anime_dbrating (or 'none')")
    parser.add_argument("--batch-size", type=int, default=8, help="Teacher ONNX batch size (8 fits comfortably in 12GB VRAM)")
    parser.add_argument("--decode-workers", type=int, default=6, help="CPU threads for parallel image decode/resize")
    parser.add_argument("--img-size", type=int, default=64, help="Student input image size")
    parser.add_argument("--parts", type=int, nargs="*", default=None, help="Specific part numbers to process (default: all *.tar)")
    parser.add_argument("--max-samples-per-tar", type=int, default=None, help="Optional cap per tar (for smoke tests)")
    parser.add_argument("--overwrite", action="store_true", help="Reprocess already-completed parts")
    parser.add_argument("--no-merge", action="store_true", help="Skip merging per-part files at the end")
    parser.add_argument("--cpu", action="store_true", help="Force CPU for teacher ONNX inference")
    args = parser.parse_args()

    tar_files = discover_tar_files(args.tar_dir, args.parts)
    if not tar_files:
        raise SystemExit(f"No matching .tar files found in {args.tar_dir}")

    meta_path = args.metadata or (args.tar_dir / "metadata.parquet")
    if not meta_path.exists():
        raise SystemExit(f"metadata.parquet not found at {meta_path}")

    part_ids = {parse_part_id(p) for p in tar_files}
    print(f"Found {len(tar_files)} tar file(s): {[p.name for p in tar_files]}", flush=True)

    lookup = load_metadata_lookup(meta_path, allowed_mod1000=part_ids)

    teacher = None
    if args.teacher.lower() != "none":
        teacher = AnimeDBRatingTeacher(
            model_name=args.teacher,
            cache_dir=args.cache_dir,
            use_gpu=not args.cpu,
        )
        print(
            f"[teacher] Loaded {args.teacher} (img_size={teacher.img_size}, providers={teacher.active_providers})",
            flush=True,
        )

    parts_dir = args.out_dir / "parts"
    for tar_path in tar_files:
        process_single_tar(
            tar_path=tar_path,
            out_parts_dir=parts_dir,
            metadata_lookup=lookup,
            teacher=teacher,
            img_size=args.img_size,
            batch_size=args.batch_size,
            decode_workers=args.decode_workers,
            max_samples=args.max_samples_per_tar,
            overwrite=args.overwrite,
        )

    if not args.no_merge:
        merge_parts(parts_dir, args.out_dir / "merged", teacher_model=args.teacher)


if __name__ == "__main__":
    main()
