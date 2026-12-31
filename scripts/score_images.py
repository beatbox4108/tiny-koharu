"""CLI to score anime illustration files or directories with TinyKoharuEngine.

Usage:
    python scripts/score_images.py path/to/image.png
    python scripts/score_images.py path/to/folder --backend ort_cpu
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tiny_koharu.infer import TinyKoharuEngine

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score anime illustrations with tiny-koharu.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Image files or directories")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(r"f:\Programs\tiny-koharu\runs\128_v2_int8_2kb\v2_int8_2kb.tkh2"),
    )
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--backend", default="ort_cpu", choices=["ort_cpu", "ort_gpu", "torch_cpu", "torch_gpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    paths: list[Path] = []
    for p in args.inputs:
        if p.is_dir():
            paths.extend(sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in IMG_EXTS))
        elif p.is_file():
            paths.append(p)
    if not paths:
        raise SystemExit("No image files found.")

    eng = TinyKoharuEngine(args.model, img_size=args.img_size, backend=args.backend)
    scores = eng.predict_paths(paths, batch_size=args.batch_size)
    for p, s in zip(paths, scores):
        tag = "SAFE" if s < 0.2 else ("SENSITIVE" if s < 0.5 else ("QUESTIONABLE" if s < 0.75 else "EXPLICIT"))
        print(f"{s:.4f}  [{tag:12s}]  {p}")


if __name__ == "__main__":
    main()
