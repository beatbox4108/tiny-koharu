"""CLI to run RAM-resident knowledge distillation + QAT + 2KB .tkh export.

Usage:
    python scripts/train_distill.py --preset baseline_64kb --out-dir runs/baseline_64kb
    python scripts/train_distill.py --preset int4_2kb --out-dir runs/int4_2kb
    python scripts/train_distill.py --preset int8_2kb --out-dir runs/int8_2kb
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tiny_koharu.models.tiny_cnn import MODEL_PRESETS
from tiny_koharu.train.distill import TrainConfig, run_distillation


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and quantize TinyKoharuNet via distillation.")
    parser.add_argument("--data-dir", type=Path, default=Path(r"W:\tiny-koharu-data\merged"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--preset", choices=list(MODEL_PRESETS), default="int4_2kb")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--qat-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--class-teacher-alphas",
        type=float,
        nargs=4,
        default=[0.4, 0.9, 0.9, 0.4],
        metavar=("G", "S", "Q", "E"),
        help="Per-class teacher soft-label blend ratios for [g, s, q, e] (default: 0.4 0.9 0.9 0.4)",
    )
    parser.add_argument("--val-parts", type=int, nargs="*", default=None)
    parser.add_argument("--test-parts", type=int, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    out_dir = args.out_dir or Path("runs") / args.preset
    cfg = TrainConfig(
        data_dir=args.data_dir,
        out_dir=out_dir,
        preset=args.preset,
        epochs=args.epochs,
        qat_epochs=args.qat_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        class_teacher_alphas=tuple(args.class_teacher_alphas),
        val_parts=tuple(args.val_parts) if args.val_parts is not None else None,
        test_parts=tuple(args.test_parts) if args.test_parts is not None else None,
        seed=args.seed,
        augment=not args.no_augment,
        device=args.device,
    )
    run_distillation(cfg)


if __name__ == "__main__":
    main()
