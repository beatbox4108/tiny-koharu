"""Train and evaluate TinyKoharuV2 presets (v2_int8_2kb, v2_hybrid_2kb, v2_baseline)."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tiny_koharu.export.quantize_v2 import export_tkh2, load_tkh2_into_model
from tiny_koharu.models.tiny_cnn_v2 import V2_PRESETS, build_v2_model
from tiny_koharu.train.distill import _augment_ycbcr, _make_balanced_indices
from tiny_koharu.utils import IDX_TO_RATING, RATING_WEIGHTS_NP, probs_to_score_np, rgb_uint8_to_ycbcr_torch


@torch.no_grad()
def eval_v2(model, images, targets, ratings, indices, batch_size, device):
    model.eval()
    preds = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        x = rgb_uint8_to_ycbcr_torch(torch.from_numpy(images[idx]).to(device, non_blocking=True))
        preds[start : start + len(idx)] = torch.sigmoid(model(x)).cpu().numpy()

    t_val = targets[indices]
    r_val = ratings[indices]
    abs_err = np.abs(preds - t_val)
    g_m = r_val == 0
    e_m = r_val == 3
    g_fp = int((preds[g_m] > 0.5).sum()) if g_m.any() else 0
    e_fn = int((preds[e_m] < 0.5).sum()) if e_m.any() else 0
    metrics = {
        "mae": float(abs_err.mean()),
        "macro_mae": float(np.mean([abs_err[r_val == c].mean() for c in range(4) if (r_val == c).any()])),
        "within_0.2": float(np.mean(abs_err <= 0.2)),
        "hard_mae": float(np.mean(np.abs(preds - RATING_WEIGHTS_NP[r_val]))),
        "g_gt_0.5": g_fp,
        "g_gt_0.5_pct": float(g_fp / max(int(g_m.sum()), 1) * 100.0),
        "e_lt_0.5": e_fn,
        "e_lt_0.5_pct": float(e_fn / max(int(e_m.sum()), 1) * 100.0),
        "ge_err_pct": float((g_fp + e_fn) / max(int(g_m.sum() + e_m.sum()), 1) * 100.0),
    }
    for c, name in enumerate(IDX_TO_RATING):
        if (r_val == c).any():
            metrics[f"mean_pred_{name}"] = float(preds[r_val == c].mean())
    return metrics


def train_one(preset_name: str, args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path("runs") / f"{args.out_prefix}{preset_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    images = np.load(args.data_dir / args.images_file)
    teacher_probs = np.load(args.data_dir / "teacher_probs.npy").astype(np.float32)
    ratings = np.load(args.data_dir / "ratings.npy")
    part_ids = np.load(args.data_dir / "part_ids.npy")

    alphas = np.asarray(args.class_teacher_alphas, dtype=np.float32)[ratings]
    targets = (alphas * probs_to_score_np(teacher_probs) + (1.0 - alphas) * RATING_WEIGHTS_NP[ratings]).astype(np.float32)
    sample_weights = np.asarray(args.class_loss_weights, dtype=np.float32)[ratings]

    test_mask = np.isin(part_ids, [0, 50])
    val_mask = np.isin(part_ids, [100, 150])
    train_idx = np.flatnonzero(~(val_mask | test_mask))
    val_idx = np.flatnonzero(val_mask)
    test_idx = np.flatnonzero(test_mask)

    model, preset = build_v2_model(preset_name, use_bn=True)
    model = model.to(device)
    print(f"\n================ {preset_name} ({preset}) ================", flush=True)

    def run_stage(stage: str, epochs: int, lr: float) -> dict:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        best_macro = math.inf
        best_m = {}
        best_path = out_dir / f"best_{stage}.pt"

        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            ep_idx = _make_balanced_indices(train_idx, ratings, rng)
            loss_sum = 0.0
            for start in range(0, len(ep_idx), args.batch_size):
                idx = ep_idx[start : start + args.batch_size]
                x = rgb_uint8_to_ycbcr_torch(torch.from_numpy(images[idx]).to(device, non_blocking=True))
                x = _augment_ycbcr(x)
                y = torch.from_numpy(targets[idx]).to(device, non_blocking=True)
                sw = torch.from_numpy(sample_weights[idx]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                per_sample = F.binary_cross_entropy_with_logits(model(x), y, reduction="none")
                loss = (per_sample * sw).mean()
                loss.backward()
                opt.step()
                loss_sum += float(loss.item()) * len(idx)
            sched.step()

            vm = eval_v2(model, images, targets, ratings, val_idx, args.batch_size * 2, device)
            mark = ""
            if vm["macro_mae"] < best_macro:
                best_macro = vm["macro_mae"]
                best_m = dict(vm)
                torch.save(model.state_dict(), best_path)
                mark = " *"
            if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
                print(
                    f"[{stage} {ep:02d}/{epochs:02d}] loss={loss_sum/len(ep_idx):.4f} "
                    f"val_mae={vm['mae']:.4f} macro={vm['macro_mae']:.4f} "
                    f"w0.2={vm['within_0.2']*100:.1f}% ge_err={vm['ge_err_pct']:.2f}% ({time.perf_counter()-t0:.1f}s){mark}",
                    flush=True,
                )

        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        return best_m

    fp32_val = run_stage("fp32", args.epochs, args.lr)

    model.enable_qat()
    qat_val = run_stage("qat", args.qat_epochs, args.lr * 0.1)

    tkh_path = out_dir / f"{preset_name}.tkh2"
    max_bytes = 2048 if "2kb" in preset_name else None
    tkh_bytes = export_tkh2(model, tkh_path, max_bytes=max_bytes)

    dec = load_tkh2_into_model(tkh_path).to(device)
    q_val = eval_v2(dec, images, targets, ratings, val_idx, args.batch_size * 2, device)
    q_test = eval_v2(dec, images, targets, ratings, test_idx, args.batch_size * 2, device)

    print(
        f"[FINAL {preset_name}] {tkh_bytes:,} bytes | TEST mae={q_test['mae']:.4f} "
        f"macro={q_test['macro_mae']:.4f} w0.2={q_test['within_0.2']*100:.1f}% "
        f"g>0.5={q_test['g_gt_0.5']}({q_test['g_gt_0.5_pct']:.2f}%) "
        f"e<0.5={q_test['e_lt_0.5']}({q_test['e_lt_0.5_pct']:.2f}%) "
        f"total_ge={q_test['ge_err_pct']:.2f}%",
        flush=True,
    )

    report = {
        "preset": asdict(preset),
        "tkh_bytes": tkh_bytes,
        "fp32_val": fp32_val,
        "qat_val": qat_val,
        "quantized_val": q_val,
        "quantized_test": q_test,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(r"W:\tiny-koharu-data\merged"))
    parser.add_argument("--images-file", default="images.npy", help="Image array filename inside data-dir (e.g. images_128.npy)")
    parser.add_argument("--out-prefix", default="", help="Prefix for runs/<prefix><preset> output dir")
    parser.add_argument("--presets", nargs="+", default=["v2_int8_2kb", "v2_hybrid_2kb", "v2_baseline"], choices=list(V2_PRESETS))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--qat-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--class-teacher-alphas", type=float, nargs=4, default=[0.4, 0.9, 0.9, 0.4])
    parser.add_argument("--class-loss-weights", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for p in args.presets:
        train_one(p, args)


if __name__ == "__main__":
    main()
