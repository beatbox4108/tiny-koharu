"""Probe the 64x64 resolution upper bound using a pretrained timm backbone (MobileNetV3-Large).

Uses the exact same 64x64 dataset, train/val/test split, class balancing, and target scores
as train_distill.py to separate resolution limits from tiny-model capacity limits.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny_koharu.utils import IDX_TO_RATING, RATING_WEIGHTS_NP, probs_to_score_np


def _make_balanced_indices(train_idx: np.ndarray, ratings: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    buckets = [train_idx[ratings[train_idx] == c] for c in range(4)]
    per_class = len(train_idx) // 4
    chosen = [rng.choice(b, size=per_class, replace=len(b) < per_class) for b in buckets]
    out = np.concatenate(chosen, axis=0)
    rng.shuffle(out)
    return out


def _prep_rgb(x_u8: torch.Tensor, augment: bool) -> torch.Tensor:
    # (B, 64, 64, 3) uint8 -> (B, 3, 64, 64) float32 ImageNet-normalized
    x = x_u8.permute(0, 3, 1, 2).to(torch.float32) * (1.0 / 255.0)
    if augment:
        b = x.shape[0]
        flip = torch.rand(b, device=x.device) < 0.5
        if flip.any():
            x[flip] = torch.flip(x[flip], dims=[3])
        if torch.rand(1).item() < 0.5:
            crop = int(torch.randint(56, 65, (1,)).item())
            if crop < 64:
                top = int(torch.randint(0, 65 - crop, (1,)).item())
                left = int(torch.randint(0, 65 - crop, (1,)).item())
                x = F.interpolate(x[:, :, top : top + crop, left : left + crop], size=(64, 64), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def evaluate(model: nn.Module, images: np.ndarray, targets: np.ndarray, ratings: np.ndarray, indices: np.ndarray, device: torch.device) -> tuple[dict[str, float], np.ndarray]:
    model.eval()
    preds = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), 512):
        idx = indices[start : start + 512]
        x = _prep_rgb(torch.from_numpy(images[idx]).to(device, non_blocking=True), augment=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).squeeze(-1)
        preds[start : start + len(idx)] = torch.sigmoid(logits).float().cpu().numpy()

    t_val = targets[indices]
    r_val = ratings[indices]
    abs_err = np.abs(preds - t_val)
    mae = float(abs_err.mean())
    within_02 = float(np.mean(abs_err <= 0.2))
    hard_mae = float(np.mean(np.abs(preds - RATING_WEIGHTS_NP[r_val])))
    class_maes = [float(abs_err[r_val == c].mean()) for c in range(4)]
    metrics = {
        "mae": mae,
        "macro_mae": float(np.mean(class_maes)),
        "within_0.2": within_02,
        "hard_mae": hard_mae,
    }
    for c, name in enumerate(IDX_TO_RATING):
        metrics[f"mean_{name}"] = float(preds[r_val == c].mean())
    return metrics, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(r"W:\tiny-koharu-data\merged"))
    parser.add_argument("--arch", default="mobilenetv3_large_100")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")

    images = np.load(args.data_dir / "images.npy")
    teacher_probs = np.load(args.data_dir / "teacher_probs.npy").astype(np.float32)
    ratings = np.load(args.data_dir / "ratings.npy")
    part_ids = np.load(args.data_dir / "part_ids.npy")

    alphas = np.array([0.4, 0.9, 0.9, 0.4], dtype=np.float32)[ratings]
    targets = (alphas * probs_to_score_np(teacher_probs) + (1.0 - alphas) * RATING_WEIGHTS_NP[ratings]).astype(np.float32)

    test_mask = np.isin(part_ids, [0, 50])
    val_mask = np.isin(part_ids, [100, 150])
    train_idx = np.flatnonzero(~(val_mask | test_mask))
    val_idx = np.flatnonzero(val_mask)
    test_idx = np.flatnonzero(test_mask)

    model = timm.create_model(args.arch, pretrained=True, num_classes=1)
    # Preserve spatial resolution on 64x64 input by changing stem stride 2 -> 1
    if hasattr(model, "conv_stem") and isinstance(model.conv_stem, nn.Conv2d):
        model.conv_stem.stride = (1, 1)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[probe] {args.arch} (pretrained, stem stride=1): {n_params:,} params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_macro = math.inf
    best_state = None
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        ep_idx = _make_balanced_indices(train_idx, ratings, rng)
        loss_sum = 0.0
        for start in range(0, len(ep_idx), args.batch_size):
            idx = ep_idx[start : start + args.batch_size]
            x = _prep_rgb(torch.from_numpy(images[idx]).to(device, non_blocking=True), augment=True)
            y = torch.from_numpy(targets[idx]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(idx)
        sched.step()
        val_m, _ = evaluate(model, images, targets, ratings, val_idx, device)
        mark = ""
        if val_m["macro_mae"] < best_macro:
            best_macro = val_m["macro_mae"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            mark = " *"
        print(
            f"[ep {ep:02d}/{args.epochs:02d}] loss={loss_sum/len(ep_idx):.4f} "
            f"val_mae={val_m['mae']:.4f} macro_mae={val_m['macro_mae']:.4f} "
            f"within0.2={val_m['within_0.2']*100:.1f}% ({time.perf_counter()-t0:.1f}s){mark}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_m, test_preds = evaluate(model, images, targets, ratings, test_idx, device)
    r_test = ratings[test_idx]
    g_m = r_test == 0
    e_m = r_test == 3
    g_fp = int((test_preds[g_m] > 0.5).sum())
    e_fn = int((test_preds[e_m] < 0.5).sum())
    g_sev = int((test_preds[g_m] > 0.7).sum())
    e_sev = int((test_preds[e_m] < 0.3).sum())

    print("\n=== 64x64 UPPER BOUND (Test Set: 14,804 images) ===", flush=True)
    print(
        f"  MAE={test_m['mae']:.4f}, Macro MAE={test_m['macro_mae']:.4f}, "
        f"within0.2={test_m['within_0.2']*100:.1f}%, hard_mae={test_m['hard_mae']:.4f}",
        flush=True,
    )
    print(
        f"  Class means: g={test_m['mean_g']:.3f}, s={test_m['mean_s']:.3f}, "
        f"q={test_m['mean_q']:.3f}, e={test_m['mean_e']:.3f}",
        flush=True,
    )
    print(f"  g > 0.5 : {g_fp:4d} / {g_m.sum():,} ({g_fp/g_m.sum()*100:5.2f}%)  [g > 0.7: {g_sev:3d} ({g_sev/g_m.sum()*100:.2f}%)]", flush=True)
    print(f"  e < 0.5 : {e_fn:4d} / {e_m.sum():,} ({e_fn/e_m.sum()*100:5.2f}%)  [e < 0.3: {e_sev:3d} ({e_sev/e_m.sum()*100:.2f}%)]", flush=True)
    print(
        f"  Total (g>0.5 or e<0.5): {g_fp+e_fn:,} / {g_m.sum()+e_m.sum():,} "
        f"({(g_fp+e_fn)/(g_m.sum()+e_m.sum())*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
