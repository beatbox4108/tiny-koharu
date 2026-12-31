"""Train a Y-only (1-channel luminance) TinyKoharuV2 model on grayscaled color illustrations
and compare it against the 3-channel YCbCr model on:
  1. Color Test Set (14,804 images, grayscaled for Y-only)
  2. Real Monochrome/Greyscale Test Set (excluded from training)
  3. Real Manga/Comic subset within Monochrome Test Set
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tiny_koharu.export.quantize_v2 import load_tkh2_into_model
from tiny_koharu.models.tiny_cnn_v2 import TinyKoharuV2, V2_PRESETS
from tiny_koharu.train.distill import _augment_ycbcr, _make_balanced_indices
from tiny_koharu.utils import IDX_TO_RATING, RATING_WEIGHTS_NP, probs_to_score_np, rgb_uint8_to_ycbcr_torch


def roc_auc(scores: np.ndarray, y_bin: np.ndarray) -> float:
    n_pos = int(y_bin.sum())
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[y_bin == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def eval_model(
    model: TinyKoharuV2,
    images: np.ndarray,
    targets: np.ndarray,
    ratings: np.ndarray,
    indices: np.ndarray,
    y_only: bool,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    preds = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), 512):
        idx = indices[start : start + 512]
        x = rgb_uint8_to_ycbcr_torch(torch.from_numpy(images[idx]).to(device, non_blocking=True))
        if y_only:
            x = x[:, 0:1]
        preds[start : start + len(idx)] = torch.sigmoid(model(x)).cpu().numpy()

    t_val = targets[indices]
    r_val = ratings[indices]
    abs_err = np.abs(preds - t_val)
    g_m = r_val == 0
    e_m = r_val == 3
    ge_m = g_m | e_m
    auc_ge = roc_auc(preds[ge_m], (r_val[ge_m] == 3).astype(np.int32))
    auc_nsfw = roc_auc(preds, (r_val >= 2).astype(np.int32))

    res = {
        "n": int(len(indices)),
        "mae": float(abs_err.mean()),
        "macro_mae": float(np.mean([abs_err[r_val == c].mean() for c in range(4) if (r_val == c).any()])),
        "within_0.2": float(np.mean(abs_err <= 0.2)),
        "auc_ge": auc_ge,
        "auc_nsfw": auc_nsfw,
        "g_gt_0.5_pct": float((preds[g_m] > 0.5).mean() * 100.0) if g_m.any() else float("nan"),
        "e_lt_0.5_pct": float((preds[e_m] < 0.5).mean() * 100.0) if e_m.any() else float("nan"),
    }
    for c, name in enumerate(IDX_TO_RATING):
        if (r_val == c).any():
            res[f"mean_{name}"] = float(preds[r_val == c].mean())
    return res


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")

    data_dir = Path(r"W:\tiny-koharu-data\merged")
    mono_dir = Path(r"W:\tiny-koharu-data\mono_test")
    out_dir = Path(r"f:\Programs\tiny-koharu\runs\128_yonly_v2_int8_2kb")
    out_dir.mkdir(parents=True, exist_ok=True)

    images = np.load(data_dir / "images_128.npy")
    teacher_probs = np.load(data_dir / "teacher_probs.npy").astype(np.float32)
    ratings = np.load(data_dir / "ratings.npy")
    part_ids = np.load(data_dir / "part_ids.npy")

    alphas = np.array([0.4, 0.9, 0.9, 0.4], dtype=np.float32)[ratings]
    targets = (alphas * probs_to_score_np(teacher_probs) + (1.0 - alphas) * RATING_WEIGHTS_NP[ratings]).astype(np.float32)

    test_mask = np.isin(part_ids, [0, 50])
    val_mask = np.isin(part_ids, [100, 150])
    train_idx = np.flatnonzero(~(val_mask | test_mask))
    val_idx = np.flatnonzero(val_mask)
    test_idx = np.flatnonzero(test_mask)

    preset = V2_PRESETS["v2_int8_2kb"]
    model = TinyKoharuV2(preset=preset, use_bn=True, in_channels=1).to(device)
    print(f"[y-only] Training 1-channel Y-only {preset.name} on grayscaled color art...", flush=True)

    def run_stage(stage: str, epochs: int, lr: float) -> None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_macro = math.inf
        best_path = out_dir / f"best_{stage}.pt"
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            ep_idx = _make_balanced_indices(train_idx, ratings, rng)
            loss_sum = 0.0
            for start in range(0, len(ep_idx), 256):
                idx = ep_idx[start : start + 256]
                x = rgb_uint8_to_ycbcr_torch(torch.from_numpy(images[idx]).to(device, non_blocking=True))
                x = _augment_ycbcr(x)[:, 0:1]  # Y channel only!
                y = torch.from_numpy(targets[idx]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x), y)
                loss.backward()
                opt.step()
                loss_sum += float(loss.item()) * len(idx)
            sched.step()
            vm = eval_model(model, images, targets, ratings, val_idx, y_only=True, device=device)
            mark = ""
            if vm["macro_mae"] < best_macro:
                best_macro = vm["macro_mae"]
                torch.save(model.state_dict(), best_path)
                mark = " *"
            if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
                print(
                    f"[{stage} {ep:02d}/{epochs:02d}] loss={loss_sum/len(ep_idx):.4f} "
                    f"val_mae={vm['mae']:.4f} macro={vm['macro_mae']:.4f} "
                    f"auc_ge={vm['auc_ge']:.4f} ({time.perf_counter()-t0:.1f}s){mark}",
                    flush=True,
                )
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    run_stage("fp32", epochs=40, lr=3e-3)
    model.enable_qat()
    run_stage("qat", epochs=10, lr=3e-4)
    torch.save(model.state_dict(), out_dir / "yonly_qat.pt")

    # Load existing 3ch color model for direct comparison
    m_3ch = load_tkh2_into_model(Path(r"f:\Programs\tiny-koharu\runs\128_v2_int8_2kb\v2_int8_2kb.tkh2")).to(device)

    # Load real monochrome/manga test set
    mono_imgs = np.load(mono_dir / "images_128.npy")
    mono_probs = np.load(mono_dir / "teacher_probs.npy").astype(np.float32)
    mono_ratings = np.load(mono_dir / "ratings.npy")
    mono_is_manga = np.load(mono_dir / "is_manga.npy")
    mono_alphas = np.array([0.4, 0.9, 0.9, 0.4], dtype=np.float32)[mono_ratings]
    mono_targets = (mono_alphas * probs_to_score_np(mono_probs) + (1.0 - mono_alphas) * RATING_WEIGHTS_NP[mono_ratings]).astype(np.float32)

    all_mono_idx = np.arange(len(mono_imgs))
    manga_only_idx = np.flatnonzero(mono_is_manga)

    results = {
        "color_test_3ch": eval_model(m_3ch, images, targets, ratings, test_idx, y_only=False, device=device),
        "color_test_yonly": eval_model(model, images, targets, ratings, test_idx, y_only=True, device=device),
        "mono_all_3ch": eval_model(m_3ch, mono_imgs, mono_targets, mono_ratings, all_mono_idx, y_only=False, device=device),
        "mono_all_yonly": eval_model(model, mono_imgs, mono_targets, mono_ratings, all_mono_idx, y_only=True, device=device),
        "manga_only_3ch": eval_model(m_3ch, mono_imgs, mono_targets, mono_ratings, manga_only_idx, y_only=False, device=device),
        "manga_only_yonly": eval_model(model, mono_imgs, mono_targets, mono_ratings, manga_only_idx, y_only=True, device=device),
    }

    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n================ COMPARISON SUMMARY ================", flush=True)
    for k, v in results.items():
        print(
            f"{k:20s} (N={v['n']:5d}): MAE={v['mae']:.4f} | Macro={v['macro_mae']:.4f} | "
            f"AUC(g/e)={v['auc_ge']:.4f} | AUC(NSFW)={v['auc_nsfw']:.4f} | "
            f"g>0.5={v['g_gt_0.5_pct']:5.1f}% | e<0.5={v['e_lt_0.5_pct']:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
