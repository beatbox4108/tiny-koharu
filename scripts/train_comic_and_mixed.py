"""Train two new 2KB models and compare against the existing color-only 3ch model:
  1. comic_yonly_2kb (1ch Y-only, 1,893 bytes): fine-tuned from Y-only color-art pretrain on real mono/manga
  2. mixed_3ch_2kb   (3ch YCbCr, 2,037 bytes): trained on Color (118k) + Real Mono/Manga (10k) + 10% random grayscale
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tiny_koharu.export.quantize_v2 import export_tkh2, load_tkh2_into_model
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
def eval_model(model, images, targets, ratings, indices, y_only: bool, device: torch.device) -> dict[str, float]:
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
    res = {
        "n": int(len(indices)),
        "mae": float(abs_err.mean()),
        "macro_mae": float(np.mean([abs_err[r_val == c].mean() for c in range(4) if (r_val == c).any()])),
        "within_0.2": float(np.mean(abs_err <= 0.2)),
        "auc_ge": roc_auc(preds[ge_m], (r_val[ge_m] == 3).astype(np.int32)),
        "auc_nsfw": roc_auc(preds, (r_val >= 2).astype(np.int32)),
        "g_gt_0.5_pct": float((preds[g_m] > 0.5).mean() * 100.0) if g_m.any() else float("nan"),
        "e_lt_0.5_pct": float((preds[e_m] < 0.5).mean() * 100.0) if e_m.any() else float("nan"),
    }
    for c, name in enumerate(IDX_TO_RATING):
        if (r_val == c).any():
            res[f"mean_{name}"] = float(preds[r_val == c].mean())
    return res


def _compute_targets(probs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
    alphas = np.array([0.4, 0.9, 0.9, 0.4], dtype=np.float32)[ratings]
    return (alphas * probs_to_score_np(probs.astype(np.float32)) + (1.0 - alphas) * RATING_WEIGHTS_NP[ratings]).astype(np.float32)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")

    color_dir = Path(r"W:\tiny-koharu-data\merged")
    mono_tv_dir = Path(r"W:\tiny-koharu-data\mono_trainval")
    mono_test_dir = Path(r"W:\tiny-koharu-data\mono_test")

    # Load color dataset
    c_imgs = np.load(color_dir / "images_128.npy")
    c_probs = np.load(color_dir / "teacher_probs.npy")
    c_ratings = np.load(color_dir / "ratings.npy")
    c_parts = np.load(color_dir / "part_ids.npy")
    c_targets = _compute_targets(c_probs, c_ratings)

    c_test_mask = np.isin(c_parts, [0, 50])
    c_val_mask = np.isin(c_parts, [100, 150])
    c_train_idx = np.flatnonzero(~(c_val_mask | c_test_mask))
    c_val_idx = np.flatnonzero(c_val_mask)
    c_test_idx = np.flatnonzero(c_test_mask)

    # Load mono train+val (parts 100..950) -> split val=100,150, train=200..950
    m_imgs = np.load(mono_tv_dir / "images_128.npy")
    m_probs = np.load(mono_tv_dir / "teacher_probs.npy")
    m_ratings = np.load(mono_tv_dir / "ratings.npy")
    m_parts = np.load(mono_tv_dir / "part_ids.npy")
    m_targets = _compute_targets(m_probs, m_ratings)

    m_val_mask = np.isin(m_parts, [100, 150])
    m_train_idx = np.flatnonzero(~m_val_mask)
    m_val_idx = np.flatnonzero(m_val_mask)
    print(f"[mono split] train={len(m_train_idx):,}, val={len(m_val_idx):,}", flush=True)

    # Load mono test (parts 0, 50)
    mt_imgs = np.load(mono_test_dir / "images_128.npy")
    mt_probs = np.load(mono_test_dir / "teacher_probs.npy")
    mt_ratings = np.load(mono_test_dir / "ratings.npy")
    mt_is_manga = np.load(mono_test_dir / "is_manga.npy")
    mt_targets = _compute_targets(mt_probs, mt_ratings)
    mt_all_idx = np.arange(len(mt_imgs))
    mt_manga_idx = np.flatnonzero(mt_is_manga)

    preset = V2_PRESETS["v2_int8_2kb"]

    # =====================================================================
    # 1. Comic-Specialized 1ch Y-only 2KB Model (Fine-tuned from Y-only pretrain)
    # =====================================================================
    print("\n================ 1. comic_yonly_2kb (1ch) ================", flush=True)
    comic_dir = Path(r"f:\Programs\tiny-koharu\runs\128_comic_yonly_2kb")
    comic_dir.mkdir(parents=True, exist_ok=True)

    m_comic = TinyKoharuV2(preset=preset, use_bn=True, in_channels=1).to(device)
    pretrain_pt = Path(r"f:\Programs\tiny-koharu\runs\128_yonly_v2_int8_2kb\best_fp32.pt")
    if pretrain_pt.exists():
        m_comic.load_state_dict(torch.load(pretrain_pt, map_location=device, weights_only=True))
        print(f"[comic] Initialized from {pretrain_pt}", flush=True)

    def train_comic_stage(stage: str, epochs: int, lr: float) -> None:
        opt = torch.optim.AdamW(m_comic.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_macro = math.inf
        best_path = comic_dir / f"best_{stage}.pt"
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            m_comic.train()
            # Balanced 1:1:1:1 over real mono/manga train set (~16k samples/epoch for smooth convergence)
            ep_idx = _make_balanced_indices(m_train_idx, m_ratings, rng, samples_per_epoch=16000)
            loss_sum = 0.0
            for start in range(0, len(ep_idx), 128):
                idx = ep_idx[start : start + 128]
                x = rgb_uint8_to_ycbcr_torch(torch.from_numpy(m_imgs[idx]).to(device, non_blocking=True))
                x = _augment_ycbcr(x)[:, 0:1]
                y = torch.from_numpy(m_targets[idx]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(m_comic(x), y)
                loss.backward()
                opt.step()
                loss_sum += float(loss.item()) * len(idx)
            sched.step()
            vm = eval_model(m_comic, m_imgs, m_targets, m_ratings, m_val_idx, y_only=True, device=device)
            mark = ""
            if vm["macro_mae"] < best_macro:
                best_macro = vm["macro_mae"]
                torch.save(m_comic.state_dict(), best_path)
                mark = " *"
            if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
                print(
                    f"[comic-{stage} {ep:02d}/{epochs:02d}] loss={loss_sum/len(ep_idx):.4f} "
                    f"mono_val_mae={vm['mae']:.4f} macro={vm['macro_mae']:.4f} "
                    f"auc_ge={vm['auc_ge']:.4f} ({time.perf_counter()-t0:.1f}s){mark}",
                    flush=True,
                )
        m_comic.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    train_comic_stage("fp32", epochs=35, lr=1.5e-3)
    m_comic.enable_qat()
    train_comic_stage("qat", epochs=12, lr=2e-4)
    comic_tkh = comic_dir / "comic_yonly_2kb.tkh2"
    comic_bytes = export_tkh2(m_comic, comic_tkh, max_bytes=2048)
    print(f"[export] {comic_tkh} ({comic_bytes:,} bytes)", flush=True)
    m_comic_dec = load_tkh2_into_model(comic_tkh).to(device)

    # =====================================================================
    # 2. Mixed Color + Real Mono/Manga 3ch 2KB Model (2,037 bytes)
    # =====================================================================
    print("\n================ 2. mixed_3ch_2kb (3ch Color+Mono) ================", flush=True)
    mixed_dir = Path(r"f:\Programs\tiny-koharu\runs\128_mixed_v2_int8_2kb")
    mixed_dir.mkdir(parents=True, exist_ok=True)

    # Concatenate color train + real mono train in RAM
    mix_imgs = np.concatenate([c_imgs[c_train_idx], m_imgs[m_train_idx]], axis=0)
    mix_targets = np.concatenate([c_targets[c_train_idx], m_targets[m_train_idx]], axis=0)
    mix_ratings = np.concatenate([c_ratings[c_train_idx], m_ratings[m_train_idx]], axis=0)
    mix_is_mono = np.concatenate([
        np.zeros(len(c_train_idx), dtype=bool),
        np.ones(len(m_train_idx), dtype=bool),
    ])
    mix_color_idx = np.flatnonzero(~mix_is_mono)
    mix_mono_idx = np.flatnonzero(mix_is_mono)
    print(f"[mixed] train color={len(mix_color_idx):,}, real_mono={len(mix_mono_idx):,}", flush=True)

    m_mixed = TinyKoharuV2(preset=preset, use_bn=True, in_channels=3).to(device)

    def train_mixed_stage(stage: str, epochs: int, lr: float) -> None:
        opt = torch.optim.AdamW(m_mixed.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_score = math.inf
        best_path = mixed_dir / f"best_{stage}.pt"
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            m_mixed.train()
            # 80% balanced color + 20% balanced real mono/manga per epoch
            idx_c = _make_balanced_indices(mix_color_idx, mix_ratings, rng, samples_per_epoch=100000)
            idx_m = _make_balanced_indices(mix_mono_idx, mix_ratings, rng, samples_per_epoch=24000)
            ep_idx = np.concatenate([idx_c, idx_m], axis=0)
            rng.shuffle(ep_idx)

            loss_sum = 0.0
            for start in range(0, len(ep_idx), 256):
                idx = ep_idx[start : start + 256]
                x = rgb_uint8_to_ycbcr_torch(torch.from_numpy(mix_imgs[idx]).to(device, non_blocking=True))
                x = _augment_ycbcr(x)
                # 10% random chroma dropout (Cb=Cr=0) to further reinforce luminance features
                drop_mask = torch.rand(x.shape[0], device=device) < 0.10
                if drop_mask.any():
                    x[drop_mask, 1:] = 0.0
                y = torch.from_numpy(mix_targets[idx]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(m_mixed(x), y)
                loss.backward()
                opt.step()
                loss_sum += float(loss.item()) * len(idx)
            sched.step()

            vc = eval_model(m_mixed, c_imgs, c_targets, c_ratings, c_val_idx, y_only=False, device=device)
            vm = eval_model(m_mixed, m_imgs, m_targets, m_ratings, m_val_idx, y_only=False, device=device)
            combined = 0.7 * vc["macro_mae"] + 0.3 * vm["macro_mae"]
            mark = ""
            if combined < best_score:
                best_score = combined
                torch.save(m_mixed.state_dict(), best_path)
                mark = " *"
            if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
                print(
                    f"[mixed-{stage} {ep:02d}/{epochs:02d}] loss={loss_sum/len(ep_idx):.4f} "
                    f"c_mae={vc['mae']:.4f} c_auc={vc['auc_ge']:.4f} | "
                    f"m_mae={vm['mae']:.4f} m_auc={vm['auc_ge']:.4f} ({time.perf_counter()-t0:.1f}s){mark}",
                    flush=True,
                )
        m_mixed.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    train_mixed_stage("fp32", epochs=45, lr=3e-3)
    m_mixed.enable_qat()
    train_mixed_stage("qat", epochs=12, lr=3e-4)
    mixed_tkh = mixed_dir / "mixed_3ch_2kb.tkh2"
    mixed_bytes = export_tkh2(m_mixed, mixed_tkh, max_bytes=2048)
    print(f"[export] {mixed_tkh} ({mixed_bytes:,} bytes)", flush=True)
    m_mixed_dec = load_tkh2_into_model(mixed_tkh).to(device)

    # =====================================================================
    # 3. Full 3-Model x 3-TestSet Comparison
    # =====================================================================
    m_orig = load_tkh2_into_model(Path(r"f:\Programs\tiny-koharu\runs\128_v2_int8_2kb\v2_int8_2kb.tkh2")).to(device)

    models = [
        ("orig_color_3ch (2037B)", m_orig, False),
        ("mixed_3ch_2kb  (2037B)", m_mixed_dec, False),
        ("comic_yonly_2kb(1893B)", m_comic_dec, True),
    ]
    report = {"comic_bytes": comic_bytes, "mixed_bytes": mixed_bytes, "results": {}}
    print("\n================ FINAL 3-MODEL COMPARISON ================", flush=True)
    for label, mod, y_only in models:
        r_color = eval_model(mod, c_imgs, c_targets, c_ratings, c_test_idx, y_only=y_only, device=device)
        r_mono = eval_model(mod, mt_imgs, mt_targets, mt_ratings, mt_all_idx, y_only=y_only, device=device)
        r_manga = eval_model(mod, mt_imgs, mt_targets, mt_ratings, mt_manga_idx, y_only=y_only, device=device)
        report["results"][label] = {"color": r_color, "mono_all": r_mono, "manga_only": r_manga}
        print(f"\n--- {label} ---", flush=True)
        for sname, r in [("Color Test (14804)", r_color), ("Mono All   ( 1177)", r_mono), ("Manga Only (  604)", r_manga)]:
            print(
                f"  {sname}: MAE={r['mae']:.4f} | Macro={r['macro_mae']:.4f} | "
                f"AUC(g/e)={r['auc_ge']:.4f} | AUC(NSFW)={r['auc_nsfw']:.4f} | "
                f"g>0.5={r['g_gt_0.5_pct']:5.1f}% | e<0.5={r['e_lt_0.5_pct']:5.1f}%",
                flush=True,
            )

    (mixed_dir / "comparison_3models.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
