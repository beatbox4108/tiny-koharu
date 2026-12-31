"""Train color-only 3ch, mixed 3ch, and comic-only 1ch 2KB models on the full 60-part dataset
(~450k color + ~36k monochrome/manga images loaded directly into 64GB RAM) and compare on the
exact same held-out Test sets (parts 0 & 50: 14,804 color, 1,177 mono, 604 manga).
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


def _compute_targets(probs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
    alphas = np.array([0.4, 0.9, 0.9, 0.4], dtype=np.float32)[ratings]
    return (alphas * probs_to_score_np(probs.astype(np.float32)) + (1.0 - alphas) * RATING_WEIGHTS_NP[ratings]).astype(np.float32)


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
        "e_lt_0.2_pct": float((preds[e_m] < 0.2).mean() * 100.0) if e_m.any() else float("nan"),
    }
    return res


def load_extra40_parts(extra_parts_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load all extra40 per-part 128px files and return (imgs, targets, ratings, is_mono)."""
    img_files = sorted(extra_parts_dir.glob("*_images128.npy"))
    if not img_files:
        raise RuntimeError(f"No *_images128.npy found in {extra_parts_dir}")

    counts = []
    for p in img_files:
        arr = np.load(p, mmap_mode="r")
        counts.append(arr.shape[0])
    total = sum(counts)
    print(f"[extra40] Loading {len(img_files)} parts ({total:,} images = {total*128*128*3/(1024**3):.2f} GB) into RAM...", flush=True)

    imgs = np.empty((total, 128, 128, 3), dtype=np.uint8)
    probs_l, rat_l, mono_l = [], [], []
    off = 0
    for p, cnt in zip(img_files, counts):
        prefix = p.name.replace("_images128.npy", "")
        imgs[off : off + cnt] = np.load(p)
        with np.load(extra_parts_dir / f"{prefix}_meta.npz") as m:
            probs_l.append(m["teacher_probs"])
            rat_l.append(m["ratings"])
            mono_l.append(m["is_mono"])
        off += cnt

    probs = np.concatenate(probs_l, axis=0)
    ratings = np.concatenate(rat_l, axis=0).astype(np.uint8)
    is_mono = np.concatenate(mono_l, axis=0).astype(bool)
    targets = _compute_targets(probs, ratings)
    return imgs, targets, ratings, is_mono


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")

    base_dir = Path(r"W:\tiny-koharu-data")
    # 1. Load existing 20-part color dataset (split train / val=[100,150] / test=[0,50])
    c20_imgs = np.load(base_dir / "merged" / "images_128.npy")
    c20_probs = np.load(base_dir / "merged" / "teacher_probs.npy")
    c20_ratings = np.load(base_dir / "merged" / "ratings.npy")
    c20_parts = np.load(base_dir / "merged" / "part_ids.npy")
    c20_targets = _compute_targets(c20_probs, c20_ratings)

    c_test_idx = np.flatnonzero(np.isin(c20_parts, [0, 50]))
    c_val_idx = np.flatnonzero(np.isin(c20_parts, [100, 150]))
    c20_train_idx = np.flatnonzero(~np.isin(c20_parts, [0, 50, 100, 150]))

    # Keep Val & Test arrays separately so we can free full c20_imgs after concatenating train
    val_c_imgs, val_c_targets, val_c_ratings = c20_imgs[c_val_idx], c20_targets[c_val_idx], c20_ratings[c_val_idx]
    test_c_imgs, test_c_targets, test_c_ratings = c20_imgs[c_test_idx], c20_targets[c_test_idx], c20_ratings[c_test_idx]

    # 2. Load existing 18-part mono train/val + 2-part mono test
    m18_imgs = np.load(base_dir / "mono_trainval" / "images_128.npy")
    m18_probs = np.load(base_dir / "mono_trainval" / "teacher_probs.npy")
    m18_ratings = np.load(base_dir / "mono_trainval" / "ratings.npy")
    m18_parts = np.load(base_dir / "mono_trainval" / "part_ids.npy")
    m18_targets = _compute_targets(m18_probs, m18_ratings)

    m_val_mask = np.isin(m18_parts, [100, 150])
    val_m_imgs, val_m_targets, val_m_ratings = m18_imgs[m_val_mask], m18_targets[m_val_mask], m18_ratings[m_val_mask]
    m18_train_mask = ~m_val_mask

    mt_imgs = np.load(base_dir / "mono_test" / "images_128.npy")
    mt_probs = np.load(base_dir / "mono_test" / "teacher_probs.npy")
    mt_ratings = np.load(base_dir / "mono_test" / "ratings.npy")
    mt_is_manga = np.load(base_dir / "mono_test" / "is_manga.npy")
    mt_targets = _compute_targets(mt_probs, mt_ratings)

    # 3. Load extra 40 parts (all go into train!)
    ex_imgs, ex_targets, ex_ratings, ex_is_mono = load_extra40_parts(base_dir / "extra40" / "parts")

    # Assemble unified train pool in RAM (color + mono)
    train_imgs = np.concatenate([c20_imgs[c20_train_idx], m18_imgs[m18_train_mask], ex_imgs], axis=0)
    train_targets = np.concatenate([c20_targets[c20_train_idx], m18_targets[m18_train_mask], ex_targets], axis=0)
    train_ratings = np.concatenate([c20_ratings[c20_train_idx], m18_ratings[m18_train_mask], ex_ratings], axis=0)
    train_is_mono = np.concatenate([
        np.zeros(len(c20_train_idx), dtype=bool),
        np.ones(int(m18_train_mask.sum()), dtype=bool),
        ex_is_mono,
    ])
    del c20_imgs, m18_imgs, ex_imgs

    train_color_idx = np.flatnonzero(~train_is_mono)
    train_mono_idx = np.flatnonzero(train_is_mono)
    print(
        f"[60-part train pool] TOTAL={len(train_imgs):,} ({train_imgs.nbytes/(1024**3):.2f} GB) | "
        f"color={len(train_color_idx):,}, mono={len(train_mono_idx):,}",
        flush=True,
    )
    print(
        f"  mono class counts: { {IDX_TO_RATING[c]: int((train_ratings[train_mono_idx]==c).sum()) for c in range(4)} }",
        flush=True,
    )

    preset = V2_PRESETS["v2_int8_2kb"]
    out_root = Path(r"f:\Programs\tiny-koharu\runs\60parts")
    out_root.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Model 1: 60-part Color-Only 3ch 2KB (2,037 B)
    # =========================================================================
    print("\n================ 1. 60p_color_3ch_2kb ================", flush=True)
    m_color = TinyKoharuV2(preset=preset, use_bn=True, in_channels=3).to(device)
    def run_color(stage: str, epochs: int, lr: float):
        opt = torch.optim.AdamW(m_color.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best = math.inf
        bp = out_root / f"color_{stage}.pt"
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            m_color.train()
            ep_idx = _make_balanced_indices(train_color_idx, train_ratings, rng, samples_per_epoch=200000)
            for s in range(0, len(ep_idx), 256):
                b = ep_idx[s : s + 256]
                x = _augment_ycbcr(rgb_uint8_to_ycbcr_torch(torch.from_numpy(train_imgs[b]).to(device, non_blocking=True)))
                y = torch.from_numpy(train_targets[b]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(m_color(x), y).backward()
                opt.step()
            sched.step()
            vc = eval_model(m_color, val_c_imgs, val_c_targets, val_c_ratings, np.arange(len(val_c_imgs)), False, device)
            mark = ""
            if vc["macro_mae"] < best:
                best = vc["macro_mae"]
                torch.save(m_color.state_dict(), bp)
                mark = " *"
            if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
                print(f"[color-{stage} {ep:02d}/{epochs:02d}] mae={vc['mae']:.4f} macro={vc['macro_mae']:.4f} auc={vc['auc_ge']:.4f} ({time.perf_counter()-t0:.1f}s){mark}", flush=True)
        m_color.load_state_dict(torch.load(bp, map_location=device, weights_only=True))

    run_color("fp32", 35, 3e-3)
    m_color.enable_qat()
    run_color("qat", 10, 3e-4)
    p_color = out_root / "60p_color_3ch_2kb.tkh2"
    export_tkh2(m_color, p_color, max_bytes=2048)

    # =========================================================================
    # Model 2: 60-part Mixed Color + Mono 3ch 2KB (2,037 B)
    # =========================================================================
    print("\n================ 2. 60p_mixed_3ch_2kb ================", flush=True)
    m_mixed = TinyKoharuV2(preset=preset, use_bn=True, in_channels=3).to(device)
    def run_mixed(stage: str, epochs: int, lr: float):
        opt = torch.optim.AdamW(m_mixed.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best = math.inf
        bp = out_root / f"mixed_{stage}.pt"
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            m_mixed.train()
            idx_c = _make_balanced_indices(train_color_idx, train_ratings, rng, samples_per_epoch=160000)
            idx_m = _make_balanced_indices(train_mono_idx, train_ratings, rng, samples_per_epoch=40000)
            ep_idx = np.concatenate([idx_c, idx_m], axis=0)
            rng.shuffle(ep_idx)
            for s in range(0, len(ep_idx), 256):
                b = ep_idx[s : s + 256]
                x = _augment_ycbcr(rgb_uint8_to_ycbcr_torch(torch.from_numpy(train_imgs[b]).to(device, non_blocking=True)))
                dm = torch.rand(x.shape[0], device=device) < 0.10
                if dm.any():
                    x[dm, 1:] = 0.0
                y = torch.from_numpy(train_targets[b]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(m_mixed(x), y).backward()
                opt.step()
            sched.step()
            vc = eval_model(m_mixed, val_c_imgs, val_c_targets, val_c_ratings, np.arange(len(val_c_imgs)), False, device)
            vm = eval_model(m_mixed, val_m_imgs, val_m_targets, val_m_ratings, np.arange(len(val_m_imgs)), False, device)
            comb = 0.7 * vc["macro_mae"] + 0.3 * vm["macro_mae"]
            mark = ""
            if comb < best:
                best = comb
                torch.save(m_mixed.state_dict(), bp)
                mark = " *"
            if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
                print(f"[mixed-{stage} {ep:02d}/{epochs:02d}] c_mae={vc['mae']:.4f} c_auc={vc['auc_ge']:.4f} | m_mae={vm['mae']:.4f} m_auc={vm['auc_ge']:.4f} ({time.perf_counter()-t0:.1f}s){mark}", flush=True)
        m_mixed.load_state_dict(torch.load(bp, map_location=device, weights_only=True))

    run_mixed("fp32", 35, 3e-3)
    m_mixed.enable_qat()
    run_mixed("qat", 10, 3e-4)
    p_mixed = out_root / "60p_mixed_3ch_2kb.tkh2"
    export_tkh2(m_mixed, p_mixed, max_bytes=2048)

    # =========================================================================
    # Model 3: 60-part Comic-Specialized 1ch Y-only 2KB (1,893 B)
    # =========================================================================
    print("\n================ 3. 60p_comic_yonly_2kb ================", flush=True)
    m_comic = TinyKoharuV2(preset=preset, use_bn=True, in_channels=1).to(device)
    pretrain_pt = Path(r"f:\Programs\tiny-koharu\runs\128_yonly_v2_int8_2kb\best_fp32.pt")
    if pretrain_pt.exists():
        m_comic.load_state_dict(torch.load(pretrain_pt, map_location=device, weights_only=True))
    def run_comic(stage: str, epochs: int, lr: float):
        opt = torch.optim.AdamW(m_comic.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best = math.inf
        bp = out_root / f"comic_{stage}.pt"
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            m_comic.train()
            ep_idx = _make_balanced_indices(train_mono_idx, train_ratings, rng, samples_per_epoch=48000)
            for s in range(0, len(ep_idx), 128):
                b = ep_idx[s : s + 128]
                x = _augment_ycbcr(rgb_uint8_to_ycbcr_torch(torch.from_numpy(train_imgs[b]).to(device, non_blocking=True)))[:, 0:1]
                y = torch.from_numpy(train_targets[b]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(m_comic(x), y).backward()
                opt.step()
            sched.step()
            vm = eval_model(m_comic, val_m_imgs, val_m_targets, val_m_ratings, np.arange(len(val_m_imgs)), True, device)
            mark = ""
            if vm["macro_mae"] < best:
                best = vm["macro_mae"]
                torch.save(m_comic.state_dict(), bp)
                mark = " *"
            if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
                print(f"[comic-{stage} {ep:02d}/{epochs:02d}] m_mae={vm['mae']:.4f} macro={vm['macro_mae']:.4f} m_auc={vm['auc_ge']:.4f} ({time.perf_counter()-t0:.1f}s){mark}", flush=True)
        m_comic.load_state_dict(torch.load(bp, map_location=device, weights_only=True))

    run_comic("fp32", 35, 1.5e-3)
    m_comic.enable_qat()
    run_comic("qat", 12, 2e-4)
    p_comic = out_root / "60p_comic_yonly_2kb.tkh2"
    export_tkh2(m_comic, p_comic, max_bytes=2048)

    # =========================================================================
    # Final Evaluation on Identical Held-Out Test Sets (parts 0 & 50)
    # =========================================================================
    eval_list = [
        ("60p_color_3ch (2037B)", load_tkh2_into_model(p_color).to(device), False),
        ("60p_mixed_3ch (2037B)", load_tkh2_into_model(p_mixed).to(device), False),
        ("60p_comic_1ch (1893B)", load_tkh2_into_model(p_comic).to(device), True),
    ]
    report = {}
    print("\n================ 60-PART FINAL TEST COMPARISON ================", flush=True)
    for label, mod, y_only in eval_list:
        rc = eval_model(mod, test_c_imgs, test_c_targets, test_c_ratings, np.arange(len(test_c_imgs)), y_only, device)
        rm = eval_model(mod, mt_imgs, mt_targets, mt_ratings, np.arange(len(mt_imgs)), y_only, device)
        rmg = eval_model(mod, mt_imgs, mt_targets, mt_ratings, np.flatnonzero(mt_is_manga), y_only, device)
        report[label] = {"color": rc, "mono_all": rm, "manga_only": rmg}
        print(f"\n--- {label} ---", flush=True)
        for sname, r in [("Color Test (14804)", rc), ("Mono All   ( 1177)", rm), ("Manga Only (  604)", rmg)]:
            print(
                f"  {sname}: MAE={r['mae']:.4f} | Macro={r['macro_mae']:.4f} | "
                f"AUC(g/e)={r['auc_ge']:.4f} | AUC(NSFW)={r['auc_nsfw']:.4f} | "
                f"g>0.5={r['g_gt_0.5_pct']:5.1f}% | e<0.5={r['e_lt_0.5_pct']:5.1f}% | e<0.2={r['e_lt_0.2_pct']:4.1f}%",
                flush=True,
            )

    (out_root / "comparison_60parts.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
