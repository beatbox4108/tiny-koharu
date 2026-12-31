"""Scaling experiment on 60-part mixed dataset (448,090 train images):
  - 8kb   (c=16, 30, 42)  -> ~8.0 KB  (total Wasm ~11.5 KB, still <= 16 KB!)
  - 32kb  (c=32, 64, 96)  -> ~29.4 KB
  - 128kb (c=64, 128, 224)-> ~120.5 KB

Evaluates all models on the exact same held-out Test sets (parts 0 & 50: Color 14,804 / Mono 1,177 / Manga 604).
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
from tiny_koharu.models.tiny_cnn_v2 import TinyKoharuV2, V2Preset
from tiny_koharu.train.distill import _augment_ycbcr, _make_balanced_indices
from tiny_koharu.utils import RATING_WEIGHTS_NP, probs_to_score_np, rgb_uint8_to_ycbcr_torch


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
def eval_model(model, images, targets, ratings, device: torch.device, use_amp: bool = False) -> dict[str, float]:
    model.eval()
    n = len(images)
    preds = np.empty(n, dtype=np.float32)
    for start in range(0, n, 512):
        end = min(start + 512, n)
        x = rgb_uint8_to_ycbcr_torch(torch.from_numpy(images[start:end]).to(device, non_blocking=True))
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
        else:
            out = model(x)
        preds[start:end] = torch.sigmoid(out.float()).cpu().numpy()

    abs_err = np.abs(preds - targets)
    g_m = ratings == 0
    e_m = ratings == 3
    ge_m = g_m | e_m
    return {
        "n": int(n),
        "mae": float(abs_err.mean()),
        "macro_mae": float(np.mean([abs_err[ratings == c].mean() for c in range(4) if (ratings == c).any()])),
        "within_0.2": float(np.mean(abs_err <= 0.2)),
        "auc_ge": roc_auc(preds[ge_m], (ratings[ge_m] == 3).astype(np.int32)),
        "auc_nsfw": roc_auc(preds, (ratings >= 2).astype(np.int32)),
        "g_gt_0.5_pct": float((preds[g_m] > 0.5).mean() * 100.0) if g_m.any() else float("nan"),
        "e_lt_0.5_pct": float((preds[e_m] < 0.5).mean() * 100.0) if e_m.any() else float("nan"),
        "e_lt_0.2_pct": float((preds[e_m] < 0.2).mean() * 100.0) if e_m.any() else float("nan"),
    }


def load_extra40_parts(extra_parts_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    img_files = sorted(extra_parts_dir.glob("*_images128.npy"))
    counts = [np.load(p, mmap_mode="r").shape[0] for p in img_files]
    total = sum(counts)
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
    ratings = np.concatenate(rat_l, axis=0).astype(np.uint8)
    targets = _compute_targets(np.concatenate(probs_l, axis=0), ratings)
    is_mono = np.concatenate(mono_l, axis=0).astype(bool)
    return imgs, targets, ratings, is_mono


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")

    base_dir = Path(r"W:\tiny-koharu-data")
    c20_imgs = np.load(base_dir / "merged" / "images_128.npy")
    c20_probs = np.load(base_dir / "merged" / "teacher_probs.npy")
    c20_ratings = np.load(base_dir / "merged" / "ratings.npy")
    c20_parts = np.load(base_dir / "merged" / "part_ids.npy")
    c20_targets = _compute_targets(c20_probs, c20_ratings)

    c_test_idx = np.flatnonzero(np.isin(c20_parts, [0, 50]))
    c_val_idx = np.flatnonzero(np.isin(c20_parts, [100, 150]))
    c20_train_idx = np.flatnonzero(~np.isin(c20_parts, [0, 50, 100, 150]))

    val_c_imgs, val_c_targets, val_c_ratings = c20_imgs[c_val_idx], c20_targets[c_val_idx], c20_ratings[c_val_idx]
    test_c_imgs, test_c_targets, test_c_ratings = c20_imgs[c_test_idx], c20_targets[c_test_idx], c20_ratings[c_test_idx]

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

    ex_imgs, ex_targets, ex_ratings, ex_is_mono = load_extra40_parts(base_dir / "extra40" / "parts")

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
    print(f"[pool] TOTAL={len(train_imgs):,} (color={len(train_color_idx):,}, mono={len(train_mono_idx):,})", flush=True)

    presets = [
        V2Preset(name="scale_8kb",   c0=16, c1=30, c2=42,  pw_bits=8, bias_bits=8),
        V2Preset(name="scale_32kb",  c0=32, c1=64, c2=96,  pw_bits=8, bias_bits=8),
        V2Preset(name="scale_128kb", c0=64, c1=128, c2=224, pw_bits=8, bias_bits=8),
    ]

    out_root = Path(r"f:\Programs\tiny-koharu\runs\scaling")
    out_root.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    for preset in presets:
        print(f"\n================ {preset.name} (c={preset.c0},{preset.c1},{preset.c2}) ================", flush=True)
        model = TinyKoharuV2(preset=preset, use_bn=True, in_channels=3).to(device)
        bs = 256 if preset.c2 <= 96 else 128

        def run_stage(stage: str, epochs: int, lr: float, use_amp: bool) -> None:
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            best = math.inf
            bp = out_root / f"{preset.name}_{stage}.pt"
            for ep in range(1, epochs + 1):
                t0 = time.perf_counter()
                model.train()
                idx_c = _make_balanced_indices(train_color_idx, train_ratings, rng, samples_per_epoch=160000)
                idx_m = _make_balanced_indices(train_mono_idx, train_ratings, rng, samples_per_epoch=40000)
                ep_idx = np.concatenate([idx_c, idx_m], axis=0)
                rng.shuffle(ep_idx)
                for s in range(0, len(ep_idx), bs):
                    b = ep_idx[s : s + bs]
                    x = _augment_ycbcr(rgb_uint8_to_ycbcr_torch(torch.from_numpy(train_imgs[b]).to(device, non_blocking=True)))
                    dm = torch.rand(x.shape[0], device=device) < 0.10
                    if dm.any():
                        x[dm, 1:] = 0.0
                    y = torch.from_numpy(train_targets[b]).to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            loss = F.binary_cross_entropy_with_logits(model(x), y)
                    else:
                        loss = F.binary_cross_entropy_with_logits(model(x), y)
                    loss.backward()
                    opt.step()
                sched.step()
                vc = eval_model(model, val_c_imgs, val_c_targets, val_c_ratings, device, use_amp=use_amp)
                vm = eval_model(model, val_m_imgs, val_m_targets, val_m_ratings, device, use_amp=use_amp)
                comb = 0.7 * vc["macro_mae"] + 0.3 * vm["macro_mae"]
                mark = ""
                if comb < best:
                    best = comb
                    torch.save(model.state_dict(), bp)
                    mark = " *"
                if ep == 1 or ep % 5 == 0 or ep == epochs or mark:
                    print(
                        f"[{preset.name}-{stage} {ep:02d}/{epochs:02d}] "
                        f"c_mae={vc['mae']:.4f} c_auc={vc['auc_ge']:.4f} | "
                        f"m_mae={vm['mae']:.4f} m_auc={vm['auc_ge']:.4f} ({time.perf_counter()-t0:.1f}s){mark}",
                        flush=True,
                    )
            model.load_state_dict(torch.load(bp, map_location=device, weights_only=True))

        run_stage("fp32", epochs=30, lr=2.5e-3, use_amp=True)
        model.enable_qat()
        run_stage("qat", epochs=8, lr=2e-4, use_amp=False)

        tkh_path = out_root / f"{preset.name}.tkh2"
        sz = export_tkh2(model, tkh_path, max_bytes=None)
        dec = load_tkh2_into_model(tkh_path).to(device)

        rc = eval_model(dec, test_c_imgs, test_c_targets, test_c_ratings, device)
        rm = eval_model(dec, mt_imgs, mt_targets, mt_ratings, device)
        mg_m = mt_is_manga
        rmg = eval_model(dec, mt_imgs[mg_m], mt_targets[mg_m], mt_ratings[mg_m], device)

        report[preset.name] = {"bytes": sz, "color": rc, "mono_all": rm, "manga_only": rmg}
        print(
            f"[TEST {preset.name} ({sz:,} B)]\n"
            f"  Color (14804): MAE={rc['mae']:.4f} | Macro={rc['macro_mae']:.4f} | w0.2={rc['within_0.2']*100:.1f}% | AUC(g/e)={rc['auc_ge']:.4f} | AUC(NSFW)={rc['auc_nsfw']:.4f} | g>0.5={rc['g_gt_0.5_pct']:.1f}% | e<0.5={rc['e_lt_0.5_pct']:.1f}% | e<0.2={rc['e_lt_0.2_pct']:.1f}%\n"
            f"  Mono  ( 1177): MAE={rm['mae']:.4f} | Macro={rm['macro_mae']:.4f} | AUC(g/e)={rm['auc_ge']:.4f} | AUC(NSFW)={rm['auc_nsfw']:.4f} | g>0.5={rm['g_gt_0.5_pct']:.1f}% | e<0.5={rm['e_lt_0.5_pct']:.1f}%\n"
            f"  Manga (  604): MAE={rmg['mae']:.4f} | Macro={rmg['macro_mae']:.4f} | AUC(g/e)={rmg['auc_ge']:.4f} | AUC(NSFW)={rmg['auc_nsfw']:.4f} | g>0.5={rmg['g_gt_0.5_pct']:.1f}% | e<0.5={rmg['e_lt_0.5_pct']:.1f}% | e<0.2={rmg['e_lt_0.2_pct']:.1f}%",
            flush=True,
        )
        (out_root / "scaling_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
