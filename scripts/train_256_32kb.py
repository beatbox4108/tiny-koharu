"""Progressive-resolution fine-tuning of scale_32kb (29.4 KB) on 256x256 images.

Initializes from the 60-part 128x128 pretrained weights (runs/scaling/scale_32kb_fp32.pt)
and fine-tunes on 20-part 256x256 color + mono data (~29.3 GB in 64GB RAM), then QAT + export .tkh2.
Evaluates on the exact same held-out Test sets (parts 0 & 50) at 256x256.
"""

from __future__ import annotations

import argparse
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
def eval_model(model, images, targets, ratings, indices, device: torch.device, use_amp: bool = True) -> dict[str, float]:
    model.eval()
    n = len(indices)
    preds = np.empty(n, dtype=np.float32)
    for start in range(0, n, 128):
        idx = indices[start : start + 128]
        x = rgb_uint8_to_ycbcr_torch(torch.from_numpy(images[idx]).to(device, non_blocking=True))
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
        else:
            out = model(x)
        preds[start : start + len(idx)] = torch.sigmoid(out.float()).cpu().numpy()

    t_val = targets[indices]
    r_val = ratings[indices]
    abs_err = np.abs(preds - t_val)
    g_m = r_val == 0
    e_m = r_val == 3
    ge_m = g_m | e_m
    return {
        "n": int(n),
        "mae": float(abs_err.mean()),
        "macro_mae": float(np.mean([abs_err[r_val == c].mean() for c in range(4) if (r_val == c).any()])),
        "within_0.2": float(np.mean(abs_err <= 0.2)),
        "auc_ge": roc_auc(preds[ge_m], (r_val[ge_m] == 3).astype(np.int32)),
        "auc_nsfw": roc_auc(preds, (r_val >= 2).astype(np.int32)),
        "g_gt_0.5_pct": float((preds[g_m] > 0.5).mean() * 100.0) if g_m.any() else float("nan"),
        "e_lt_0.5_pct": float((preds[e_m] < 0.5).mean() * 100.0) if e_m.any() else float("nan"),
        "e_lt_0.2_pct": float((preds[e_m] < 0.2).mean() * 100.0) if e_m.any() else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["scale_32kb", "scale_128kb"], default="scale_128kb")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--qat-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8e-4)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda")

    base = Path(r"W:\tiny-koharu-data")
    t0 = time.perf_counter()
    c_imgs = np.load(base / "merged" / "images_256.npy")
    c_probs = np.load(base / "merged" / "teacher_probs.npy")
    c_ratings = np.load(base / "merged" / "ratings.npy")
    c_parts = np.load(base / "merged" / "part_ids.npy")
    c_targets = _compute_targets(c_probs, c_ratings)

    m_imgs = np.load(base / "mono_trainval" / "images_256.npy")
    m_probs = np.load(base / "mono_trainval" / "teacher_probs.npy")
    m_ratings = np.load(base / "mono_trainval" / "ratings.npy")
    m_parts = np.load(base / "mono_trainval" / "part_ids.npy")
    m_targets = _compute_targets(m_probs, m_ratings)

    mt_imgs = np.load(base / "mono_test" / "images_256.npy")
    mt_probs = np.load(base / "mono_test" / "teacher_probs.npy")
    mt_ratings = np.load(base / "mono_test" / "ratings.npy")
    mt_is_manga = np.load(base / "mono_test" / "is_manga.npy")
    mt_targets = _compute_targets(mt_probs, mt_ratings)
    print(f"[load] Loaded 256px datasets into RAM in {time.perf_counter()-t0:.1f}s", flush=True)

    c_test_idx = np.flatnonzero(np.isin(c_parts, [0, 50]))
    c_val_idx = np.flatnonzero(np.isin(c_parts, [100, 150]))
    c_train_idx = np.flatnonzero(~np.isin(c_parts, [0, 50, 100, 150]))

    m_val_idx = np.flatnonzero(np.isin(m_parts, [100, 150]))
    m_train_idx = np.flatnonzero(~np.isin(m_parts, [100, 150]))

    preset_map = {
        "scale_32kb": V2Preset(name="scale_32kb_256", c0=32, c1=64, c2=96, pw_bits=8, bias_bits=8),
        "scale_128kb": V2Preset(name="scale_128kb_256", c0=64, c1=128, c2=224, pw_bits=8, bias_bits=8),
    }
    preset = preset_map[args.preset]
    model = TinyKoharuV2(preset=preset, use_bn=True, in_channels=3).to(device)

    init_pt = Path(r"f:\Programs\tiny-koharu\runs\scaling") / f"{args.preset}_fp32.pt"
    if init_pt.exists():
        model.load_state_dict(torch.load(init_pt, map_location=device, weights_only=True))
        print(f"[init] Warm-started from 60-part 128px checkpoint: {init_pt}", flush=True)

    out_dir = Path(r"f:\Programs\tiny-koharu\runs\scaling_256")
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_stage(stage: str, epochs: int, lr: float, use_amp: bool) -> None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best = math.inf
        bp = out_dir / f"{preset.name}_{stage}.pt"
        bs = args.batch_size
        for ep in range(1, epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            idx_c = _make_balanced_indices(c_train_idx, c_ratings, rng, samples_per_epoch=100000)
            idx_m = _make_balanced_indices(m_train_idx, m_ratings, rng, samples_per_epoch=24000)
            # Sample directly from c_imgs / m_imgs without duplicating 29GB array in RAM!
            # Encode source: >=0 -> c_imgs[i], <0 -> m_imgs[~i]
            enc = np.concatenate([idx_c, ~idx_m], axis=0)
            rng.shuffle(enc)

            for s in range(0, len(enc), bs):
                b = enc[s : s + bs]
                is_c = b >= 0
                batch_u8 = np.empty((len(b), 256, 256, 3), dtype=np.uint8)
                batch_y = np.empty((len(b),), dtype=np.float32)
                if is_c.any():
                    ci = b[is_c]
                    batch_u8[is_c] = c_imgs[ci]
                    batch_y[is_c] = c_targets[ci]
                if (~is_c).any():
                    mi = ~b[~is_c]
                    batch_u8[~is_c] = m_imgs[mi]
                    batch_y[~is_c] = m_targets[mi]

                x = _augment_ycbcr(rgb_uint8_to_ycbcr_torch(torch.from_numpy(batch_u8).to(device, non_blocking=True)))
                dm = torch.rand(x.shape[0], device=device) < 0.10
                if dm.any():
                    x[dm, 1:] = 0.0
                y = torch.from_numpy(batch_y).to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.binary_cross_entropy_with_logits(model(x), y)
                else:
                    loss = F.binary_cross_entropy_with_logits(model(x), y)
                loss.backward()
                opt.step()
            sched.step()

            vc = eval_model(model, c_imgs, c_targets, c_ratings, c_val_idx, device, use_amp=use_amp)
            vm = eval_model(model, m_imgs, m_targets, m_ratings, m_val_idx, device, use_amp=use_amp)
            comb = 0.7 * vc["macro_mae"] + 0.3 * vm["macro_mae"]
            mark = ""
            if comb < best:
                best = comb
                torch.save(model.state_dict(), bp)
                mark = " *"
            print(
                f"[256-{stage} {ep:02d}/{epochs:02d}] "
                f"c_mae={vc['mae']:.4f} c_auc={vc['auc_ge']:.4f} | "
                f"m_mae={vm['mae']:.4f} m_auc={vm['auc_ge']:.4f} ({time.perf_counter()-t_ep:.1f}s){mark}",
                flush=True,
            )
        model.load_state_dict(torch.load(bp, map_location=device, weights_only=True))

    # Progressive fine-tuning (lower LR since warm-started from 60-part 128px)
    run_stage("fp32", epochs=args.epochs, lr=args.lr, use_amp=True)
    model.enable_qat()
    run_stage("qat", epochs=args.qat_epochs, lr=args.lr * 0.15, use_amp=False)

    tkh_path = out_dir / f"{preset.name}.tkh2"
    sz = export_tkh2(model, tkh_path, max_bytes=None)
    dec = load_tkh2_into_model(tkh_path).to(device)

    rc = eval_model(dec, c_imgs, c_targets, c_ratings, c_test_idx, device, use_amp=False)
    rm = eval_model(dec, mt_imgs, mt_targets, mt_ratings, np.arange(len(mt_imgs)), device, use_amp=False)
    rmg = eval_model(dec, mt_imgs, mt_targets, mt_ratings, np.flatnonzero(mt_is_manga), device, use_amp=False)

    report = {"bytes": sz, "color": rc, "mono_all": rm, "manga_only": rmg}
    (out_dir / f"report_{preset.name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n================ TEST {preset.name} ({sz:,} B) ================\n"
        f"  Color (14804): MAE={rc['mae']:.4f} | Macro={rc['macro_mae']:.4f} | w0.2={rc['within_0.2']*100:.1f}% | AUC(g/e)={rc['auc_ge']:.4f} | AUC(NSFW)={rc['auc_nsfw']:.4f} | g>0.5={rc['g_gt_0.5_pct']:.1f}% | e<0.5={rc['e_lt_0.5_pct']:.1f}% | e<0.2={rc['e_lt_0.2_pct']:.1f}%\n"
        f"  Mono  ( 1177): MAE={rm['mae']:.4f} | Macro={rm['macro_mae']:.4f} | AUC(g/e)={rm['auc_ge']:.4f} | AUC(NSFW)={rm['auc_nsfw']:.4f} | g>0.5={rm['g_gt_0.5_pct']:.1f}% | e<0.5={rm['e_lt_0.5_pct']:.1f}%\n"
        f"  Manga (  604): MAE={rmg['mae']:.4f} | Macro={rmg['macro_mae']:.4f} | AUC(g/e)={rmg['auc_ge']:.4f} | AUC(NSFW)={rmg['auc_nsfw']:.4f} | g>0.5={rmg['g_gt_0.5_pct']:.1f}% | e<0.5={rmg['e_lt_0.5_pct']:.1f}% | e<0.2={rmg['e_lt_0.2_pct']:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
