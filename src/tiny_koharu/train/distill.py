"""RAM-resident knowledge distillation + QAT training loop for TinyKoharuNet."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tiny_koharu.export.quantize import export_tkh, load_tkh_into_model
from tiny_koharu.models.tiny_cnn import TinyKoharuNet, build_model
from tiny_koharu.utils import (
    IDX_TO_RATING,
    RATING_WEIGHTS_NP,
    hdd_read_priority,
    probs_to_score_np,
    rgb_uint8_to_ycbcr_torch,
)


@dataclass
class TrainConfig:
    data_dir: Path = Path(r"W:\tiny-koharu-data\merged")
    out_dir: Path = Path("runs/int4_2kb")
    preset: str = "int4_2kb"
    epochs: int = 30
    qat_epochs: int = 10
    batch_size: int = 512
    lr: float = 3e-3
    weight_decay: float = 1e-4
    # Per-class blend ratio of teacher soft score vs Danbooru hard label [g, s, q, e].
    # Lower alpha on g/e pulls extreme classes back toward 0.0/1.0 (countering teacher ls0.2 smoothing),
    # while keeping high teacher weight on ambiguous middle classes s/q.
    class_teacher_alphas: tuple[float, float, float, float] = (0.4, 0.9, 0.9, 0.4)
    val_parts: tuple[int, ...] | None = None
    test_parts: tuple[int, ...] | None = None
    seed: int = 42
    augment: bool = True
    device: str = "auto"


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _augment_ycbcr(x: torch.Tensor) -> torch.Tensor:
    """Fast GPU-side augmentation on (B, 3, 64, 64) YCbCr float32 tensors."""
    b, _, h, w = x.shape
    # Random horizontal flip per sample
    flip_mask = torch.rand(b, device=x.device) < 0.5
    if flip_mask.any():
        x = x.clone()
        x[flip_mask] = torch.flip(x[flip_mask], dims=[3])

    # Random mild crop & resize (batch-level crop size 87.5%..100% for speed)
    if torch.rand(1).item() < 0.5:
        min_crop = max(1, int(h * 7 // 8))
        crop = int(torch.randint(min_crop, h + 1, (1,)).item())
        if crop < h:
            top = int(torch.randint(0, h - crop + 1, (1,)).item())
            left = int(torch.randint(0, w - crop + 1, (1,)).item())
            x = F.interpolate(
                x[:, :, top : top + crop, left : left + crop],
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )

    # Mild luminance (Y channel) brightness & contrast jitter
    y_scale = 1.0 + (torch.rand((b, 1, 1), device=x.device) - 0.5) * 0.2
    y_shift = (torch.rand((b, 1, 1), device=x.device) - 0.5) * 0.16
    x = x.clone()
    x[:, 0] = (x[:, 0] * y_scale + y_shift).clamp(-1.0, 1.0)
    return x


def _make_balanced_indices(
    train_idx: np.ndarray,
    ratings: np.ndarray,
    rng: np.random.Generator,
    samples_per_epoch: int | None = None,
) -> np.ndarray:
    """Sample equal counts from each Danbooru rating class (g:s:q:e = 1:1:1:1)."""
    class_buckets = [train_idx[ratings[train_idx] == c] for c in range(4)]
    non_empty = [b for b in class_buckets if len(b) > 0]
    if not non_empty:
        raise RuntimeError("No training samples found.")

    if samples_per_epoch is None:
        per_class = max(len(train_idx) // len(non_empty), 1)
    else:
        per_class = max(samples_per_epoch // len(non_empty), 1)

    chosen = []
    for bucket in non_empty:
        replace = len(bucket) < per_class
        chosen.append(rng.choice(bucket, size=per_class, replace=replace))
    out = np.concatenate(chosen, axis=0)
    rng.shuffle(out)
    return out


@torch.no_grad()
def evaluate(
    model: TinyKoharuNet,
    images: np.ndarray,
    targets: np.ndarray,
    ratings: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    preds_all = np.empty(len(indices), dtype=np.float32)

    for start in range(0, len(indices), batch_size):
        idx_batch = indices[start : start + batch_size]
        x_u8 = torch.from_numpy(images[idx_batch]).to(device, non_blocking=True)
        x = rgb_uint8_to_ycbcr_torch(x_u8)
        logits = model(x)
        preds_all[start : start + len(idx_batch)] = torch.sigmoid(logits).cpu().numpy()

    t_val = targets[indices]
    r_val = ratings[indices]
    hard_val = RATING_WEIGHTS_NP[r_val]

    abs_err = np.abs(preds_all - t_val)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean((preds_all - t_val) ** 2)))
    within_02 = float(np.mean(abs_err <= 0.2))
    hard_mae = float(np.mean(np.abs(preds_all - hard_val)))

    # Macro-balanced MAE across g/s/q/e
    class_maes = []
    class_means = {}
    for c, cname in enumerate(IDX_TO_RATING):
        mask = r_val == c
        if mask.any():
            class_maes.append(float(abs_err[mask].mean()))
            class_means[f"mean_pred_{cname}"] = float(preds_all[mask].mean())
    macro_mae = float(np.mean(class_maes)) if class_maes else mae

    return {
        "mae": mae,
        "macro_mae": macro_mae,
        "rmse": rmse,
        "within_0.2": within_02,
        "hard_mae": hard_mae,
        **class_means,
    }


def run_distillation(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    device = _resolve_device(cfg.device)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train] Device: {device}, Preset: {cfg.preset}", flush=True)

    # Load entire dataset into RAM (64GB RAM target; ~2.5GB for 200k 64x64 uint8 images)
    t0 = time.perf_counter()
    with hdd_read_priority():
        images = np.load(cfg.data_dir / "images.npy")
        teacher_probs = np.load(cfg.data_dir / "teacher_probs.npy").astype(np.float32)
        ratings = np.load(cfg.data_dir / "ratings.npy")
        part_ids = np.load(cfg.data_dir / "part_ids.npy")
    print(
        f"[data] Loaded {len(images):,} images {images.shape} ({images.nbytes / (1024**3):.2f} GB) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    teacher_scores = probs_to_score_np(teacher_probs)
    hard_scores = RATING_WEIGHTS_NP[ratings]
    alpha_table = np.asarray(cfg.class_teacher_alphas, dtype=np.float32)
    sample_alphas = alpha_table[ratings]
    targets = (sample_alphas * teacher_scores + (1.0 - sample_alphas) * hard_scores).astype(np.float32)
    print(f"[targets] class_teacher_alphas (g,s,q,e)={cfg.class_teacher_alphas}", flush=True)

    # Split by part_id into train / val / test to prevent artist/series leakage
    unique_parts = sorted(int(p) for p in np.unique(part_ids))
    if cfg.val_parts is not None or cfg.test_parts is not None:
        val_set = set(cfg.val_parts or ())
        test_set = set(cfg.test_parts or ())
        if val_set & test_set:
            raise ValueError(f"val_parts and test_parts overlap: {val_set & test_set}")
        val_mask = np.isin(part_ids, list(val_set)) if val_set else np.zeros(len(images), dtype=bool)
        test_mask = np.isin(part_ids, list(test_set)) if test_set else np.zeros(len(images), dtype=bool)
    elif len(unique_parts) >= 6:
        # Default for >=6 parts: hold out first 2 parts (e.g. 0000, 0050) for test, next 2 (0100, 0150) for val
        test_set = set(unique_parts[:2])
        val_set = set(unique_parts[2:4])
        test_mask = np.isin(part_ids, list(test_set))
        val_mask = np.isin(part_ids, list(val_set))
    elif len(unique_parts) >= 2:
        test_set = set()
        val_set = {unique_parts[0]}
        test_mask = np.zeros(len(images), dtype=bool)
        val_mask = part_ids == unique_parts[0]
    else:
        # Fallback for single-part smoke tests: 90/10 split
        test_set = set()
        val_set = set()
        perm = rng.permutation(len(images))
        test_mask = np.zeros(len(images), dtype=bool)
        val_mask = np.zeros(len(images), dtype=bool)
        val_mask[perm[: max(1, len(images) // 10)]] = True

    train_idx = np.flatnonzero(~(val_mask | test_mask))
    val_idx = np.flatnonzero(val_mask)
    test_idx = np.flatnonzero(test_mask)
    print(
        f"[split] Train: {len(train_idx):,}, Val: {len(val_idx):,} (parts={sorted(val_set)}), "
        f"Test: {len(test_idx):,} (parts={sorted(test_set)})",
        flush=True,
    )

    model, preset = build_model(cfg.preset, use_bn=True)
    model = model.to(device)
    n_w, n_b = model.count_folded_params()
    print(
        f"[model] {preset.name}: channels={preset.channels}, folded_weights={n_w:,}, folded_biases={n_b:,}, "
        f"quant=W{preset.weight_bits}B{preset.bias_bits}",
        flush=True,
    )

    def train_stage(stage_name: str, num_epochs: int, lr: float) -> dict[str, float]:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1))
        best_score = math.inf
        best_metrics: dict[str, float] = {}
        best_path = cfg.out_dir / f"best_{stage_name}.pt"

        for epoch in range(1, num_epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            epoch_idx = _make_balanced_indices(train_idx, ratings, rng)
            loss_sum = 0.0
            n_seen = 0

            for start in range(0, len(epoch_idx), cfg.batch_size):
                idx_batch = epoch_idx[start : start + cfg.batch_size]
                x_u8 = torch.from_numpy(images[idx_batch]).to(device, non_blocking=True)
                y = torch.from_numpy(targets[idx_batch]).to(device, non_blocking=True)
                x = rgb_uint8_to_ycbcr_torch(x_u8)
                if cfg.augment:
                    x = _augment_ycbcr(x)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits, y)
                loss.backward()
                optimizer.step()

                bs = len(idx_batch)
                loss_sum += float(loss.item()) * bs
                n_seen += bs

            scheduler.step()
            train_loss = loss_sum / max(n_seen, 1)
            val_metrics = evaluate(model, images, targets, ratings, val_idx, cfg.batch_size * 2, device)
            dt = time.perf_counter() - t_ep

            marker = ""
            if val_metrics["macro_mae"] < best_score:
                best_score = val_metrics["macro_mae"]
                best_metrics = dict(val_metrics)
                torch.save(model.state_dict(), best_path)
                marker = " *"

            print(
                f"[{stage_name} {epoch:02d}/{num_epochs:02d}] "
                f"loss={train_loss:.4f} val_mae={val_metrics['mae']:.4f} "
                f"macro_mae={val_metrics['macro_mae']:.4f} "
                f"within0.2={val_metrics['within_0.2']*100:.1f}% "
                f"({dt:.1f}s){marker}",
                flush=True,
            )

        if best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        return best_metrics

    # Stage 1: FP32 Distillation
    fp32_metrics = train_stage("fp32", cfg.epochs, cfg.lr)

    # Stage 2: BN Folding + QAT Fine-Tuning
    qat_metrics = fp32_metrics
    if cfg.qat_epochs > 0:
        print(f"[qat] Folding BatchNorm and enabling W{preset.weight_bits}B{preset.bias_bits} QAT...", flush=True)
        model.enable_qat(weight_bits=preset.weight_bits, bias_bits=preset.bias_bits)
        qat_metrics = train_stage("qat", cfg.qat_epochs, cfg.lr * 0.1)

    # Export quantized .tkh binary and verify exact decoded accuracy
    tkh_path = cfg.out_dir / f"{preset.name}.tkh"
    max_bytes = 2048 if "2kb" in preset.name else None
    tkh_size = export_tkh(
        model=model,
        out_path=tkh_path,
        weight_bits=preset.weight_bits,
        bias_bits=preset.bias_bits,
        max_bytes=max_bytes,
    )
    print(f"[export] Wrote {tkh_path} ({tkh_size:,} bytes)", flush=True)

    decoded_model = load_tkh_into_model(tkh_path).to(device)
    quant_val_metrics = evaluate(decoded_model, images, targets, ratings, val_idx, cfg.batch_size * 2, device)
    print(
        f"[quantized val] mae={quant_val_metrics['mae']:.4f} "
        f"macro_mae={quant_val_metrics['macro_mae']:.4f} "
        f"within0.2={quant_val_metrics['within_0.2']*100:.1f}% "
        f"hard_mae={quant_val_metrics['hard_mae']:.4f}",
        flush=True,
    )

    quant_test_metrics = None
    if len(test_idx) > 0:
        quant_test_metrics = evaluate(decoded_model, images, targets, ratings, test_idx, cfg.batch_size * 2, device)
        print(
            f"[quantized TEST] mae={quant_test_metrics['mae']:.4f} "
            f"macro_mae={quant_test_metrics['macro_mae']:.4f} "
            f"within0.2={quant_test_metrics['within_0.2']*100:.1f}% "
            f"hard_mae={quant_test_metrics['hard_mae']:.4f}",
            flush=True,
        )

    report = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "preset": asdict(preset),
        "tkh_path": str(tkh_path),
        "tkh_bytes": tkh_size,
        "fp32_val": fp32_metrics,
        "qat_val": qat_metrics,
        "quantized_val": quant_val_metrics,
        "quantized_test": quant_test_metrics,
    }
    with (cfg.out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
