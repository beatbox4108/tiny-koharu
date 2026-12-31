"""End-to-end verification tests for YCbCr conversion, BN folding, QAT, .tkh export, and distillation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from tiny_koharu.export.quantize import export_tkh, load_tkh_into_model
from tiny_koharu.models.tiny_cnn import MODEL_PRESETS, build_model
from tiny_koharu.train.distill import TrainConfig, run_distillation
from tiny_koharu.utils import rgb_uint8_to_ycbcr_np, rgb_uint8_to_ycbcr_torch


def test_ycbcr_exact_match() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(8, 64, 64, 3), dtype=np.uint8)
    y_np = rgb_uint8_to_ycbcr_np(rgb)
    y_pt = rgb_uint8_to_ycbcr_torch(torch.from_numpy(rgb)).numpy()
    assert y_np.shape == (8, 3, 64, 64)
    assert np.array_equal(y_np, y_pt), f"Max diff: {np.max(np.abs(y_np - y_pt))}"
    print("[PASS] test_ycbcr_exact_match")


def test_bn_folding_and_tkh_roundtrip() -> None:
    torch.manual_seed(123)
    x = torch.randn(4, 3, 64, 64)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for preset_name in ("int8_2kb", "int4_2kb", "baseline_64kb"):
            model, preset = build_model(preset_name, use_bn=True)
            # Run a forward pass in train mode so BN running stats are non-trivial
            model.train()
            _ = model(x)
            model.eval()

            with torch.no_grad():
                out_bn = model(x)

            folded = model.clone_folded()
            with torch.no_grad():
                out_folded = folded(x)

            diff_fold = float((out_bn - out_folded).abs().max().item())
            assert diff_fold < 1e-4, f"{preset_name}: BN fold mismatch {diff_fold}"

            # Enable QAT (fake quant matching .tkh) and compare with actual exported+decoded .tkh
            folded.enable_qat(weight_bits=preset.weight_bits, bias_bits=preset.bias_bits)
            with torch.no_grad():
                out_qat = folded(x)

            tkh_path = tmp_dir / f"{preset_name}.tkh"
            max_bytes = 2048 if "2kb" in preset_name else None
            size = export_tkh(
                folded,
                tkh_path,
                weight_bits=preset.weight_bits,
                bias_bits=preset.bias_bits,
                max_bytes=max_bytes,
            )
            decoded = load_tkh_into_model(tkh_path)
            with torch.no_grad():
                out_dec = decoded(x)

            diff_quant = float((out_qat - out_dec).abs().max().item())
            assert diff_quant < 1e-4, f"{preset_name}: QAT vs .tkh decode mismatch {diff_quant}"
            print(
                f"[PASS] {preset_name}: size={size} bytes (limit={max_bytes}), "
                f"fold_diff={diff_fold:.2e}, qat_vs_tkh_diff={diff_quant:.2e}"
            )


def test_distillation_smoke() -> None:
    rng = np.random.default_rng(7)
    n = 128
    images = rng.integers(0, 256, size=(n, 64, 64, 3), dtype=np.uint8)
    ratings = rng.integers(0, 4, size=(n,), dtype=np.uint8)
    logits = rng.normal(size=(n, 4)).astype(np.float32)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (probs / probs.sum(axis=1, keepdims=True)).astype(np.float16)
    part_ids = np.where(np.arange(n) < 32, 0, 50).astype(np.int16)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        data_dir = tmp_dir / "merged"
        data_dir.mkdir()
        np.save(data_dir / "images.npy", images)
        np.save(data_dir / "teacher_probs.npy", probs)
        np.save(data_dir / "ratings.npy", ratings)
        np.save(data_dir / "part_ids.npy", part_ids)

        for preset_name in ("int8_2kb", "int4_2kb"):
            cfg = TrainConfig(
                data_dir=data_dir,
                out_dir=tmp_dir / f"run_{preset_name}",
                preset=preset_name,
                epochs=2,
                qat_epochs=1,
                batch_size=32,
                device="auto",
            )
            report = run_distillation(cfg)
            assert report["tkh_bytes"] <= 2048
            print(f"[PASS] distillation smoke ({preset_name}): {report['tkh_bytes']} bytes")


if __name__ == "__main__":
    test_ycbcr_exact_match()
    test_bn_folding_and_tkh_roundtrip()
    test_distillation_smoke()
    print("ALL TESTS PASSED!")
