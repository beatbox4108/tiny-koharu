"""Generate publication-quality charts for the tiny-koharu Hugging Face Model Card."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

OUT_DIR = Path("release/assets")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean modern palette (crisp on both HF light and dark themes)
BG = "#FAFBFC"
CARD_EDGE = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"

C_INDIGO = "#4F46E5"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_ROSE = "#E11D48"
C_SLATE = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "figure.facecolor": BG,
    "axes.facecolor": "#FFFFFF",
})


def make_pareto_chart() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=200)
    fig.patch.set_facecolor(BG)

    # tiny-koharu color models
    c_names = ["e2k\n(2.0 KB)", "e8k\n(7.9 KB)", "30k\n(28.7 KB)", "120k\n(117.8 KB)"]
    c_kb = [2037 / 1024, 8057 / 1024, 29433 / 1024, 120633 / 1024]
    c_auc = [0.9505, 0.9733, 0.9865, 0.9933]

    # Real monochrome manga models
    m_names = ["e2k-comic", "e2k", "e8k", "30k", "120k"]
    m_kb = [1893 / 1024, 2037 / 1024, 8057 / 1024, 29433 / 1024, 120633 / 1024]
    m_auc = [0.9158, 0.9106, 0.9484, 0.9794, 0.9758]

    # Teacher reference (398.9 MB SwinV2)
    t_kb = 398.9 * 1024
    t_auc = 0.9999

    # Highlight <= 16 KB model zone
    ax.axvspan(1.0, 16.0, color="#EEF2FF", alpha=0.65, zorder=0)
    ax.text(1.18, 0.998, "Ultra-Tiny Edge Zone\n(<= 16 KB weights)", fontsize=8.5, color=C_INDIGO, fontweight="bold", va="top")

    # Plot curves
    ax.plot(c_kb, c_auc, "-o", color=C_INDIGO, linewidth=2.6, markersize=9, label="tiny-koharu — Color Anime Test (14,804 imgs)", zorder=4)
    ax.plot(m_kb[1:], m_auc[1:], "--s", color=C_TEAL, linewidth=2.2, markersize=7.5, label="tiny-koharu — Real Monochrome Manga Test (604 pgs)", zorder=3)
    ax.scatter([m_kb[0]], [m_auc[0]], marker="D", s=85, color=C_AMBER, edgecolor="#FFFFFF", linewidth=1.2, zorder=5, label="tiny-koharu-e2k-comic (1.85 KB, Y-only 1ch Manga)")

    # Teacher marker + horizontal reference line
    ax.axhline(t_auc, color=C_ROSE, linestyle=":", linewidth=1.4, alpha=0.75, zorder=2)
    ax.scatter([t_kb], [t_auc], marker="*", s=240, color=C_ROSE, edgecolor="#FFFFFF", linewidth=1.0, zorder=6, label="Teacher: swinv2pv3_v0_ls0.2 (398.9 MB)")

    # Annotate color points
    offsets = [(0, 14), (-4, 14), (-14, 14), (62, -6)]
    for name, x, y, (dx, dy) in zip(c_names, c_kb, c_auc, offsets):
        ax.annotate(
            f"{name}\nAUC {y:.4f}",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color=C_INDIGO,
            ha="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#C7D2FE", alpha=0.95),
            zorder=7,
        )

    # Annotate manga comic & 30k manga peak
    ax.annotate(
        "e2k-comic (1.85 KB)\nManga AUC 0.9158",
        xy=(m_kb[0], m_auc[0]),
        xytext=(58, -8),
        textcoords="offset points",
        fontsize=8.0,
        color="#B45309",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor="#FDE68A", alpha=0.95),
    )
    ax.annotate(
        "Manga peak: 0.9794",
        xy=(m_kb[3], m_auc[3]),
        xytext=(4, -26),
        textcoords="offset points",
        fontsize=8.2,
        color=C_TEAL,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )

    # Compression ratio callout arrow between 120k and Teacher
    ax.annotate(
        "3,467x smaller\n99.3% of Teacher AUC",
        xy=(c_kb[-1], c_auc[-1]),
        xytext=(6500, 0.958),
        fontsize=9.5,
        fontweight="bold",
        color=C_ROSE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=1.6, connectionstyle="arc3,rad=-0.18"),
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=1.2),
    )
    ax.annotate(
        "Teacher\n398.9 MB\n(65.9M params)",
        xy=(t_kb, t_auc),
        xytext=(-58, -42),
        textcoords="offset points",
        fontsize=8.2,
        fontweight="bold",
        color=C_ROSE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_ROSE, lw=1.0),
    )

    ax.set_xscale("log")
    ax.set_xlim(1.0, 900_000)
    ax.set_ylim(0.898, 1.012)
    ax.set_xticks([2, 8, 32, 128, 1024, 10240, 102400, 409600])
    ax.set_xticklabels(["2 KB", "8 KB", "32 KB", "128 KB", "1 MB", "10 MB", "100 MB", "400 MB"])
    ax.grid(True, which="major", color=GRID, linestyle="-", linewidth=0.8)
    ax.set_xlabel("Model File Size (log scale)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("ROC-AUC (General vs Explicit)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_title("tiny-koharu: Size vs. Accuracy Pareto Frontier (INT8 Quantized)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=CARD_EDGE, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "pareto_size_vs_auc.png", dpi=200, facecolor=BG)
    plt.close(fig)


def make_speed_chart() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=200)
    fig.patch.set_facecolor(BG)

    models = [
        "tiny-koharu-120k\n(118 KB, 256px)",
        "tiny-koharu-30k\n(28.7 KB, 256px)",
        "tiny-koharu-e8k\n(7.9 KB, 128px)",
        "tiny-koharu-e2k\n(2.0 KB, 128px)",
        "tiny-koharu-e2k-comic\n(1.9 KB, 128px 1ch)",
    ]
    wasm_1t = [35, 97, 891, 2000, 3646]
    linux_1t = [151, 448, 4049, 9494, 16215]
    linux_mt = [1116, 3696, 44240, 110336, 151852]
    cuda_gpu = [1315, 4923, 124609, 322290, 481710]

    y = np.arange(len(models))
    h = 0.19

    b1 = ax.barh(y - 1.5 * h, wasm_1t, height=h, color=C_SLATE, label="Browser Wasm-1T (V8 SIMD128)")
    b2 = ax.barh(y - 0.5 * h, linux_1t, height=h, color=C_TEAL, label="Bare-Metal Linux PID 1 (i7-14700F, 1T)")
    b3 = ax.barh(y + 0.5 * h, linux_mt, height=h, color=C_INDIGO, label="Bare-Metal Linux PID 1 (i7-14700F, Multi-Thread)")
    b4 = ax.barh(y + 1.5 * h, cuda_gpu, height=h, color=C_ROSE, label="RTX 4070 Pure CUDA Fused Kernel (Zero PyTorch/cuDNN)")

    for bars, color in [(b1, C_SLATE), (b2, C_TEAL), (b3, C_INDIGO), (b4, C_ROSE)]:
        for bar in bars:
            val = bar.get_width()
            lbl = f"{val:,.0f}/s"
            ax.text(
                val * 1.12,
                bar.get_y() + bar.get_height() / 2,
                lbl,
                va="center",
                ha="left",
                fontsize=7.8,
                fontweight="bold",
                color=color,
            )

    ax.set_xscale("log")
    ax.set_xlim(15, 2_200_000)
    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=9.2, fontweight="bold")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else ""))
    ax.grid(True, axis="x", which="major", color=GRID, linestyle="-", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Throughput — Images / Second (log scale, higher is better)", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_title("End-to-End Inference Throughput Across Platforms (incl. RGB->YCbCr)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=CARD_EDGE, fontsize=8.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "speed_benchmark.png", dpi=200, facecolor=BG)
    plt.close(fig)


def make_accuracy_breakdown_chart() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=200)
    fig.patch.set_facecolor(BG)

    x_labels = ["e2k\n(2 KB)", "e8k\n(8 KB)", "30k\n(29 KB)", "120k\n(118 KB)"]
    x = np.arange(len(x_labels))
    mae = [0.1699, 0.1528, 0.1351, 0.1240]
    color_auc = [0.9505, 0.9733, 0.9865, 0.9933]
    manga_auc = [0.9106, 0.9484, 0.9794, 0.9758]
    e_lt_02 = [0.39, 0.50, 0.63, 0.16]

    # Panel 1: Color MAE (bars) + Color AUC (line)
    bars = ax1.bar(x, mae, width=0.52, color="#C7D2FE", edgecolor=C_INDIGO, linewidth=1.2, label="Color Test MAE (lower is better)")
    for b, v in zip(bars, mae):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_INDIGO)
    ax1.set_ylim(0, 0.215)
    ax1.set_ylabel("MAE on Continuous Score [0, 1]", fontsize=9.8, fontweight="bold", color=C_INDIGO)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9, fontweight="bold")
    ax1.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.set_title("Color Anime Scaling (14,804 Test Images)", fontsize=11, fontweight="bold", pad=10)

    ax1b = ax1.twinx()
    ax1b.plot(x, color_auc, "-o", color=C_ROSE, linewidth=2.4, markersize=7.5, label="ROC-AUC (g vs e)")
    for xi, v in zip(x, color_auc):
        ax1b.text(xi, v + 0.003, f"{v:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_ROSE)
    ax1b.set_ylim(0.935, 1.008)
    ax1b.set_ylabel("ROC-AUC (g vs e)", fontsize=9.8, fontweight="bold", color=C_ROSE)
    ax1b.spines["top"].set_visible(False)

    # Combined legend for panel 1
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor=CARD_EDGE)

    # Panel 2: Manga AUC & Explicit Leakage Rate (e < 0.20)
    bars2 = ax2.bar(x, e_lt_02, width=0.52, color="#FECDD3", edgecolor=C_ROSE, linewidth=1.2, label="Explicit Leakage (e < 0.20, %)")
    for b, v in zip(bars2, e_lt_02):
        # Put label cleanly inside taller bars, or just above the tiny 0.16% bar
        if v >= 0.30:
            ax2.text(b.get_x() + b.get_width() / 2, v - 0.04, f"{v:.2f}%", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#9F1239")
        else:
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_ROSE)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Explicit False-Negative @ score < 0.20 (%)", fontsize=9.4, fontweight="bold", color=C_ROSE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9, fontweight="bold")
    ax2.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_title("Moderation Safety & Real Manga AUC (604 Pages)", fontsize=11, fontweight="bold", pad=10)

    ax2b = ax2.twinx()
    ax2b.plot(x, manga_auc, "-s", color=C_TEAL, linewidth=2.4, markersize=7.5, label="Real Manga ROC-AUC (g vs e)")
    for xi, v in zip(x, manga_auc):
        if xi == 0:
            ax2b.text(xi, v - 0.006, f"{v:.4f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_TEAL)
        else:
            ax2b.text(xi, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_TEAL)
    ax2b.set_ylim(0.875, 1.005)
    ax2b.set_ylabel("Real Manga ROC-AUC (g vs e)", fontsize=9.6, fontweight="bold", color=C_TEAL)
    ax2b.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor=CARD_EDGE)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "accuracy_breakdown.png", dpi=200, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    make_pareto_chart()
    make_speed_chart()
    make_accuracy_breakdown_chart()
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"Generated {p} ({p.stat().st_size:,} bytes)")
