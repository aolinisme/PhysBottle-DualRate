"""Regenerated Fig. 11 (v5 Major Revision): Stratified 2-DoF Tilt Error by TRUE Linear Acceleration
||a_lin||_2 = ||f_imu - g0 * g_true||_2 with Exact Bin Sample Sizes and 1-Second Block-Bootstrap 95% CIs!
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    d = json.loads((ROOT / "v5_major_revision_audits.json").read_text(encoding="utf-8"))["exp9_true_lin_accel_bootstrap"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.0, "axes.titlesize": 10.0,
        "axes.labelsize": 9.2, "legend.fontsize": 7.6, "figure.dpi": 300,
    })
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.85))

    regimes = ["low (<1.0)", "mid (1.0-3.0)", "high (>=3.0)"]
    methods = [
        ("raw_accel", "Hardware Raw Accel", "#CFD8DC"),
        ("gated_cf", "Hardware Gated-CF", "#90CAF9"),
        ("madgwick", "HW Madgwick AHRS (2011)", "#FFA726"),
        ("vqf", "HW VQF SOTA (Inf. Fusion 2023)", "#AB47BC"),
        ("ours_0_5hz", "Ours: Gyro + 0.5 Hz Puffin (Accel-Free)", "#2E7D32"),
        ("ours_0_25hz", "Ours: Gyro + 0.25 Hz Puffin (Accel-Free)", "#1565C0"),
    ]
    x = np.arange(len(regimes))
    width = 0.135

    panels = [
        ("uzh_true_linear_accel", "(a) UZH-FPV High-G Racing (3 Seqs Pooled, 2,376 Frames)", 33.0),
        ("euroc_V1_02_true_linear_accel", "(b) EuRoC MAV V1_02_medium (1,671 Frames, Zero-Shot)", 25.0),
    ]
    for ax, (key, title, ymax) in zip(axes, panels):
        ds = d[key]
        r_labels = [
            f"Low Lin. Accel\n(< 1 m/s², n={ds['low (<1.0)']['n_frames']})",
            f"Moderate Maneuver\n(1–3 m/s², n={ds['mid (1.0-3.0)']['n_frames']})",
            f"High-G Overload\n(≥ 3 m/s², n={ds['high (>=3.0)']['n_frames']})",
        ]
        for idx, (mkey, mlabel, col) in enumerate(methods):
            means = [ds[r][mkey]["mean"] for r in regimes]
            lo_err = [max(0.0, ds[r][mkey]["mean"] - ds[r][mkey]["ci95"][0]) for r in regimes]
            hi_err = [max(0.0, ds[r][mkey]["ci95"][1] - ds[r][mkey]["mean"]) for r in regimes]
            bars = ax.bar(
                x + (idx - 2.5) * width, means, width,
                yerr=[lo_err, hi_err], capsize=2.2, error_kw={"elinewidth": 0.85, "ecolor": "#222222"},
                label=mlabel, color=col, edgecolor="#333333", linewidth=0.5,
            )
            for b, v, he in zip(bars, means, hi_err):
                ax.text(b.get_x() + b.get_width() / 2, v + he + 0.35, f"{v:.2f}°",
                        ha="center", va="bottom", fontsize=5.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(r_labels, fontsize=8.5)
        ax.set_ylabel("2-DoF Gravity Tilt MAE (deg, 95% Block-Bootstrap CI) ↓")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.28)
        ax.set_ylim(0, ymax)

    axes[0].legend(loc="upper left", frameon=True, framealpha=0.93)
    plt.tight_layout()
    out1 = ROOT / "applications/fig_demo3_accel_free_highg.png"
    out2 = ROOT / "measurement_latex/figures/fig11_highg_stratified.png"
    fig.savefig(out1, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out2, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved updated Fig. 11 (true linear acceleration + 95% block-bootstrap CIs) -> {out1} & {out2}")


if __name__ == "__main__":
    main()
