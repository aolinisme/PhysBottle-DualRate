"""Generate a crisp 300-DPI 2-panel English diagnostic figure (fig_v4_rate_mechanism_audit.png)
explaining the UZH-FPV anchor-frequency mechanism rigorously:
  (a) Per-sequence ALL-PHASE Mean +/- Std (1, 2, 4, 8 phases) vs anchor rate:
      unbiased indoor_9 (r1=0.39) improves monotonically with rate (1.24->0.91 deg), whereas
      temporally autocorrelated biased outdoor_1 (r1=0.83) & outdoor_5 (r1=0.80) benefit from
      sparse 0.25-0.50 Hz updates! Dashed lines mark 0 Hz Gyro Open-Loop baselines.
  (b) Mechanism view: Cumulative Kalman Visual Pull sum(K_k) grows 3.7x (0.76->2.77) from
      0.25 Hz to 2.0 Hz — helping high-drift Pure-Vision (15.73->11.21 deg) while injecting
      stronger correlated outdoor bias into low-drift MEMS gyro (1.43->3.08 deg).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent


def main():
    d = json.loads((ROOT / "v4_diagnostics_results.json").read_text(encoding="utf-8"))
    ur = d["uzh_rate_allphase_mechanism"]
    gol = d["four_platform_gyro_openloop"]["uzh_fpv"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.8, "axes.labelsize": 9.3,
        "axes.titlesize": 9.8, "legend.fontsize": 7.6, "xtick.labelsize": 8.3, "ytick.labelsize": 8.3,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.35), dpi=300)

    rates_str = ["0.25Hz", "0.50Hz", "1.00Hz", "2.00Hz"]
    rates_num = [0.25, 0.50, 1.00, 2.00]
    x = np.arange(len(rates_num))

    # --- Panel (a): Per-sequence all-phase VI curves + Gyro Open-Loop reference ---
    specs = [
        ("indoor_9", "#16A34A", "o", "indoor_9 (bias 0.53°, $r_1$=0.39 — clean)"),
        ("outdoor_1", "#2563EB", "s", "outdoor_1 (bias 5.18°, $r_1$=0.83 — biased)"),
        ("outdoor_5", "#DC2626", "^", "outdoor_5 (bias 15.56°, $r_1$=0.80 — biased)"),
    ]
    for sname, col, mk, lbl in specs:
        means = [ur[sname]["rates"][r]["vi_allphase_mean"] for r in rates_str]
        stds = [ur[sname]["rates"][r]["vi_allphase_std"] for r in rates_str]
        ax1.errorbar(x, means, yerr=stds, color=col, marker=mk, lw=1.9, ms=6.2, capsize=3.5, label=lbl)
        # Horizontal dashed Gyro Open-Loop baseline (0 Hz vision, 0 accel)
        gy_val = gol[sname]["gyro_openloop_mae_deg"]
        ax1.axhline(gy_val, color=col, ls=":", lw=1.1, alpha=0.65)
        ax1.text(3.04, gy_val, f"0Hz:{gy_val:.2f}°", color=col, fontsize=7.0, va="center", ha="left", fontweight="bold")

    ax1.axvspan(-0.25, 1.25, color="#DCFCE7", alpha=0.25)
    ax1.text(0.50, 3.82, "Single-GPU Real-Time\n(0.25–0.50 Hz, ≤61% GPU)", ha="center", va="top",
             fontsize=7.4, color="#15803D", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec="#86EFAC"))
    ax1.set_xticks(x)
    ax1.set_xticklabels(["0.25 Hz\n(8 phases)", "0.50 Hz\n(4 phases)", "1.00 Hz\n(2 phases)", "2.00 Hz\n(1 phase)"])
    ax1.set_xlim(-0.3, 3.62)
    ax1.set_ylim(0.5, 5.15)
    ax1.set_xlabel("Visual Gravity Anchor Rate (Multi-Phase Averaged)")
    ax1.set_ylabel("Visual-Inertial 2-DoF Tilt MAE (deg) ↓")
    ax1.set_title("(a) All-Phase VI Accuracy: Clean vs. Autocorrelated-Bias Scenes", fontweight="bold", pad=7)
    ax1.grid(True, ls="--", alpha=0.30)
    ax1.legend(loc="upper left", framealpha=0.92, fontsize=7.2)

    # --- Panel (b): Cumulative Gain sum(K_k) vs Pure-Vision & VI 3-Seq Mean ---
    m3 = ur["mean_3seqs"]
    sum_k = [m3[r]["sum_K"] for r in rates_str]
    vi_m = [m3[r]["vi_allphase_mean"] for r in rates_str]
    vi_s = [m3[r]["vi_allphase_std"] for r in rates_str]
    pv_m = [m3[r]["pv_allphase_mean"] for r in rates_str]

    bars = ax2.bar(x, sum_k, width=0.42, color="#BFDBFE", edgecolor="#1D4ED8", lw=0.8, label=r"Cumulative Visual Pull $\sum K_k$ (VI)")
    for b, v in zip(bars, sum_k):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#1E40AF", fontweight="bold")
    ax2.set_ylabel(r"Cumulative Visual Kalman Pull $\sum K_k$", color="#1E40AF")
    ax2.tick_params(axis="y", labelcolor="#1E40AF")
    ax2.set_ylim(0, 3.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["0.25 Hz", "0.50 Hz", "1.00 Hz", "2.00 Hz"])
    ax2.set_xlabel("Visual Gravity Anchor Rate")
    ax2.grid(True, axis="y", ls="--", alpha=0.28)

    ax2r = ax2.twinx()
    l1 = ax2r.errorbar(x, vi_m, yerr=vi_s, color="#DC2626", marker="o", lw=2.0, ms=6.0, capsize=3.0, label="VI 3-Seq All-Phase MAE (Low-Drift Gyro)")
    l2 = ax2r.plot(x, pv_m, color="#0F766E", marker="D", ls="--", lw=1.9, ms=5.5, label="Pure-Vision 3-Seq MAE (High-Drift Flow)")
    for xi, v in zip(x, vi_m):
        ax2r.text(xi, v + 0.65, f"{v:.2f}°", ha="center", va="bottom", fontsize=7.5, color="#DC2626", fontweight="bold")
    for xi, v in zip(x, pv_m):
        ax2r.text(xi, v + 0.55, f"{v:.1f}°", ha="center", va="bottom", fontsize=7.5, color="#0F766E", fontweight="bold")
    ax2r.set_ylabel("3-Sequence Mean Tilt MAE (deg) ↓", color="#1F2937")
    ax2r.set_ylim(0, 19.5)

    # Combine legends cleanly at upper right
    h1, lab1 = ax2.get_legend_handles_labels()
    h2, lab2 = ax2r.get_legend_handles_labels()
    ax2r.legend(h1 + h2, lab1 + lab2, loc="upper center", bbox_to_anchor=(0.50, 0.99), framealpha=0.92, fontsize=7.1)
    ax2.set_title("(b) Mechanism: Cumulative Gain Growth vs. Drift/Bias Trade-off", fontweight="bold", pad=7)

    plt.tight_layout()
    out_png = ROOT / "fig_v4_rate_mechanism_audit.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
