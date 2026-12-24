"""Upgrade fig11_sci_distillation_edge_student.png to a 3-panel publication-grade figure:
  (a) UZH-FPV Zero-GT Distillation Accuracy (3-Seed Mean +/- Std, exact Table 4 Madgwick)
  (b) Target-Camera Zero-GT Self-Distillation Recovery Across FoVs (EuRoC 59.7 deg & KITTI 29.1 deg)
  (c) Teacher-to-Edge Compression & Speedup Ratio (516x smaller, 102x less VRAM, 118x faster)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent


def main():
    d_eff = json.loads((ROOT / "distill_edge_student_results.json").read_text(encoding="utf-8"))["efficiency"]
    p12 = json.loads((ROOT / "phase12_ablations_multiseed_results.json").read_text(encoding="utf-8"))
    e3 = p12["edge_gravity_net_3seed"]
    dt = json.loads((ROOT / "distill_target_cameras_results.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.6, "axes.labelsize": 9.0,
        "axes.titlesize": 9.5, "legend.fontsize": 7.0, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.45), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.15, 0.92]})

    # --- Panel (a): UZH-FPV Zero-GT Distillation (3-Seed) ---
    ax = axes[0]
    seqs = ["UZH indoor_9\n(Held-Out)", "UZH outdoor_1\n(In→Out Zero-Shot)", "UZH outdoor_5\n(In→Out Zero-Shot)"]
    x = np.arange(len(seqs))
    w = 0.165
    pure_flow = [15.73, 14.70, 24.24]
    puffin_2hz = [5.69, 9.59, 18.35]
    hw_madg = [4.90, 8.49, 7.14]
    stu_30hz = [
        e3["protocol1_heldout_indoor_9"]["pure_vision_s2akf_30hz_deg"]["mean"],
        e3["protocol2_zeroshot_outdoor_1"]["pure_vision_s2akf_30hz_deg"]["mean"],
        e3["protocol2_zeroshot_outdoor_5"]["pure_vision_s2akf_30hz_deg"]["mean"],
    ]
    stu_30hz_sd = [
        e3["protocol1_heldout_indoor_9"]["pure_vision_s2akf_30hz_deg"]["std"],
        e3["protocol2_zeroshot_outdoor_1"]["pure_vision_s2akf_30hz_deg"]["std"],
        e3["protocol2_zeroshot_outdoor_5"]["pure_vision_s2akf_30hz_deg"]["std"],
    ]
    stu_vi = [
        e3["protocol1_heldout_indoor_9"]["vi_real_gyro_2hz_deg"]["mean"],
        e3["protocol2_zeroshot_outdoor_1"]["vi_real_gyro_2hz_deg"]["mean"],
        e3["protocol2_zeroshot_outdoor_5"]["vi_real_gyro_2hz_deg"]["mean"],
    ]
    stu_vi_sd = [
        e3["protocol1_heldout_indoor_9"]["vi_real_gyro_2hz_deg"]["std"],
        e3["protocol2_zeroshot_outdoor_1"]["vi_real_gyro_2hz_deg"]["std"],
        e3["protocol2_zeroshot_outdoor_5"]["vi_real_gyro_2hz_deg"]["std"],
    ]
    series_a = [
        (pure_flow, None, "Pure Flow 6-Axis", "#CFD8DC"),
        (puffin_2hz, None, "1.66B Teacher (2 Hz PV)", "#64B5F6"),
        (hw_madg, None, "Hardware Madgwick", "#FFA726"),
        (stu_30hz, stu_30hz_sd, "3.22M Student (30 Hz PV)", "#2E7D32"),
        (stu_vi, stu_vi_sd, "3.22M Student (2 Hz VI)", "#1565C0"),
    ]
    for i, (vals, sds, lab, col) in enumerate(series_a):
        bars = ax.bar(x + (i - 2) * w, vals, w, yerr=sds, capsize=2.2 if sds else 0, label=lab, color=col, edgecolor="#333333", lw=0.5)
        for j, (b, v) in enumerate(zip(bars, vals)):
            off = (sds[j] if sds else 0.0) + 0.35
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:.1f}°", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(seqs, fontsize=7.6)
    ax.set_ylabel("2-DoF Gravity Tilt MAE (deg) ↓")
    ax.set_title("(a) UZH-FPV Zero-GT Distillation (3-Seed)", fontweight="bold")
    ax.set_ylim(0, 28.5)
    ax.grid(axis="y", ls="--", alpha=0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    # --- Panel (b): Target-Camera Zero-GT Self-Distillation Recovery (EuRoC 59.7 & KITTI 29.1) ---
    ax1 = axes[1]
    t_labels = ["EuRoC V1_02\n(59.7° Pinhole)", "EuRoC V1_03\n(59.7° Blur)", "KITTI drive_0009\n(29.1° Color Road)"]
    x1 = np.arange(len(t_labels))
    w1 = 0.195
    # Before (UZH 99°-trained student directly applied cross-FoV, Single-Frame)
    before_sf = [22.88, 25.55, dt["kitti_drive0009_before_uzh_student"]["sf_mae"]]
    # Hardware IMU baseline (Madgwick / VQF)
    hw_ref = [3.03, 2.42, 3.88]  # EuRoC Madgwick 3.03 / 2.42, KITTI VQF 3.88 (Madgwick 4.25)
    # After Target-Cam Zero-GT Self-Distillation: Pure-Vision Full-Rate & VI
    after_pv = [
        dt["euroc_heldout_V1_02"]["pv_20hz_mean"],
        dt["euroc_heldout_V1_03"]["pv_20hz_mean"],
        dt["kitti_heldout_drive0009"]["pv_1hz_mean"],
    ]
    after_pv_sd = [
        dt["euroc_heldout_V1_02"]["pv_20hz_std"],
        dt["euroc_heldout_V1_03"]["pv_20hz_std"],
        dt["kitti_heldout_drive0009"]["pv_1hz_std"],
    ]
    after_vi = [
        dt["euroc_heldout_V1_02"]["vi_2hz_mean"],
        dt["euroc_heldout_V1_03"]["vi_2hz_mean"],
        dt["kitti_heldout_drive0009"]["vi_1hz_mean"],
    ]
    after_vi_sd = [
        dt["euroc_heldout_V1_02"]["vi_2hz_std"],
        dt["euroc_heldout_V1_03"]["vi_2hz_std"],
        dt["kitti_heldout_drive0009"]["vi_1hz_std"],
    ]
    series_b = [
        (before_sf, None, "Before: UZH 99° Student (Cross-FoV)", "#EF9A9A"),
        (hw_ref, None, "Hardware IMU (Madgwick / KITTI VQF)", "#FFA726"),
        (after_pv, after_pv_sd, "After: Target-Cam 0-GT Student (PV)", "#2E7D32"),
        (after_vi, after_vi_sd, "After: Target-Cam 0-GT Student (VI)", "#1565C0"),
    ]
    for i, (vals, sds, lab, col) in enumerate(series_b):
        bars = ax1.bar(x1 + (i - 1.5) * w1, vals, w1, yerr=sds, capsize=2.2 if sds else 0, label=lab, color=col, edgecolor="#333333", lw=0.5)
        for j, (b, v) in enumerate(zip(bars, vals)):
            off = (sds[j] if sds else 0.0) + 0.35
            ax1.text(b.get_x() + b.get_width() / 2, v + off, f"{v:.2f}°" if v < 5 else f"{v:.1f}°", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(t_labels, fontsize=7.6)
    ax1.set_ylabel("Held-Out 2-DoF Tilt MAE (deg) ↓")
    ax1.set_title("(b) Target-Camera 0-GT Self-Distillation (Cross-FoV)", fontweight="bold")
    ax1.set_ylim(0, 30.5)
    ax1.grid(axis="y", ls="--", alpha=0.28)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.7)

    # --- Panel (c): Compression & Speedup Ratio ---
    ax2 = axes[2]
    v6_sust = json.loads((ROOT / "v6_final_checks.json").read_text(encoding="utf-8"))["sustained_throughput_and_speedups"]["edge_gpu_320x256_sustained_1000"]
    metrics = ["Params\n(M)", "Peak VRAM\n(MB)", "GPU Latency\n(ms/fr)"]
    teacher_vals = [1660.0, 3348.0, 1220.0]
    student_vals = [d_eff["params_m"], d_eff["peak_vram_mb"], v6_sust["mean_ms"]]
    y = np.arange(len(metrics))
    h = 0.34
    ax2.barh(y + h / 2, teacher_vals, h, label="Teacher: 1.66B Puffin", color="#EF9A9A", edgecolor="#B71C1C", lw=0.7)
    ax2.barh(y - h / 2, student_vals, h, label=f"Student: 3.22M ({v6_sust['sustained_fps']:.1f} FPS)", color="#81C784", edgecolor="#1B5E20", lw=0.7)
    ax2.set_xscale("log")
    ax2.set_yticks(y)
    ax2.set_yticklabels(metrics)
    ax2.set_xlabel("Log Scale (Lower is Lighter)")
    ax2.set_title("(c) Compression & Speedup", fontweight="bold")
    ax2.set_xlim(1, 55000)
    ax2.grid(axis="x", ls="--", alpha=0.28)
    ratios = ["516×", "102×", "118×"]
    stu_strs = [f"{student_vals[0]:.2f}", f"{student_vals[1]:.1f}", f"{student_vals[2]:.2f}"]
    for idx in range(len(metrics)):
        ax2.text(teacher_vals[idx] * 1.2, y[idx] + h / 2, f"{teacher_vals[idx]:.0f}", va="center", fontsize=7.6, color="#B71C1C", fontweight="bold")
        ax2.text(student_vals[idx] * 1.2, y[idx] - h / 2, f"{stu_strs[idx]} ({ratios[idx]})", va="center", fontsize=7.6, color="#1B5E20", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92)

    plt.tight_layout()
    out = ROOT / "fig11_sci_distillation_edge_student.png"
    out_tex = ROOT / "measurement_latex/figures/fig9_distillation_edge.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_tex, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved upgraded 3-panel {out} & {out_tex}")


if __name__ == "__main__":
    main()
