"""Generate a compact, zero-redundancy 2-panel 300-DPI English figure (fig_v6_euroc_kitti_merged.png)
merging EuRoC MAV (3 sequences, 7,403 frames) and KITTI Raw (3 sequences, 1,179 frames)
zero-training benchmarks + 10s IMU blackout recovery into ONE crisp publication figure!
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent


def main():
    eu = json.loads((ROOT / "euroc_multi_seq_results.json").read_text(encoding="utf-8"))
    kt = json.loads((ROOT / "kitti_3seq_results.json").read_text(encoding="utf-8"))
    vqf = json.loads((ROOT / "vqf_mahony_9seq_results.json").read_text(encoding="utf-8"))
    v4 = json.loads((ROOT / "v4_diagnostics_results.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.6, "axes.labelsize": 9.1,
        "axes.titlesize": 9.6, "legend.fontsize": 7.2, "xtick.labelsize": 7.8, "ytick.labelsize": 8.1,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.45), dpi=300)

    # --- Panel (a): EuRoC MAV 3-Seq (7,403 frames) — Clean grouped bars + 10s blackout inset ---
    eu_seqs = ["V1_02\n(83.5 s)", "V1_03\n(104.6 s Blur)", "MH_01\n(181.8 s Dark)", "3-Seq\nMean"]
    eu_keys = ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]
    x = np.arange(len(eu_seqs))
    w = 0.145

    def eu_vals(fn):
        arr = [fn(s) for s in eu_keys]
        arr.append(float(np.mean(arr)))
        return arr

    e_raw = eu_vals(lambda s: eu[s]["methods_mae_deg"]["hw_raw_accel"])
    e_gol = eu_vals(lambda s: v4["four_platform_gyro_openloop"]["euroc_mav"][s])
    e_mad = eu_vals(lambda s: eu[s]["methods_mae_deg"]["hw_madgwick"])
    e_vqf = eu_vals(lambda s: vqf["euroc_mav"][s]["vqf_200hz_unbiased_mae_deg"])
    e_pv = eu_vals(lambda s: eu[s]["methods_mae_deg"]["ours_pure_vision_s2akf"])
    e_vi = eu_vals(lambda s: eu[s]["methods_mae_deg"]["ours_vi_1_0hz"])

    series_eu = [
        (e_raw, "HW Raw Accel", "#CBD5E1"),
        (e_pv, "Ours Pure-Vis (Zero-IMU)", "#38BDF8"),
        (e_gol, "Gyro Open-Loop (0 Hz Vis)", "#94A3B8"),
        (e_mad, "HW Madgwick (2011)", "#FB923C"),
        (e_vqf, "HW VQF 200 Hz (Unb.)", "#A78BFA"),
        (e_vi, "Ours VI S²-AKF (1 Hz)", "#16A34A"),
    ]
    for i, (vals, lab, col) in enumerate(series_eu):
        bars = ax1.bar(x + (i - 2.5) * w, vals, w, label=lab, color=col, edgecolor="#1E293B", lw=0.45)
        for b, v in zip(bars, vals):
            if i in (2, 4, 5):  # label key comparison bars to avoid clutter
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax1.axvline(2.5, color="#94A3B8", ls=":", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(eu_seqs)
    ax1.set_ylabel("2-DoF Gravity Tilt MAE (deg) ↓")
    ax1.set_ylim(0, 9.6)
    ax1.set_title("(a) EuRoC MAV Zero-Training Benchmark (3 Seqs, 7,403 Frames)", fontweight="bold", pad=7)
    ax1.grid(axis="y", ls="--", alpha=0.28)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.9)

    # --- Panel (b): KITTI Raw 3-Seq (1,179 frames) + 10s Car IMU Blackout ---
    kt_seqs = ["drive_0009\n(Mixed)", "drive_0051\n(Urban)", "drive_0056\n(Road)", "3-Seq Mean\n(Full)", "10 s IMU\nBlackout"]
    kt_keys = ["drive_0009", "drive_0051", "drive_0056"]
    x2 = np.arange(len(kt_seqs))
    w2 = 0.155

    k_raw = [kt[s]["methods_mae_deg"]["hw_raw_accel"] for s in kt_keys] + [kt["mean_3seqs"]["methods_mae_deg"]["hw_raw_accel"], np.nan]
    k_mad = [kt[s]["methods_mae_deg"]["hw_madgwick"] for s in kt_keys] + [kt["mean_3seqs"]["methods_mae_deg"]["hw_madgwick"], np.nan]
    k_vqf = [vqf["kitti_raw"][s]["vqf_10hz_mae_deg"] for s in kt_keys] + [vqf["kitti_raw"]["mean_3seqs"]["vqf_10hz_mae_deg"], np.nan]
    k_ol = [np.nan, np.nan, np.nan, np.nan, kt["mean_3seqs"]["outage_10s_end_deg"]["flow_openloop"]]
    k_pv = [kt[s]["methods_mae_deg"]["ours_pure_vision_puffin_s2akf"] for s in kt_keys] + [kt["mean_3seqs"]["methods_mae_deg"]["ours_pure_vision_puffin_s2akf"], kt["mean_3seqs"]["outage_10s_end_deg"]["ours_s2akf_puffin"]]
    k_vip = [kt[s]["methods_mae_deg"]["ours_vi_puffin_0_5hz"] for s in kt_keys] + [kt["mean_3seqs"]["methods_mae_deg"]["ours_vi_puffin_0_5hz"], np.nan]
    k_vig = [kt[s]["methods_mae_deg"]["ours_vi_geocalib_1hz"] for s in kt_keys] + [kt["mean_3seqs"]["methods_mae_deg"]["ours_vi_geocalib_1hz"], kt["mean_3seqs"]["outage_10s_end_deg"]["ours_s2akf_geocalib"]]

    # Plot clean 5-bar groups on first 4 slots, and 3-bar blackout comparison on slot 4
    slots4 = np.arange(4)
    bars_k = [
        (k_mad[:4], -2.0, "HW Madgwick (2011)", "#FB923C"),
        (k_vqf[:4], -1.0, "HW VQF (2023)", "#A78BFA"),
        (k_pv[:4], 0.0, "Ours Pure-Vis Puffin (Zero-IMU)", "#0284C7"),
        (k_vip[:4], 1.0, "Ours VI Puffin (0.5 Hz)", "#16A34A"),
        (k_vig[:4], 2.0, "Ours VI GeoCalib (1.0 Hz)", "#DC2626"),
    ]
    for vals, off, lab, col in bars_k:
        bs = ax2.bar(slots4 + off * w2, vals, w2, label=lab, color=col, edgecolor="#1E293B", lw=0.45)
        for idx_b, (b, v) in enumerate(zip(bs, vals)):
            if off in (-1.0, 0.0, 2.0):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")

    # Slot 4: 10s Blackout (100% color-consistent: Flow Open-Loop vs Ours Pure-Vis Puffin)
    b_ol = ax2.bar(4 - w2 * 0.65, k_ol[4], w2 * 1.15, label="Flow Open-Loop (10 s Outage)", color="#94A3B8", edgecolor="#1E293B", lw=0.45)
    b_p10 = ax2.bar(4 + w2 * 0.65, k_pv[4], w2 * 1.15, color="#0284C7", edgecolor="#1E293B", lw=0.45)
    for b, v in [(b_ol[0], k_ol[4]), (b_p10[0], k_pv[4])]:
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax2.axvline(2.5, color="#94A3B8", ls=":", lw=1.0)
    ax2.axvline(3.5, color="#475569", ls="--", lw=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(kt_seqs)
    ax2.set_ylabel("2-DoF Gravity Tilt MAE (deg) ↓")
    ax2.set_ylim(0, 6.45)
    ax2.set_title("(b) KITTI Autonomous Driving & 10 s IMU Blackout (3 Seqs, 1,179 Frames)", fontweight="bold", pad=7)
    ax2.grid(axis="y", ls="--", alpha=0.28)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.8)

    plt.tight_layout()
    out = ROOT / "fig_v6_euroc_kitti_merged.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
