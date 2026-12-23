"""Upgrade fig14_sci_geocalib_vs_puffin.png to ALL 4 PLATFORMS x 11 SEQUENCES (904 keyframes),
matching Table 13 to the exact second decimal place (UZH-FPV + EuRoC MAV + KITTI Raw + TUM-VI AR)!
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent


def main():
    gc = json.loads((ROOT / "geocalib_vs_puffin_results.json").read_text(encoding="utf-8"))
    kt = json.loads((ROOT / "kitti_3seq_results.json").read_text(encoding="utf-8"))
    tm = json.loads((ROOT / "tumvi_handheld_results.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.6, "axes.labelsize": 9.2,
        "axes.titlesize": 9.8, "legend.fontsize": 7.5, "xtick.labelsize": 7.4, "ytick.labelsize": 8.2,
    })

    seqs = [
        "UZH\nin_9", "UZH\nout_1", "UZH\nout_5",
        "EuRoC\nV1_02", "EuRoC\nV1_03", "EuRoC\nMH_01",
        "KITTI\n0009", "KITTI\n0051", "KITTI\n0056",
        "TUM-VI\nroom4", "TUM-VI\nroom1",
    ]
    sf_gc = [
        gc["uzh_fpv"]["indoor_9"]["geocalib_sf_mae_deg"],
        gc["uzh_fpv"]["outdoor_1"]["geocalib_sf_mae_deg"],
        gc["uzh_fpv"]["outdoor_5"]["geocalib_sf_mae_deg"],
        gc["euroc_mav"]["V1_02_medium"]["geocalib_sf_mae_deg"],
        gc["euroc_mav"]["V1_03_difficult"]["geocalib_sf_mae_deg"],
        gc["euroc_mav"]["MH_01_easy"]["geocalib_sf_mae_deg"],
        kt["drive_0009"]["single_frame_mae_deg"]["geocalib_eccv24"],
        kt["drive_0051"]["single_frame_mae_deg"]["geocalib_eccv24"],
        kt["drive_0056"]["single_frame_mae_deg"]["geocalib_eccv24"],
        tm["sequences"]["room4"]["geocalib_sf_mae"],
        tm["sequences"]["room1"]["geocalib_sf_mae"],
    ]
    sf_pw = [
        gc["uzh_fpv"]["indoor_9"]["puffin_sf_mae_deg"],
        gc["uzh_fpv"]["outdoor_1"]["puffin_sf_mae_deg"],
        gc["uzh_fpv"]["outdoor_5"]["puffin_sf_mae_deg"],
        gc["euroc_mav"]["V1_02_medium"]["puffin_sf_mae_deg"],
        gc["euroc_mav"]["V1_03_difficult"]["puffin_sf_mae_deg"],
        gc["euroc_mav"]["MH_01_easy"]["puffin_sf_mae_deg"],
        kt["drive_0009"]["single_frame_mae_deg"]["puffin_world_1_66b"],
        kt["drive_0051"]["single_frame_mae_deg"]["puffin_world_1_66b"],
        kt["drive_0056"]["single_frame_mae_deg"]["puffin_world_1_66b"],
        tm["sequences"]["room4"]["puffin_sf_mae"],
        tm["sequences"]["room1"]["puffin_sf_mae"],
    ]
    vi_gc = [
        gc["uzh_fpv"]["indoor_9"]["geocalib_vi_2hz_deg"],
        gc["uzh_fpv"]["outdoor_1"]["geocalib_vi_2hz_deg"],
        gc["uzh_fpv"]["outdoor_5"]["geocalib_vi_2hz_deg"],
        gc["euroc_mav"]["V1_02_medium"]["geocalib_vi_1hz_deg"],
        gc["euroc_mav"]["V1_03_difficult"]["geocalib_vi_1hz_deg"],
        gc["euroc_mav"]["MH_01_easy"]["geocalib_vi_1hz_deg"],
        kt["drive_0009"]["methods_mae_deg"]["ours_vi_geocalib_1hz"],
        kt["drive_0051"]["methods_mae_deg"]["ours_vi_geocalib_1hz"],
        kt["drive_0056"]["methods_mae_deg"]["ours_vi_geocalib_1hz"],
        tm["sequences"]["room4"]["geocalib_vi_1hz_mae"],
        tm["sequences"]["room1"]["geocalib_vi_1hz_mae"],
    ]
    vi_pw = [
        gc["uzh_fpv"]["indoor_9"]["puffin_vi_2hz_deg"],
        gc["uzh_fpv"]["outdoor_1"]["puffin_vi_2hz_deg"],
        gc["uzh_fpv"]["outdoor_5"]["puffin_vi_2hz_deg"],
        gc["euroc_mav"]["V1_02_medium"]["puffin_vi_1hz_deg"],
        gc["euroc_mav"]["V1_03_difficult"]["puffin_vi_1hz_deg"],
        gc["euroc_mav"]["MH_01_easy"]["puffin_vi_1hz_deg"],
        kt["drive_0009"]["methods_mae_deg"]["ours_vi_puffin_1hz"],
        kt["drive_0051"]["methods_mae_deg"]["ours_vi_puffin_1hz"],
        kt["drive_0056"]["methods_mae_deg"]["ours_vi_puffin_1hz"],
        tm["sequences"]["room4"]["ours_vi_1hz_mae"],
        tm["sequences"]["room1"]["ours_vi_1hz_mae"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 4.75), dpi=300)
    x = np.arange(len(seqs))
    w = 0.37

    # Panel (a): Single-frame across ALL 4 platforms x 11 sequences
    ax = axes[0]
    b1 = ax.bar(x - w / 2, sf_gc, w, label="GeoCalib (ECCV 2024, 28.9M, 347 ms)", color="#FFAB91", edgecolor="#BF360C", lw=0.6)
    b2 = ax.bar(x + w / 2, sf_pw, w, label="Puffin-World-Caption (1.66B Spatial VLM)", color="#42A5F5", edgecolor="#0D47A1", lw=0.6)
    for b, v in zip(b1, sf_gc):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.32, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, color="#BF360C", fontweight="bold")
    for b, v in zip(b2, sf_pw):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.32, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, color="#0D47A1", fontweight="bold")
    for sep in [2.5, 5.5, 8.5]:
        ax.axvline(sep, color="#94A3B8", linestyle=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(seqs, fontsize=7.2)
    ax.set_ylabel("Single-Frame Gravity Tilt MAE (deg) ↓")
    ax.set_title("(a) Single-Frame Zero-Shot Gravity Across All 4 Platforms (11 Sequences)", fontweight="bold", pad=7)
    ax.set_ylim(0, 22.8)
    ax.grid(axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.56, 0.99), fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel (b): Plug-and-Play S^2-AKF VI across ALL 4 platforms x 11 sequences
    ax2 = axes[1]
    b3 = ax2.bar(x - w / 2, vi_gc, w, label="Ours S²-AKF + GeoCalib (Accel-Free, 2/1 Hz)", color="#CE93D8", edgecolor="#4A148C", lw=0.6)
    b4 = ax2.bar(x + w / 2, vi_pw, w, label="Ours S²-AKF + Puffin-World (Accel-Free, 2/1 Hz)", color="#66BB6A", edgecolor="#1B5E20", lw=0.6)
    for b, v in zip(b3, vi_gc):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.09, f"{v:.2f}", ha="center", va="bottom", fontsize=5.9, color="#4A148C", fontweight="bold")
    for b, v in zip(b4, vi_pw):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.09, f"{v:.2f}", ha="center", va="bottom", fontsize=5.9, color="#1B5E20", fontweight="bold")
    for sep in [2.5, 5.5, 8.5]:
        ax2.axvline(sep, color="#94A3B8", linestyle=":", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(seqs, fontsize=7.2)
    ax2.set_ylabel("Visual-Inertial S²-AKF Tilt MAE (deg) ↓")
    ax2.set_title("(b) Plug-and-Play S²-AKF Across All 4 Platforms (11 Sequences)", fontweight="bold", pad=7)
    ax2.set_ylim(0, 6.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

    plt.tight_layout()
    out = ROOT / "fig14_sci_geocalib_vs_puffin.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved upgraded 4-platform 11-seq {out}")


if __name__ == "__main__":
    main()
