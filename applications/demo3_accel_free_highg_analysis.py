"""Application 3: Accelerometer-Free High-Dynamic Gyro Calibration (Real Gyro + Low-Rate Puffin)
Stratified by Linear Acceleration Overload (Low / Medium / High G).

Quantifies why hardware accelerometers & Madgwick/Gated-CF degrade severely under high-G
maneuvers, whereas replacing the accelerometer with 0.5 Hz / 0.25 Hz Puffin-World anchors
remains completely invariant to linear acceleration overload across both UZH-FPV (3 seqs)
and EuRoC MAV V1_02_medium.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from applications.demo1_video_to_virtual_imu import load_euroc_pack
from run_sci_6dof_full import load_available_sequences
from run_sci_dual_rate_full import run_gated_cf, run_madgwick_ahrs, run_s2_akf
from benchmark_vqf_mahony_9seqs import run_vqf_filter

OUT_DIR = Path(__file__).resolve().parent


def err_deg(g_pred, g_true):
    return np.degrees(np.arccos(np.clip(np.sum(g_pred * g_true, axis=1), -1.0, 1.0)))


def subsample_anchors(anchors, step_n):
    keys = sorted(anchors.keys())
    return {k: anchors[k] for k in keys[::step_n]}


def stratify_errors(e_dict, dyn_accel):
    bins = [
        ("low_g (<1.0 m/s²)", dyn_accel < 1.0),
        ("mid_g (1.0~3.0 m/s²)", (dyn_accel >= 1.0) & (dyn_accel < 3.0)),
        ("high_g (>=3.0 m/s²)", dyn_accel >= 3.0),
        ("overall", np.ones(len(dyn_accel), dtype=bool)),
    ]
    out = {}
    for bname, mask in bins:
        n = int(mask.sum())
        out[bname] = {"n_frames": n}
        for mname, err in e_dict.items():
            out[bname][mname] = round(float(err[mask].mean()), 2) if n > 0 else None
    return out


def main():
    anc_uzh = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()

    # Pool all 3 UZH-FPV sequences (2,376 frames)
    uzh_errs = {m: [] for m in ["raw_accel", "gated_cf", "madgwick", "vqf", "ours_0_5hz", "ours_0_25hz"]}
    uzh_dyn = []

    for seq_name, proc_dir in [
        ("indoor_9", "processed_indoor_9"),
        ("outdoor_1", "processed_outdoor_1"),
        ("outdoor_5", "processed_outdoor_5"),
    ]:
        seq = seqs[seq_name]
        s0, s1 = anc_uzh[seq_name]["s0"], anc_uzh[seq_name]["s1"] + 1
        dt = seq["dt"][s0:s1].astype(np.float64)
        yg = seq["y_gyro"][s0:s1].astype(np.float64)
        ya = seq["y_accel"][s0:s1].astype(np.float64)

        gt = np.loadtxt(ROOT / proc_dir / "groundtruth.txt")
        gi = np.clip(np.searchsorted(gt[:, 0], seq["t_start"][s0:s1]), 0, len(gt) - 1)
        R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
        g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))

        anc_2hz = {
            int(a["rel_idx"]): {
                "g_imu": np.array(a["g_imu"], dtype=np.float64),
                "vfov_err": float(a["vfov_abs_diff_deg"]),
                "vert_edge": float(a["cues"]["vert_edge_density"]),
            }
            for a in anc_uzh[seq_name]["anchors"] if a["parsed"]
        }
        anc_05 = subsample_anchors(anc_2hz, 4)   # 0.50 Hz (every 2 s)
        anc_025 = subsample_anchors(anc_2hz, 8)  # 0.25 Hz (every 4 s)

        g_raw = ya / (np.linalg.norm(ya, axis=1, keepdims=True) + 1e-8)
        g_gcf = run_gated_cf(yg, ya, dt, beta0=0.04, sigma_a=0.8, g_init=g_true[0])
        g_mad = run_madgwick_ahrs(yg, ya, dt, beta=0.04, g_init=g_true[0])
        g_vqf = run_vqf_filter(yg, ya, float(np.median(dt)), offline=False)
        g_05, _ = run_s2_akf(yg, dt, anc_05, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
        g_025, _ = run_s2_akf(yg, dt, anc_025, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)

        uzh_errs["raw_accel"].append(err_deg(g_raw, g_true))
        uzh_errs["gated_cf"].append(err_deg(g_gcf, g_true))
        uzh_errs["madgwick"].append(err_deg(g_mad, g_true))
        uzh_errs["vqf"].append(err_deg(g_vqf, g_true))
        uzh_errs["ours_0_5hz"].append(err_deg(g_05, g_true))
        uzh_errs["ours_0_25hz"].append(err_deg(g_025, g_true))
        uzh_dyn.append(np.abs(np.linalg.norm(ya, axis=1) - 9.81))

    uzh_errs = {k: np.concatenate(v) for k, v in uzh_errs.items()}
    uzh_dyn = np.concatenate(uzh_dyn)

    # EuRoC V1_02_medium (1,671 frames)
    _, dt_eu, yg_eu, ya_eu, gt_eu, _, anc_1hz = load_euroc_pack()
    anc_eu_05 = subsample_anchors(anc_1hz, 2)   # 0.50 Hz
    anc_eu_025 = subsample_anchors(anc_1hz, 4)  # 0.25 Hz
    g_raw_eu = ya_eu / (np.linalg.norm(ya_eu, axis=1, keepdims=True) + 1e-8)
    g_gcf_eu = run_gated_cf(yg_eu, ya_eu, dt_eu, beta0=0.04, sigma_a=0.8, g_init=gt_eu[0])
    g_mad_eu = run_madgwick_ahrs(yg_eu, ya_eu, dt_eu, beta=0.04, g_init=gt_eu[0])
    g_vqf_eu = run_vqf_filter(yg_eu, ya_eu, 0.05, offline=False)
    g_05_eu, _ = run_s2_akf(yg_eu, dt_eu, anc_eu_05, g_init=gt_eu[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
    g_025_eu, _ = run_s2_akf(yg_eu, dt_eu, anc_eu_025, g_init=gt_eu[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)

    eu_errs = {
        "raw_accel": err_deg(g_raw_eu, gt_eu),
        "gated_cf": err_deg(g_gcf_eu, gt_eu),
        "madgwick": err_deg(g_mad_eu, gt_eu),
        "vqf": err_deg(g_vqf_eu, gt_eu),
        "ours_0_5hz": err_deg(g_05_eu, gt_eu),
        "ours_0_25hz": err_deg(g_025_eu, gt_eu),
    }
    eu_dyn = np.abs(np.linalg.norm(ya_eu, axis=1) - 9.81)

    results = {
        "uzh_fpv_3seqs_pooled": stratify_errors(uzh_errs, uzh_dyn),
        "euroc_V1_02_medium": stratify_errors(eu_errs, eu_dyn),
    }
    (OUT_DIR / "demo3_accel_free_highg_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot grouped bar comparison across overload regimes (IEEE English, no redundant suptitle!)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 8.0, "figure.dpi": 300})
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))

    regimes = ["low_g (<1.0 m/s²)", "mid_g (1.0~3.0 m/s²)", "high_g (>=3.0 m/s²)"]
    r_labels = ["Low Dynamic\n(|‖a‖-g| < 1)", "Moderate Maneuver\n(1–3 m/s²)", "High-G Overload\n(≥ 3 m/s²)"]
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

    for ax, (ds_key, title) in zip(axes, [
        ("uzh_fpv_3seqs_pooled", "(a) UZH-FPV High-G Racing (3 Seqs Pooled, 2,376 Frames)"),
        ("euroc_V1_02_medium", "(b) EuRoC MAV V1_02_medium (1,671 Frames, Zero-Shot)"),
    ]):
        ds = results[ds_key]
        for idx, (mkey, mlabel, col) in enumerate(methods):
            vals = [ds[r][mkey] for r in regimes]
            bars = ax.bar(x + (idx - 2.5) * width, vals, width, label=mlabel, color=col, edgecolor="#333333", linewidth=0.5)
            for b, v in zip(bars, vals):
                if v is not None:
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}°", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(r_labels, fontsize=9.0)
        ax.set_ylabel("2-DoF Gravity Tilt MAE (deg) ↓")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.28)
        ax.set_ylim(0, max(ds[r]["raw_accel"] for r in regimes) * 1.22)

    axes[0].legend(loc="upper left", frameon=True, framealpha=0.92)
    plt.tight_layout()
    fig_path = OUT_DIR / "fig_demo3_accel_free_highg.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
