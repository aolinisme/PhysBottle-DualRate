"""Polish fig_sci_tumvi_4th_platform.png for IEEE/Elsevier publication quality:
  - Panel (a): Undistorted 90-deg rectilinear handheld AR frame with GT vs S^2-AKF horizon & gravity
  - Panel (b): Clean Visual-Inertial tracking error on TUM-VI room1 (Raw Accel 11.46° / Mahony 5.79° /
               Madgwick 2.24° / VQF 200 Hz 1.26° / Ours S^2-AKF+Puffin 2.16° / Ours S^2-AKF+GeoCalib 0.84°)
  - Panel (c): Clean HORIZONTAL bar chart (zero label overlap!) of 2-seq TUM-VI mean across all methods,
               highlighting our plug-and-play S^2-AKF reaching 0.88° (beating 200 Hz VQF 1.02° accel-free!).
"""
import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_vqf_mahony_9seqs import run_mahony_so3, run_vqf_filter
from run_sci_dual_rate_full import run_madgwick_ahrs, run_s2_akf
from run_tumvi_handheld_eval import TUMVI_R_CI, err_deg, load_tumvi_sequence, read_tumvi_undistorted_srgb

ROOT = Path(__file__).parent


def main():
    res = json.loads((ROOT / "tumvi_handheld_results.json").read_text(encoding="utf-8"))
    p4 = load_tumvi_sequence("room4")
    p1 = load_tumvi_sequence("room1")

    def load_anc(seq, kind):
        recs = json.loads((ROOT / f"tumvi_{seq}_{kind}_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]
        return {
            int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in recs if a.get("parsed", True)
        }

    # Recompute exact trajectories for Panel (a) room4 and Panel (b) room1
    g_vi4_pw, _ = run_s2_akf(p4["yg"], p4["dt"], load_anc("room4", "puffin"), g_init=p4["g_true"][0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
    g_raw1 = p1["ya"] / (np.linalg.norm(p1["ya"], axis=1, keepdims=True) + 1e-8)
    g_mah1 = run_mahony_so3(p1["yg"], p1["ya"], p1["dt"], kp=1.0, ki=0.02, g_init=p1["g_true"][0])
    g_mad1 = run_madgwick_ahrs(p1["yg"], p1["ya"], p1["dt"], beta=0.04, g_init=p1["g_true"][0])
    dt200 = float(np.median(np.diff(p1["imu_ts_200"]))) / 1e9
    g_vqf1 = run_vqf_filter(p1["imu_g_200_raw"], p1["imu_a_200"], dt200, offline=False)[p1["idx_200_to_cam"]]
    g_vi1_pw, _ = run_s2_akf(p1["yg"], p1["dt"], load_anc("room1", "puffin"), g_init=p1["g_true"][0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
    g_vi1_gc, _ = run_s2_akf(p1["yg"], p1["dt"], load_anc("room1", "geocalib"), g_init=p1["g_true"][0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.6, "axes.labelsize": 9.0,
        "axes.titlesize": 9.5, "legend.fontsize": 7.3, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    })
    fig = plt.figure(figsize=(15.0, 4.35), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.88, 1.25, 1.12], wspace=0.44)

    # --- Panel (a): Undistorted 90-deg rectilinear handheld AR view (room4) ---
    ax0 = fig.add_subplot(gs[0, 0])
    sample_idx = 600
    gu = read_tumvi_undistorted_srgb(p4["cam_files"][sample_idx], p4["map1"], p4["map2"])
    rgb = cv2.cvtColor(gu, cv2.COLOR_GRAY2RGB)
    H, W = gu.shape
    cx, cy = W / 2.0, H / 2.0
    for g_vec, col, lbl in [
        (TUMVI_R_CI @ p4["g_true"][sample_idx], "#16A34A", "OptiTrack 6-DoF GT"),
        (TUMVI_R_CI @ g_vi4_pw[sample_idx], "#2563EB", "Ours S²-AKF (Accel-Free)"),
    ]:
        dx, dy = -g_vec[0], -g_vec[1]
        dn = math.hypot(dx, dy) + 1e-6
        ax0.annotate("", xy=(cx + 105.0 * dx / dn, cy + 105.0 * dy / dn), xytext=(cx, cy),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, mutation_scale=13))
        hx, hy = -dy / dn, dx / dn
        ax0.plot([cx - 170 * hx, cx + 170 * hx], [cy - 170 * hy, cy + 170 * hy],
                 color=col, lw=1.7, ls="--" if "GT" in lbl else "-", label=lbl)
    ax0.imshow(rgb)
    ax0.set_xlim(0, W); ax0.set_ylim(H, 0)
    ax0.set_xticks([]); ax0.set_yticks([])
    ax0.set_title("(a) TUM-VI Handheld AR (90° Rectified)", fontweight="bold", pad=6)
    ax0.legend(loc="lower left", framealpha=0.90, edgecolor="#CBD5E1")

    # --- Panel (b): Clean time-series tilt error on TUM-VI room1 (141 s) ---
    ax1 = fig.add_subplot(gs[0, 1])
    t = p1["t_s"]
    e_raw = err_deg(g_raw1, p1["g_true"])
    e_mah = err_deg(g_mah1, p1["g_true"])
    e_mad = err_deg(g_mad1, p1["g_true"])
    e_vqf = err_deg(g_vqf1, p1["g_true"])
    e_pw = err_deg(g_vi1_pw, p1["g_true"])
    e_gc = err_deg(g_vi1_gc, p1["g_true"])
    ax1.plot(t, e_raw, color="#CBD5E1", lw=0.75, alpha=0.85, label=f"Raw Accel ({e_raw.mean():.2f}°)")
    ax1.plot(t, e_mah, color="#F59E0B", lw=1.05, alpha=0.85, label=f"Mahony 2008 ({e_mah.mean():.2f}°)")
    ax1.plot(t, e_mad, color="#EA580C", lw=1.15, alpha=0.88, label=f"Madgwick 2011 ({e_mad.mean():.2f}°)")
    ax1.plot(t, e_vqf, color="#7C3AED", lw=1.20, alpha=0.90, label=f"VQF 200 Hz ({e_vqf.mean():.2f}°)")
    ax1.plot(t, e_pw, color="#2563EB", lw=1.30, alpha=0.92, label=f"Ours S²-AKF + Puffin ({e_pw.mean():.2f}°)")
    ax1.plot(t, e_gc, color="#DC2626", lw=1.55, label=f"Ours S²-AKF + GeoCalib ({e_gc.mean():.2f}°)")
    ax1.set_xlim(t[0], t[-1])
    ax1.set_ylim(0, 18.0)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("6-DoF Tilt Geodesic Error (deg)")
    ax1.set_title("(b) Zero-Training Accel-Free Tracking (TUM-VI room1)", fontweight="bold", pad=6)
    ax1.grid(True, ls="--", alpha=0.32)
    ax1.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=6.8)

    # --- Panel (c): Clean Horizontal Bar Chart of 2-Seq TUM-VI Mean (Zero Overlap!) ---
    ax2 = fig.add_subplot(gs[0, 2])
    m = res["mean_2seqs"]
    items = [
        ("Flow Open-Loop", m["flow_openloop_mae"], "#94A3B8"),
        ("Ours PV (Puffin)", m["ours_pv_1hz_mae"], "#0891B2"),
        ("HW Raw Accel", m["raw_accel_mae"], "#CBD5E1"),
        ("HW Mahony (2008)", m["mahony_mae"], "#F59E0B"),
        ("HW Gated-CF", m["gated_cf_mae"], "#FBBF24"),
        ("HW Madgwick (2011)", m["madgwick_mae"], "#EA580C"),
        ("Ours VI + Puffin", m["ours_vi_1hz_mae"], "#2563EB"),
        ("HW VQF 200 Hz", m["vqf_200hz_raw_mae"], "#7C3AED"),
        ("Ours VI + GeoCalib", m["geocalib_vi_1hz_mae"], "#DC2626"),
    ]
    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    cols = [x[2] for x in items]
    y = np.arange(len(items))
    bars = ax2.barh(y, vals, color=cols, height=0.66, edgecolor="#1E293B", lw=0.6)
    ax2.set_xscale("log")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0.5, 160)
    ax2.set_xlabel("2-Seq Mean 6-DoF Tilt MAE (deg, Log Scale) ↓")
    ax2.set_title("(c) TUM-VI 2-Seq Mean (5,048 Frames, Zero-Retuning)", fontweight="bold", pad=6)
    ax2.grid(True, axis="x", ls="--", alpha=0.32)
    for b, v in zip(bars, vals):
        ax2.text(v * 1.12, b.get_y() + b.get_height() / 2.0, f"{v:.2f}°", va="center", ha="left", fontsize=7.7, fontweight="bold")

    out_png = ROOT / "fig_sci_tumvi_4th_platform.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved polished {out_png.name}", flush=True)


if __name__ == "__main__":
    main()
