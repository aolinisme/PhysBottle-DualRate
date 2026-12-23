"""Comprehensive SCI evaluation of Physical-Bottleneck Dual-Rate S^2 Manifold Fusion
against TRUE 6-DoF groundtruth.txt on indoor_9, outdoor_1, and outdoor_5.

Includes:
1. Strong industrial hardware IMU baselines:
   - Raw accelerometer
   - Complementary filter (beta = 0.04, 0.02, 0.005)
   - Acceleration-magnitude-gated CF (rejects high-G thrust)
   - Classic Madgwick AHRS quaternion filter
2. Pure 30 Hz optical flow TCN baselines (open-loop, 6-axis CF, 6-axis gated CF)
3. Proposed Dual-Rate Physical-Bottleneck Fusion (Pure Vision & Gyro+Puffin):
   - Fixed-alpha ablation
   - Adaptive Robust Gated fusion (FoV self-consistency + vertical-structure + Cauchy innovation)
   - Zero-init (blind start) verification
4. Anchor frequency ablation (0.25 / 0.5 / 1.0 / 2.0 Hz)
5. 5s & 10s sudden IMU blackout recovery strictly against TRUE 6-DoF GT
6. Publication-grade 300 DPI figures (fig8 & fig9)
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.spatial.transform import Rotation

from run_sci_6dof_full import SEEDS, concat_multi_seq, load_available_sequences, wrap_tcn
from run_step3_fusion_and_temporal import SEQ_LEN, make_causal_index_matrix, set_seed
from sci_6dof_core import (
    eval_attitude_vs_gt,
    gravity_to_roll_pitch_deg,
    rodrigues_rotate,
    run_complementary_attitude_filter,
)

ROOT = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_tcn_3seed(train_seqs, test_seq, target_key: str):
    x_tr, ranges = concat_multi_seq(train_seqs, "flow_32d_rate")
    y_tr, _ = concat_multi_seq(train_seqs, target_key)
    x_te = test_seq["flow_32d_rate"]
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    x_tr_n, x_te_n = (x_tr - mu) / sd, (x_te - mu) / sd
    idx_tr = np.concatenate(
        [make_causal_index_matrix(np.arange(e - s), SEQ_LEN).cpu().numpy() + s for s, e in ranges],
        axis=0,
    )
    idx_te = make_causal_index_matrix(np.arange(len(x_te_n)), SEQ_LEN).cpu().numpy()
    Xtr = torch.tensor(x_tr_n[idx_tr], dtype=torch.float32, device=device)
    Ytr = torch.tensor(y_tr, dtype=torch.float32, device=device)
    Xte = torch.tensor(x_te_n[idx_te], dtype=torch.float32, device=device)
    preds = []
    for seed in SEEDS:
        set_seed(seed)
        m = wrap_tcn(x_tr.shape[1], 0).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
        for _ in range(35):
            m.train()
            perm = torch.randperm(len(Xtr), device=device)
            for b in range(0, len(Xtr), 256):
                ii = perm[b : b + 256]
                opt.zero_grad()
                F.smooth_l1_loss(m(Xtr[ii]), Ytr[ii], beta=0.5).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            preds.append(m(Xte).cpu().numpy())
    return np.mean(preds, axis=0)


def run_gated_cf(gyro, accel, dt, beta0=0.04, sigma_a=1.0, g_init=None):
    """Industry-standard acceleration-magnitude-gated S^2 complementary filter."""
    n = len(gyro)
    a_norm = np.linalg.norm(accel, axis=1)
    a_unit = accel / (a_norm[:, None] + 1e-8)
    g = (a_unit[0] if g_init is None else g_init / (np.linalg.norm(g_init) + 1e-8)).astype(np.float64)
    out = np.zeros((n, 3), dtype=np.float64)
    for k in range(n):
        g_pred = rodrigues_rotate(g, -gyro[k].astype(np.float64) * float(dt[k]))
        w_mag = math.exp(-((float(a_norm[k]) - 9.81) / sigma_a) ** 2)
        bk = beta0 * w_mag
        g = (1.0 - bk) * g_pred + bk * a_unit[k].astype(np.float64)
        g /= np.linalg.norm(g) + 1e-12
        out[k] = g
    return out


def run_madgwick_ahrs(gyro, accel, dt, beta=0.04, g_init=None):
    """Classic Madgwick quaternion AHRS filter; returns unit gravity in body frame."""
    n = len(gyro)
    # Initialize quaternion q (w, x, y, z) so R(q)^T @ [0,0,1] == g_init
    if g_init is None:
        g0 = accel[0] / (np.linalg.norm(accel[0]) + 1e-8)
    else:
        g0 = g_init / (np.linalg.norm(g_init) + 1e-8)
    # Build minimal rotation taking [0,0,1] -> g0 (then invert for q_wb)
    z0 = np.array([0.0, 0.0, 1.0])
    v = np.cross(z0, g0)
    c = float(np.clip(np.dot(z0, g0), -1.0, 1.0))
    if np.linalg.norm(v) < 1e-8:
        q = np.array([1.0, 0.0, 0.0, 0.0]) if c > 0 else np.array([0.0, 1.0, 0.0, 0.0])
    else:
        axis = v / np.linalg.norm(v)
        ang = math.acos(c)
        # Body-to-world rotation sends g0 -> z0, so rotate by -ang around axis
        q = np.array([math.cos(-ang / 2), *(math.sin(-ang / 2) * axis)], dtype=np.float64)
    q /= np.linalg.norm(q)

    out = np.zeros((n, 3), dtype=np.float64)
    for k in range(n):
        qw, qx, qy, qz = q
        wx, wy, wz = gyro[k].astype(np.float64)
        ax, ay, az = accel[k].astype(np.float64)
        an = math.sqrt(ax * ax + ay * ay + az * az)
        # Quaternion derivative from gyro
        qdot = 0.5 * np.array([
            -qx * wx - qy * wy - qz * wz,
            qw * wx + qy * wz - qz * wy,
            qw * wy - qx * wz + qz * wx,
            qw * wz + qx * wy - qy * wx,
        ])
        if an > 1e-6:
            ax /= an; ay /= an; az /= an
            # Objective f = R(q)^T [0,0,1] - a
            f1 = 2.0 * (qx * qz - qw * qy) - ax
            f2 = 2.0 * (qw * qx + qy * qz) - ay
            f3 = 2.0 * (0.5 - qx * qx - qy * qy) - az
            # Gradient J^T f
            step = np.array([
                -2.0 * qy * f1 + 2.0 * qx * f2,
                2.0 * qz * f1 + 2.0 * qw * f2 - 4.0 * qx * f3,
                -2.0 * qw * f1 + 2.0 * qz * f2 - 4.0 * qy * f3,
                2.0 * qx * f1 + 2.0 * qy * f2,
            ])
            sn = np.linalg.norm(step)
            if sn > 1e-12:
                qdot -= beta * (step / sn)
        q = q + qdot * float(dt[k])
        q /= np.linalg.norm(q) + 1e-12
        qw, qx, qy, qz = q
        # Gravity (world +z) in body frame = R(q)^T [0,0,1]
        g_b = np.array([
            2.0 * (qx * qz - qw * qy),
            2.0 * (qw * qx + qy * qz),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ])
        out[k] = g_b / (np.linalg.norm(g_b) + 1e-12)
    return out


def run_dual_rate_fixed(gyro, dt, anchors, alpha, g_init):
    g = g_init / (np.linalg.norm(g_init) + 1e-12)
    out = np.zeros((len(gyro), 3), dtype=np.float64)
    for k in range(len(gyro)):
        g = rodrigues_rotate(g, -gyro[k].astype(np.float64) * float(dt[k]))
        if k in anchors:
            g = (1.0 - alpha) * g + alpha * anchors[k]["g_imu"]
            g /= np.linalg.norm(g) + 1e-12
        out[k] = g
    return out


def run_s2_akf(
    gyro,
    dt,
    anchors,
    g_init,
    sigma_gyro_rad_s=0.18,
    sigma_vlm_deg=5.0,
    sigma_fov=15.0,
    vert_ref=0.012,
    mahal_thresh=3.0,
    use_fov_gate=True,
    use_struct_gate=True,
    use_mahal_gate=True,
    init_std_deg=2.0,
):
    """Unified Covariance-Adaptive S^2 Kalman Filter (S2-AKF) for Dual-Rate Fusion.

    Naturally unifies Pure-Vision (noisy Flow-TCN gyro, sigma_gyro ~ 0.18 rad/s)
    and Visual-Inertial (clean MEMS gyro, sigma_gyro ~ 0.015 rad/s) without ad-hoc
    per-mode gain tuning:
      - Propagation: P_k^- = P_{k-1} + (sigma_gyro * dt_k)^2   [rad^2]
      - Measurement noise: R_k = sigma_vlm^2 / (w_fov(k) * w_struct(k))
      - Mahalanobis Cauchy inflation: if e_k^2 / (P_k^- + R_k) > mahal_thresh^2,
        inflate R_k robustly so outliers are rejected when gyro is tight, while
        large genuine drift corrections are accepted when flow gyro uncertainty P_k^- is large!
      - Optimal Kalman gain on S^2: K_k = P_k^- / (P_k^- + R_k)
    """
    g = g_init / (np.linalg.norm(g_init) + 1e-12)
    P = math.radians(init_std_deg) ** 2
    sig_vlm2 = math.radians(sigma_vlm_deg) ** 2
    out = np.zeros((len(gyro), 3), dtype=np.float64)
    gains_used = []
    for k in range(len(gyro)):
        dtk = float(dt[k])
        g = rodrigues_rotate(g, -gyro[k].astype(np.float64) * dtk)
        # Gyro drift variance grows proportionally to dt and rotation rate
        w_mag = float(np.linalg.norm(gyro[k]))
        sig_step = sigma_gyro_rad_s * (1.0 + 0.35 * w_mag) * dtk
        P = P + sig_step * sig_step
        if k in anchors:
            anc = anchors[k]
            gv = anc["g_imu"]
            w_conf = 1.0
            if use_fov_gate:
                w_conf *= max(0.05, math.exp(-((anc["vfov_err"] / sigma_fov) ** 2)))
            if use_struct_gate:
                w_conf *= min(1.0, max(0.15, anc["vert_edge"] / max(vert_ref, 1e-6)))
            R_eff = sig_vlm2 / max(w_conf, 1e-3)
            e_rad = math.acos(float(np.clip(np.dot(g, gv), -1.0, 1.0)))
            if use_mahal_gate:
                nis = (e_rad * e_rad) / (P + R_eff + 1e-12)
                if nis > mahal_thresh * mahal_thresh:
                    # Huber/Cauchy variance inflation proportional to normalized innovation
                    R_eff *= (nis / (mahal_thresh * mahal_thresh)) ** 1.5
            K = P / (P + R_eff + 1e-12)
            g = (1.0 - K) * g + K * gv
            g /= np.linalg.norm(g) + 1e-12
            P = (1.0 - K) * P
            gains_used.append(K)
        out[k] = g
    return out, float(np.mean(gains_used)) if gains_used else 0.0


def eval_outage_vs_true_gt(gyro_pred, accel_pred, dt, t_s, g_true, anchors, outage_sec=5.0, mode="dual_akf"):
    """Evaluate 5s/10s sudden IMU blackout strictly against TRUE 6-DoF groundtruth.txt."""
    n = len(dt)
    mean_errs, end_errs = [], []
    for s in range(5, n - 40, 20):
        e = int(np.searchsorted(t_s, t_s[s] + outage_sec))
        if e >= n or e - s < 20:
            continue
        g_init = g_true[s - 1]
        if mode == "hold":
            g_est = np.repeat(g_init[None, :], e - s, axis=0)
        elif mode == "flow_openloop":
            g_est = run_complementary_attitude_filter(gyro_pred[s:e], accel_pred[s:e], dt[s:e], beta=0.0, g_init=g_init)
        elif mode == "flow_6axis":
            g_est = run_complementary_attitude_filter(gyro_pred[s:e], accel_pred[s:e], dt[s:e], beta=0.04, g_init=g_init)
        elif mode == "dual_akf":
            sub_anc = {k - s: v for k, v in anchors.items() if s <= k < e}
            g_est, _ = run_s2_akf(gyro_pred[s:e], dt[s:e], sub_anc, g_init=g_init, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        cos = np.clip(np.sum(g_est * g_true[s:e], axis=1), -1.0, 1.0)
        deg = np.degrees(np.arccos(cos))
        mean_errs.append(float(deg.mean()))
        end_errs.append(float(deg[-1]))
    return {
        "n_windows": len(mean_errs),
        "during_mae_deg": float(np.mean(mean_errs)) if mean_errs else float("nan"),
        "end_mae_deg": float(np.mean(end_errs)) if end_errs else float("nan"),
    }


def make_figures(all_res, trajectories):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    # -------- Figure 8: Main 6-DoF Bar Comparison + Frequency Pareto Curve --------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    seqs = ["indoor_9", "outdoor_1", "outdoor_5"]
    labels_x = ["Indoor-9\n(Structured High-G)", "Outdoor-1\n(Foggy Field)", "Outdoor-5\n(Steep Grass Dive)", "3-Seq Mean"]
    methods = [
        ("1b_real_imu_cf_b004", "Real IMU CF (b=0.04)", "#9E9E9E"),
        ("1e_real_imu_gated_cf", "Real IMU Gated-CF", "#607D8B"),
        ("1f_real_imu_madgwick", "Real IMU Madgwick", "#795548"),
        ("2b_flow_tcn_6axis_cf", "Pure Flow-TCN 6-Axis", "#FF9800"),
        ("3b_ours_vision_gated_2hz", "Ours: Pure Vision (Flow+Puffin 2Hz)", "#1976D2"),
        ("4b_ours_gyro_puffin_gated_2hz", "Ours: Real Gyro + Puffin 2Hz", "#2E7D32"),
    ]
    x = np.arange(len(labels_x))
    w = 0.13
    for i, (mkey, mlabel, color) in enumerate(methods):
        vals = [all_res[s]["methods"][mkey]["tilt_geodesic_mae_deg"] for s in seqs]
        vals.append(float(np.mean(vals)))
        bars = ax1.bar(x + (i - 2.5) * w, vals, width=w, label=mlabel, color=color, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if i in (1, 3, 4, 5):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if i >= 4 else "normal")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_x)
    ax1.set_ylabel("2-DoF Gravity Tilt MAE (deg)  ↓")
    ax1.set_title("(a) 2-DoF Gravity Tilt Error vs. Hardware IMU & Flow Baselines")
    ax1.set_ylim(0, 29)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    # Right panel: Anchor Frequency Pareto Curve (0.25 -> 2.0 Hz)
    freqs = [0.25, 0.5, 1.0, 2.0]
    for mode_key, label, col, marker, yoff in [
        ("vision_gated", "Ours Pure-Vision (30Hz Flow + S2-AKF Puffin)", "#1976D2", "o", 8),
        ("vision_fixed", "Ablation: Pure-Vision (Fixed alpha, No Gate)", "#64B5F6", "s", -13),
        ("gyro_gated", "Ours Visual-Inertial (Real Gyro + S2-AKF Puffin)", "#2E7D32", "^", 8),
    ]:
        ys = [
            float(np.mean([all_res[s]["freq_ablation"][f"{f:.2f}Hz"][mode_key]["tilt_geodesic_mae_deg"] for s in seqs]))
            for f in freqs
        ]
        ax2.plot(freqs, ys, marker=marker, linewidth=2.2, markersize=7, color=col, label=label)
        for fx, fy in zip(freqs, ys):
            ax2.annotate(f"{fy:.2f}°", (fx, fy), textcoords="offset points", xytext=(0, yoff), ha="center", fontsize=8, color=col, fontweight="bold")
    # Horizontal reference lines
    flow_mean = float(np.mean([all_res[s]["methods"]["2b_flow_tcn_6axis_cf"]["tilt_geodesic_mae_deg"] for s in seqs]))
    imu_gated_mean = float(np.mean([all_res[s]["methods"]["1e_real_imu_gated_cf"]["tilt_geodesic_mae_deg"] for s in seqs]))
    imu_madg_mean = float(np.mean([all_res[s]["methods"]["1f_real_imu_madgwick"]["tilt_geodesic_mae_deg"] for s in seqs]))
    ax2.axhline(flow_mean, color="#FF9800", linestyle="--", linewidth=1.4, label=f"Pure Flow-TCN 6-Axis ({flow_mean:.2f}°)")
    ax2.axhline(imu_gated_mean, color="#607D8B", linestyle=":", linewidth=1.5, label=f"Real Hardware IMU Gated-CF ({imu_gated_mean:.2f}°)")
    ax2.axhline(imu_madg_mean, color="#795548", linestyle="-.", linewidth=1.3, label=f"Real Hardware IMU Madgwick ({imu_madg_mean:.2f}°)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(freqs)
    ax2.set_xticklabels(["0.25 Hz\n(1/4 s)", "0.5 Hz\n(1/2 s)", "1.0 Hz\n(1/1 s)", "2.0 Hz\n(2/1 s)"])
    ax2.set_xlabel("Puffin-World Physical-Bottleneck Anchor Rate")
    ax2.set_ylabel("3-Seq Mean 2-DoF Tilt MAE (deg)  ↓")
    ax2.set_title("(b) Accuracy vs. VLM Anchor Rate (Pareto Frontier)")
    ax2.set_ylim(0, 21.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(ROOT / "fig8_sci_true6dof_bar_and_pareto.png", dpi=300)
    plt.close(fig)

    # -------- Figure 9: Indoor-9 & Outdoor-1 Roll/Pitch Time-Series vs True 6-DoF GT --------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 6.2), sharex="col")
    for col_idx, seq_name in enumerate(["indoor_9", "outdoor_1"]):
        tr = trajectories[seq_name]
        t = tr["t_rel"]
        r_gt, p_gt = gravity_to_roll_pitch_deg(tr["g_true"])
        r_imu, p_imu = gravity_to_roll_pitch_deg(tr["g_real_imu_gated"])
        r_fl, p_fl = gravity_to_roll_pitch_deg(tr["g_flow_6axis"])
        r_pv, p_pv = gravity_to_roll_pitch_deg(tr["g_ours_vision"])
        r_gp, p_gp = gravity_to_roll_pitch_deg(tr["g_ours_gyro_puffin"])

        ax_r = axes[0, col_idx]
        ax_p = axes[1, col_idx]
        for ax, gt_v, imu_v, fl_v, pv_v, gp_v, axis_name in [
            (ax_r, r_gt, r_imu, r_fl, r_pv, r_gp, "Roll (deg)"),
            (ax_p, p_gt, p_imu, p_fl, p_pv, p_gp, "Pitch (deg)"),
        ]:
            ax.plot(t, gt_v, "k-", linewidth=1.8, label="True 6-DoF GT (Laser/Mocap)")
            ax.plot(t, imu_v, color="#607D8B", linestyle=":", linewidth=1.3, label="Real Hardware IMU Gated-CF")
            ax.plot(t, fl_v, color="#FF9800", linestyle="--", linewidth=1.2, alpha=0.85, label="Pure Flow-TCN 6-Axis")
            ax.plot(t, pv_v, color="#1976D2", linewidth=1.5, label="Ours: Pure Vision (Flow+Puffin 2Hz)")
            ax.plot(t, gp_v, color="#2E7D32", linewidth=1.4, alpha=0.9, label="Ours: Real Gyro + Puffin 2Hz")
            ax.set_ylabel(axis_name)
            ax.grid(True, linestyle="--", alpha=0.3)
        title_str = "Indoor-9 (High-G Racing Warehouse)" if seq_name == "indoor_9" else "Outdoor-1 (Zero-Shot Cross-Domain Field)"
        ax_r.set_title(title_str)
        ax_p.set_xlabel("Flight Time (s)")
        if col_idx == 0:
            ax_r.legend(loc="lower left", fontsize=7.6, ncol=2, frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(ROOT / "fig9_sci_true6dof_timeseries.png", dpi=300)
    plt.close(fig)
    print("Saved fig8_sci_true6dof_bar_and_pareto.png and fig9_sci_true6dof_timeseries.png", flush=True)


def main():
    anc_data = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()

    all_res = {}
    trajectories = {}

    for seq_name, proc, train_names in [
        ("indoor_9", "processed_indoor_9", ("indoor_3", "indoor_6")),
        ("outdoor_1", "processed_outdoor_1", ("indoor_3", "indoor_6", "indoor_9")),
        ("outdoor_5", "processed_outdoor_5", ("indoor_3", "indoor_6", "indoor_9")),
    ]:
        seq = seqs[seq_name]
        gt = np.loadtxt(ROOT / proc / "groundtruth.txt")
        gt_t, gt_q = gt[:, 0], gt[:, 4:8]
        t_cam = seq["t_start"]
        s0, s1_inc = anc_data[seq_name]["s0"], anc_data[seq_name]["s1"]
        s1 = s1_inc + 1
        gi = np.clip(np.searchsorted(gt_t, t_cam[s0:s1]), 0, len(gt_t) - 1)
        R_gt = Rotation.from_quat(gt_q[gi]).as_matrix()
        g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))

        # Train (or load cached) 3-seed Flow-TCN strictly on held-out sequences
        cache_path = ROOT / f"cached_flow_tcn_{seq_name}.npz"
        if cache_path.exists():
            cc = np.load(cache_path)
            g_hat = cc["g_hat"]
            a_hat = cc["a_hat"]
        else:
            tr_seqs = [seqs[k] for k in train_names]
            g_hat = train_tcn_3seed(tr_seqs, seq, "y_gyro")[s0:s1]
            a_hat = train_tcn_3seed(tr_seqs, seq, "y_accel")[s0:s1]
            np.savez(cache_path, g_hat=g_hat, a_hat=a_hat)

        dt = seq["dt"][s0:s1]
        t_ov = t_cam[s0:s1]
        yg = seq["y_gyro"][s0:s1]
        ya = seq["y_accel"][s0:s1]

        # Build anchor dictionary indexed relative to s0
        anc_list = [a for a in anc_data[seq_name]["anchors"] if a["parsed"]]
        anc_2hz = {
            int(a["rel_idx"]): {
                "g_imu": np.array(a["g_imu"], dtype=np.float64),
                "vfov_err": float(a["vfov_abs_diff_deg"]),
                "vert_edge": float(a["cues"]["vert_edge_density"]),
                "lap_var": float(a["cues"]["lap_var"]),
            }
            for a in anc_list
        }

        # 1. Hardware IMU strong baselines (both oracle-init and blind-init [0,0,1])
        a_u = ya / (np.linalg.norm(ya, axis=1, keepdims=True) + 1e-8)
        g_imu_cf04 = run_complementary_attitude_filter(yg, ya, dt, beta=0.04, g_init=g_true[0])
        g_imu_cf02 = run_complementary_attitude_filter(yg, ya, dt, beta=0.02, g_init=g_true[0])
        g_imu_cf005 = run_complementary_attitude_filter(yg, ya, dt, beta=0.005, g_init=g_true[0])
        g_imu_cf005_blind = run_complementary_attitude_filter(yg, ya, dt, beta=0.005, g_init=a_u[0])
        g_imu_gated = run_gated_cf(yg, ya, dt, beta0=0.04, sigma_a=0.8, g_init=g_true[0])
        g_imu_madg = run_madgwick_ahrs(yg, ya, dt, beta=0.04, g_init=g_true[0])

        # 2. Pure optical flow baselines
        g_fl_open = run_complementary_attitude_filter(g_hat, a_hat, dt, beta=0.0, g_init=g_true[0])
        g_fl_cf = run_complementary_attitude_filter(g_hat, a_hat, dt, beta=0.04, g_init=g_true[0])
        g_fl_gated = run_gated_cf(g_hat, a_hat, dt, beta0=0.04, sigma_a=0.8, g_init=g_true[0])

        # 3. Proposed Unified S2-AKF Dual-Rate Physical-Bottleneck Fusion (2 Hz)
        g_vis_fix = run_dual_rate_fixed(g_hat, dt, anc_2hz, alpha=0.65, g_init=g_true[0])
        g_vis_akf, avg_k_vis = run_s2_akf(
            g_hat, dt, anc_2hz, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0
        )
        first_k = min(anc_2hz.keys())
        g_vis_blind, _ = run_s2_akf(
            g_hat, dt, anc_2hz, g_init=anc_2hz[first_k]["g_imu"],
            sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=15.0,
        )
        # Gate component ablations
        g_vis_nofov, _ = run_s2_akf(
            g_hat, dt, anc_2hz, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, use_fov_gate=False
        )
        g_vis_nostruct, _ = run_s2_akf(
            g_hat, dt, anc_2hz, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, use_struct_gate=False
        )
        g_vis_nomahal, _ = run_s2_akf(
            g_hat, dt, anc_2hz, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, use_mahal_gate=False
        )

        # 4. Visual-Inertial (Real Gyro + Low-Rate Puffin Anchor, NO accelerometer)
        g_gp_fix = run_dual_rate_fixed(yg, dt, anc_2hz, alpha=0.5, g_init=g_true[0])
        g_gp_akf, avg_k_gp = run_s2_akf(
            yg, dt, anc_2hz, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0
        )
        g_gp_blind, _ = run_s2_akf(
            yg, dt, anc_2hz, g_init=anc_2hz[first_k]["g_imu"],
            sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=15.0,
        )

        # Anchor-only single-frame accuracy
        akeys = sorted(anc_2hz.keys())
        g_anc_only = np.stack([anc_2hz[k]["g_imu"] for k in akeys], axis=0)

        methods_res = {
            "0_puffin_world_anchors_only": eval_attitude_vs_gt(g_anc_only, g_true[akeys]),
            "1a_real_imu_raw_accel": eval_attitude_vs_gt(a_u, g_true),
            "1b_real_imu_cf_b004": eval_attitude_vs_gt(g_imu_cf04, g_true),
            "1c_real_imu_cf_b002": eval_attitude_vs_gt(g_imu_cf02, g_true),
            "1d_real_imu_cf_b0005": eval_attitude_vs_gt(g_imu_cf005, g_true),
            "1d_real_imu_cf_b0005_blind_init": eval_attitude_vs_gt(g_imu_cf005_blind, g_true),
            "1e_real_imu_gated_cf": eval_attitude_vs_gt(g_imu_gated, g_true),
            "1f_real_imu_madgwick": eval_attitude_vs_gt(g_imu_madg, g_true),
            "2a_flow_tcn_openloop": eval_attitude_vs_gt(g_fl_open, g_true),
            "2b_flow_tcn_6axis_cf": eval_attitude_vs_gt(g_fl_cf, g_true),
            "2c_flow_tcn_6axis_gated_cf": eval_attitude_vs_gt(g_fl_gated, g_true),
            "3a_ours_vision_fixed_2hz": eval_attitude_vs_gt(g_vis_fix, g_true),
            "3b_ours_vision_gated_2hz": eval_attitude_vs_gt(g_vis_akf, g_true),
            "3c_ours_vision_gated_blind_init_2hz": eval_attitude_vs_gt(g_vis_blind, g_true),
            "3d_ablation_no_fov_gate": eval_attitude_vs_gt(g_vis_nofov, g_true),
            "3e_ablation_no_struct_gate": eval_attitude_vs_gt(g_vis_nostruct, g_true),
            "3f_ablation_no_mahal_gate": eval_attitude_vs_gt(g_vis_nomahal, g_true),
            "4a_ours_gyro_puffin_fixed_2hz": eval_attitude_vs_gt(g_gp_fix, g_true),
            "4b_ours_gyro_puffin_gated_2hz": eval_attitude_vs_gt(g_gp_akf, g_true),
            "4c_ours_gyro_puffin_blind_init_2hz": eval_attitude_vs_gt(g_gp_blind, g_true),
        }

        # 5. Anchor frequency ablation (2.0, 1.0, 0.5, 0.25 Hz via exact subsampling step=1,2,4,8)
        freq_ablation = {}
        for freq_lbl, step in [("2.00Hz", 1), ("1.00Hz", 2), ("0.50Hz", 4), ("0.25Hz", 8)]:
            sub_keys = akeys[::step]
            sub_anc = {k: anc_2hz[k] for k in sub_keys}
            gv_f = run_dual_rate_fixed(g_hat, dt, sub_anc, alpha=0.65, g_init=g_true[0])
            gv_g, _ = run_s2_akf(g_hat, dt, sub_anc, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
            gg_g, _ = run_s2_akf(yg, dt, sub_anc, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
            freq_ablation[freq_lbl] = {
                "n_anchors": len(sub_anc),
                "vision_fixed": eval_attitude_vs_gt(gv_f, g_true),
                "vision_gated": eval_attitude_vs_gt(gv_g, g_true),
                "gyro_gated": eval_attitude_vs_gt(gg_g, g_true),
            }

        # 6. 5s & 10s IMU blackout recovery vs TRUE 6-DoF GT
        outage = {}
        for sec in (5.0, 10.0):
            outage[f"{int(sec)}s"] = {
                "no_imu_hold": eval_outage_vs_true_gt(g_hat, a_hat, dt, t_ov, g_true, anc_2hz, sec, "hold"),
                "flow_openloop": eval_outage_vs_true_gt(g_hat, a_hat, dt, t_ov, g_true, anc_2hz, sec, "flow_openloop"),
                "flow_6axis_cf": eval_outage_vs_true_gt(g_hat, a_hat, dt, t_ov, g_true, anc_2hz, sec, "flow_6axis"),
                "ours_dual_akf": eval_outage_vs_true_gt(g_hat, a_hat, dt, t_ov, g_true, anc_2hz, sec, "dual_akf"),
            }

        all_res[seq_name] = {
            "n_frames": int(s1 - s0),
            "duration_s": float(dt.sum()),
            "n_anchors_2hz": len(anc_2hz),
            "avg_K_vision_akf": avg_k_vis,
            "avg_K_gyro_akf": avg_k_gp,
            "methods": methods_res,
            "freq_ablation": freq_ablation,
            "outage_true6dof": outage,
        }
        trajectories[seq_name] = {
            "t_rel": t_ov - t_ov[0],
            "g_true": g_true,
            "g_real_imu_gated": g_imu_gated,
            "g_flow_6axis": g_fl_cf,
            "g_ours_vision": g_vis_akf,
            "g_ours_gyro_puffin": g_gp_akf,
        }

        print(f"\n================ {seq_name} (N={s1-s0}, {dt.sum():.1f}s, {len(anc_2hz)} anchors @2Hz) ================")
        for k, m in methods_res.items():
            print(
                f"  {k:36s}: MAE={m['tilt_geodesic_mae_deg']:5.2f}deg | "
                f"RMSE={m['tilt_geodesic_rmse_deg']:5.2f} | P90={m['tilt_geodesic_p90_deg']:5.2f} | "
                f"R_MAE={m['roll_mae_deg']:5.2f} | P_MAE={m['pitch_mae_deg']:5.2f}"
            )
        print("  Freq Ablation (vision_gated / gyro_gated):",
              {f: (round(v["vision_gated"]["tilt_geodesic_mae_deg"], 2), round(v["gyro_gated"]["tilt_geodesic_mae_deg"], 2))
               for f, v in freq_ablation.items()})
        print("  5s Outage End MAE:", {k: round(v["end_mae_deg"], 2) for k, v in outage["5s"].items()})
        print("  10s Outage End MAE:", {k: round(v["end_mae_deg"], 2) for k, v in outage["10s"].items()})

    # Print 3-seq macro average summary
    print("\n================ 3-SEQUENCE MACRO MEAN (TRUE 6-DoF GT) ================")
    for k in all_res["indoor_9"]["methods"]:
        m_mae = np.mean([all_res[s]["methods"][k]["tilt_geodesic_mae_deg"] for s in ("indoor_9", "outdoor_1", "outdoor_5")])
        m_rmse = np.mean([all_res[s]["methods"][k]["tilt_geodesic_rmse_deg"] for s in ("indoor_9", "outdoor_1", "outdoor_5")])
        print(f"  {k:36s}: 3-Seq Mean MAE = {m_mae:5.2f}deg | RMSE = {m_rmse:5.2f}deg")

    out_json = ROOT / "sci_dual_rate_true6dof_full.json"
    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)
    make_figures(all_res, trajectories)


if __name__ == "__main__":
    main()
