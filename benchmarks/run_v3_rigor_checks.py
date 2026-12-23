"""v3 Reviewer-Defense Rigor Checks:
1. Complete 100% Blind-Init vs Aligned-Init audit across ALL 9 sequences (UZH, EuRoC, KITTI)
   in BOTH Pure-Vision and Visual-Inertial S^2-AKF modes (plus Blind-Init baselines).
2. Zero-GT Pseudo-Label Trained PhysBottle-Adapter (3 seeds) vs Laser-GT-Supervised Adapter
   (3 seeds) on UZH indoor_9 chrono split and zero-shot indoor_9 -> outdoor_1 / outdoor_5.
   Uses offline bidirectional (forward-backward) S^2-AKF Zero-GT smoothing + high-confidence
   Puffin anchors ONLY (0% ground-truth labels!) to train the strictly causal 30.5K Adapter.
3. Exact numerical verification of S^2-AKF Mathematical Propositions 1-3:
   - Prop 2: Third-order bound between Chordal update and exact S^2 geodesic SLERP
   - Prop 3: Closed-form asynchronous Riccati steady-state variance bound & redescending NIS curve.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.spatial.transform import Rotation

from benchmark_vqf_mahony_9seqs import run_mahony_so3
from run_kitti_3seq_eval import load_kitti_sequence
from run_sci_6dof_full import SEEDS, load_available_sequences
from run_sci_dual_rate_full import run_gated_cf, run_madgwick_ahrs, run_s2_akf
from run_step3_fusion_and_temporal import SEQ_LEN, make_causal_index_matrix, set_seed
from sci_6dof_core import eval_attitude_vs_gt, rodrigues_rotate
from verify_physbottle_neural_adapter import PhysBottleAttitudeAdapter, build_seq_pack, slice_pack

ROOT = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_euroc_seq(seq_name: str):
    eu_dir = ROOT / f"euroc_{seq_name}/mav0"
    cam_rows = [l.strip().split(",") for l in (eu_dir / "cam0/data.csv").read_text().splitlines()[1:] if l.strip()]
    cam_ts_all = np.array([int(r[0]) for r in cam_rows], dtype=np.int64)
    imu = np.loadtxt(eu_dir / "imu0/data.csv", delimiter=",", skiprows=1)
    imu_ts, imu_g, imu_a = imu[:, 0].astype(np.int64), imu[:, 1:4], imu[:, 4:7]
    gt = np.loadtxt(eu_dir / "state_groundtruth_estimate0/data.csv", delimiter=",", skiprows=1)
    gt_ts, gt_q = gt[:, 0].astype(np.int64), gt[:, 4:8]

    valid = (cam_ts_all >= gt_ts[0]) & (cam_ts_all <= gt_ts[-1])
    cam_ts = cam_ts_all[valid]
    N = len(cam_ts)
    t_s = (cam_ts - cam_ts[0]) / 1e9
    dt = np.empty(N, dtype=np.float64); dt[0] = 0.05; dt[1:] = np.diff(t_s)

    win_n = 300
    search_end = min(len(imu_g), int(np.searchsorted(imu_ts, cam_ts[0] + int(45e9))))
    best_std, bw = 1e9, np.zeros(3)
    for j0 in range(0, max(1, search_end - win_n), 40):
        seg = imu_g[j0 : j0 + win_n]
        sv = float(seg.std(axis=0).max())
        if sv < best_std:
            best_std, bw = sv, seg.mean(axis=0)

    yg = np.zeros((N, 3)); ya = np.zeros((N, 3)); g_true = np.zeros((N, 3))
    for k in range(N):
        t0 = cam_ts[k - 1] if k > 0 else cam_ts[0] - int(5e7)
        t1 = cam_ts[k]
        i0 = int(np.searchsorted(imu_ts, t0, side="left"))
        i1 = int(np.searchsorted(imu_ts, t1, side="right"))
        if i1 <= i0:
            j = min(i0, len(imu_ts) - 1)
            yg[k] = imu_g[j] - bw
            ya[k] = imu_a[j]
        else:
            yg[k] = imu_g[i0:i1].mean(0) - bw
            ya[k] = imu_a[i0:i1].mean(0)
        jg = int(np.clip(np.searchsorted(gt_ts, t1), 0, len(gt_ts) - 1))
        qw, qx, qy, qz = gt_q[jg]
        R_wb = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        g_true[k] = R_wb.T @ np.array([0.0, 0.0, 1.0])
        g_true[k] /= np.linalg.norm(g_true[k]) + 1e-12

    flow_path = ROOT / ("euroc_v1_02_zeroshot_flow_gyro.npy" if seq_name == "V1_02_medium" else f"euroc_{seq_name}_zeroshot_flow_gyro.npy")
    anc_path = ROOT / ("euroc_v1_02_puffin_1hz_anchors.json" if seq_name == "V1_02_medium" else f"euroc_{seq_name}_puffin_1hz_anchors.json")
    anc_raw = json.loads(anc_path.read_text(encoding="utf-8"))["anchors"]
    anc = {
        int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
        for a in anc_raw if a.get("parsed", True)
    }
    return {"dt": dt, "yg": yg, "ya": ya, "g_true": g_true, "om_flow": np.load(flow_path), "anc": anc}


def run_blind_init_audit():
    print("=== 1. Complete Blind-Init vs Aligned-Init Audit (All 9 Sequences) ===", flush=True)
    out = {"uzh_fpv": {}, "euroc_mav": {}, "kitti_raw": {}}

    # --- UZH-FPV ---
    anc_uzh = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    for sname, proc in [("indoor_9", "processed_indoor_9"), ("outdoor_1", "processed_outdoor_1"), ("outdoor_5", "processed_outdoor_5")]:
        seq = seqs[sname]
        s0, s1 = anc_uzh[sname]["s0"], anc_uzh[sname]["s1"] + 1
        dt = seq["dt"][s0:s1].astype(np.float64)
        yg = seq["y_gyro"][s0:s1].astype(np.float64)
        ya = seq["y_accel"][s0:s1].astype(np.float64)
        om_flow = np.load(ROOT / f"cached_flow_tcn_{sname}.npz")["g_hat"].astype(np.float64)
        gt = np.loadtxt(ROOT / proc / "groundtruth.txt")
        gi = np.clip(np.searchsorted(gt[:, 0], seq["t_start"][s0:s1]), 0, len(gt) - 1)
        R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
        g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))
        anc_2hz = {
            int(a["rel_idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in anc_uzh[sname]["anchors"] if a["parsed"]
        }
        keys = sorted(anc_2hz.keys())
        g0_blind = anc_2hz[keys[0]]["g_imu"]
        g_pv_al, _ = run_s2_akf(om_flow, dt, anc_2hz, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_pv_bl, _ = run_s2_akf(om_flow, dt, anc_2hz, g_init=g0_blind, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=15.0)
        anc_05 = {k: anc_2hz[k] for k in keys[::4]}
        anc_025 = {k: anc_2hz[k] for k in keys[::8]}
        g_vi2_al, _ = run_s2_akf(yg, dt, anc_2hz, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_vi2_bl, _ = run_s2_akf(yg, dt, anc_2hz, g_init=g0_blind, sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi05_al, _ = run_s2_akf(yg, dt, anc_05, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_vi05_bl, _ = run_s2_akf(yg, dt, anc_05, g_init=g0_blind, sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi025_al, _ = run_s2_akf(yg, dt, anc_025, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_vi025_bl, _ = run_s2_akf(yg, dt, anc_025, g_init=g0_blind, sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=15.0)
        # Also Blind-Init Madgwick & Gated-CF (g_init=None -> accel[0])
        g_mad_bl = run_madgwick_ahrs(yg, ya, dt, beta=0.04, g_init=None)
        g_gcf_bl = run_gated_cf(yg, ya, dt, beta0=0.04, sigma_a=1.0, g_init=None)
        out["uzh_fpv"][sname] = {
            "pv_2hz_aligned": round(eval_attitude_vs_gt(g_pv_al, g_true)["tilt_geodesic_mae_deg"], 2),
            "pv_2hz_blind": round(eval_attitude_vs_gt(g_pv_bl, g_true)["tilt_geodesic_mae_deg"], 2),
            "vi_2hz_aligned": round(eval_attitude_vs_gt(g_vi2_al, g_true)["tilt_geodesic_mae_deg"], 2),
            "vi_2hz_blind": round(eval_attitude_vs_gt(g_vi2_bl, g_true)["tilt_geodesic_mae_deg"], 2),
            "vi_05hz_aligned": round(eval_attitude_vs_gt(g_vi05_al, g_true)["tilt_geodesic_mae_deg"], 2),
            "vi_05hz_blind": round(eval_attitude_vs_gt(g_vi05_bl, g_true)["tilt_geodesic_mae_deg"], 2),
            "vi_025hz_aligned": round(eval_attitude_vs_gt(g_vi025_al, g_true)["tilt_geodesic_mae_deg"], 2),
            "vi_025hz_blind": round(eval_attitude_vs_gt(g_vi025_bl, g_true)["tilt_geodesic_mae_deg"], 2),
            "madgwick_blind": round(eval_attitude_vs_gt(g_mad_bl, g_true)["tilt_geodesic_mae_deg"], 2),
            "gated_cf_blind": round(eval_attitude_vs_gt(g_gcf_bl, g_true)["tilt_geodesic_mae_deg"], 2),
        }
    out["uzh_fpv"]["mean_3seqs"] = {
        k: round(float(np.mean([out["uzh_fpv"][s][k] for s in ["indoor_9", "outdoor_1", "outdoor_5"]])), 2)
        for k in out["uzh_fpv"]["indoor_9"]
    }

    # --- EuRoC MAV ---
    for sname in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
        d = load_euroc_seq(sname)
        keys = sorted(d["anc"].keys())
        g0_blind = d["anc"][keys[0]]["g_imu"]
        anc_05 = {k: d["anc"][k] for k in keys[::2]}
        anc_025 = {k: d["anc"][k] for k in keys[::4]}
        g_pv_al, _ = run_s2_akf(d["om_flow"], d["dt"], d["anc"], g_init=d["g_true"][0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_pv_bl, _ = run_s2_akf(d["om_flow"], d["dt"], d["anc"], g_init=g0_blind, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi1_al, _ = run_s2_akf(d["yg"], d["dt"], d["anc"], g_init=d["g_true"][0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_vi1_bl, _ = run_s2_akf(d["yg"], d["dt"], d["anc"], g_init=g0_blind, sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi05_al, _ = run_s2_akf(d["yg"], d["dt"], anc_05, g_init=d["g_true"][0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_vi05_bl, _ = run_s2_akf(d["yg"], d["dt"], anc_05, g_init=g0_blind, sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi025_al, _ = run_s2_akf(d["yg"], d["dt"], anc_025, g_init=d["g_true"][0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_vi025_bl, _ = run_s2_akf(d["yg"], d["dt"], anc_025, g_init=g0_blind, sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=15.0)
        out["euroc_mav"][sname] = {
            "pv_1hz_aligned": round(eval_attitude_vs_gt(g_pv_al, d["g_true"])["tilt_geodesic_mae_deg"], 2),
            "pv_1hz_blind": round(eval_attitude_vs_gt(g_pv_bl, d["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_1hz_aligned": round(eval_attitude_vs_gt(g_vi1_al, d["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_1hz_blind": round(eval_attitude_vs_gt(g_vi1_bl, d["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_05hz_aligned": round(eval_attitude_vs_gt(g_vi05_al, d["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_05hz_blind": round(eval_attitude_vs_gt(g_vi05_bl, d["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_025hz_aligned": round(eval_attitude_vs_gt(g_vi025_al, d["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_025hz_blind": round(eval_attitude_vs_gt(g_vi025_bl, d["g_true"])["tilt_geodesic_mae_deg"], 2),
        }
    out["euroc_mav"]["mean_3seqs"] = {
        k: round(float(np.mean([out["euroc_mav"][s][k] for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]])), 2)
        for k in out["euroc_mav"]["V1_02_medium"]
    }

    # --- KITTI Raw ---
    calib_dir = ROOT / "kitti_drive_0009/calib/2011_09_26"
    for tag in ["drive_0009", "drive_0051", "drive_0056"]:
        p = load_kitti_sequence(tag, calib_dir)
        pw_raw = json.loads((ROOT / f"kitti_{tag}_puffin_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]
        anc = {
            int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in pw_raw if a.get("parsed", True)
        }
        keys = sorted(anc.keys())
        g0_blind = anc[keys[0]]["g_imu"]
        anc_05 = {k: anc[k] for k in keys[::2]}
        g_pv_al, _ = run_s2_akf(p["omega_vis_imu"], p["dt"], anc, g_init=p["g_true"][0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_pv_bl, _ = run_s2_akf(p["omega_vis_imu"], p["dt"], anc, g_init=g0_blind, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi1_al, _ = run_s2_akf(p["y_gyro"], p["dt"], anc, g_init=p["g_true"][0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_vi1_bl, _ = run_s2_akf(p["y_gyro"], p["dt"], anc, g_init=g0_blind, sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi05_al, _ = run_s2_akf(p["y_gyro"], p["dt"], anc_05, g_init=p["g_true"][0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=2.0)
        g_vi05_bl, _ = run_s2_akf(p["y_gyro"], p["dt"], anc_05, g_init=g0_blind, sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=15.0)
        out["kitti_raw"][tag] = {
            "pv_1hz_aligned": round(eval_attitude_vs_gt(g_pv_al, p["g_true"])["tilt_geodesic_mae_deg"], 2),
            "pv_1hz_blind": round(eval_attitude_vs_gt(g_pv_bl, p["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_1hz_aligned": round(eval_attitude_vs_gt(g_vi1_al, p["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_1hz_blind": round(eval_attitude_vs_gt(g_vi1_bl, p["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_05hz_aligned": round(eval_attitude_vs_gt(g_vi05_al, p["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vi_05hz_blind": round(eval_attitude_vs_gt(g_vi05_bl, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        }
    out["kitti_raw"]["mean_3seqs"] = {
        k: round(float(np.mean([out["kitti_raw"][s][k] for s in ["drive_0009", "drive_0051", "drive_0056"]])), 2)
        for k in out["kitti_raw"]["drive_0009"]
    }

    for dom in ["uzh_fpv", "euroc_mav", "kitti_raw"]:
        print(f"  [{dom}] mean_3seqs: {out[dom]['mean_3seqs']}", flush=True)
    return out


def run_bidirectional_zero_gt_smoother(gyro, dt, anchors, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0):
    """Offline 100% Zero-GT bidirectional (forward-backward) S^2-AKF smoother.
    Uses ONLY optical-flow gyro + Puffin anchors (ZERO ground-truth!) with future frames
    available during offline training to produce a denoised non-causal pseudo-target g_smooth.
    """
    N = len(gyro)
    keys = sorted(anchors.keys())
    g_fwd, _ = run_s2_akf(gyro, dt, anchors, g_init=anchors[keys[0]]["g_imu"], sigma_gyro_rad_s=sigma_gyro_rad_s, sigma_vlm_deg=sigma_vlm_deg, init_std_deg=15.0)
    # Reverse time: backward integration uses -gyro and reversed dt, reversed anchors
    gyro_rev = -gyro[::-1]
    dt_rev = np.empty(N, dtype=np.float64)
    dt_rev[0] = dt[-1]
    dt_rev[1:] = dt[::-1][:-1]
    anc_rev = {N - 1 - k: v for k, v in anchors.items()}
    g_bwd_rev, _ = run_s2_akf(gyro_rev, dt_rev, anc_rev, g_init=anchors[keys[-1]]["g_imu"], sigma_gyro_rad_s=sigma_gyro_rad_s, sigma_vlm_deg=sigma_vlm_deg, init_std_deg=15.0)
    g_bwd = g_bwd_rev[::-1]
    # Spherical midpoint on S^2 (chordal mean, normalized)
    g_smooth = g_fwd + g_bwd
    g_smooth /= np.linalg.norm(g_smooth, axis=1, keepdims=True) + 1e-12
    return g_smooth.astype(np.float32)


def run_zero_gt_adapter_ablation():
    print("\n=== 2. Zero-GT Pseudo-Label Adapter vs Laser-GT-Supervised Adapter (3 Seeds) ===", flush=True)
    anc_data = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    packs = {}
    for sname, proc in [("indoor_9", "processed_indoor_9"), ("outdoor_1", "processed_outdoor_1"), ("outdoor_5", "processed_outdoor_5")]:
        p = build_seq_pack(sname, proc, seqs, anc_data)
        seq = seqs[sname]
        s0, s1 = anc_data[sname]["s0"], anc_data[sname]["s1"] + 1
        dt = seq["dt"][s0:s1].astype(np.float64)
        om_flow = np.load(ROOT / f"cached_flow_tcn_{sname}.npz")["g_hat"].astype(np.float64)
        anc_2hz = {
            int(a["rel_idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in anc_data[sname]["anchors"] if a["parsed"]
        }
        # 100% Zero-GT offline bidirectional smoother target (no GT touched!)
        g_smooth_vis = run_bidirectional_zero_gt_smoother(om_flow, dt, anc_2hz, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        # Also build sparse anchor confidence mask for direct Puffin supervision
        n_f = len(dt)
        is_anc = np.zeros(n_f, dtype=np.float32)
        g_anc_arr = g_smooth_vis.copy()
        w_anc_arr = np.ones(n_f, dtype=np.float32) * 0.4  # smooth target weight
        for k, a in anc_2hz.items():
            if 0 <= k < n_f:
                wf = max(0.05, math.exp(-((a["vfov_err"] / 15.0) ** 2)))
                ws = min(1.0, max(0.15, a["vert_edge"] / 0.012))
                is_anc[k] = 1.0
                g_anc_arr[k] = a["g_imu"].astype(np.float32)
                w_anc_arr[k] = float(2.5 * wf * ws)
        p["g_pseudo_smooth"] = g_smooth_vis
        p["g_pseudo_mix"] = g_anc_arr
        p["w_pseudo"] = w_anc_arr
        packs[sname] = p
        ev_sm = eval_attitude_vs_gt(g_smooth_vis, p["g_true"])
        ev_ca = eval_attitude_vs_gt(p["g_fused"], p["g_true"])
        print(f"  [{sname}] Causal S2-AKF={ev_ca['tilt_geodesic_mae_deg']:.2f} deg | Offline Zero-GT Bidir-Smooth={ev_sm['tilt_geodesic_mae_deg']:.2f} deg", flush=True)

    def eval_adapter_mode(train_packs, test_pack, mode="laser_gt"):
        X_tr_list, G_tr_list, Yg_tr_list, W_tr_list = [], [], [], []
        for p in train_packs:
            idx = make_causal_index_matrix(np.arange(len(p["feat"])), SEQ_LEN).cpu().numpy()
            X_tr_list.append(p["feat"][idx])
            G_tr_list.append(p["g_fused"])
            if mode == "laser_gt":
                Yg_tr_list.append(p["g_true"])
                W_tr_list.append(np.ones(len(p["feat"]), dtype=np.float32))
            elif mode == "zero_gt_bidir":
                Yg_tr_list.append(p["g_pseudo_smooth"])
                W_tr_list.append(np.ones(len(p["feat"]), dtype=np.float32))
            elif mode == "zero_gt_mix":
                Yg_tr_list.append(p["g_pseudo_mix"])
                W_tr_list.append(p["w_pseudo"])
        X_tr = np.concatenate(X_tr_list, axis=0)
        G_tr = np.concatenate(G_tr_list, axis=0)
        Yg_tr = np.concatenate(Yg_tr_list, axis=0)
        W_tr = np.concatenate(W_tr_list, axis=0)

        idx_te = make_causal_index_matrix(np.arange(len(test_pack["feat"])), SEQ_LEN).cpu().numpy()
        X_te = test_pack["feat"][idx_te]
        G_te = test_pack["g_fused"]

        d_in = X_tr.shape[-1]
        mu = X_tr.reshape(-1, d_in).mean(0)
        sd = X_tr.reshape(-1, d_in).std(0) + 1e-6
        X_tr_n = torch.tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
        X_te_n = torch.tensor((X_te - mu) / sd, dtype=torch.float32, device=device)
        G_tr_t = torch.tensor(G_tr, dtype=torch.float32, device=device)
        G_te_t = torch.tensor(G_te, dtype=torch.float32, device=device)
        Yg_tr_t = torch.tensor(Yg_tr, dtype=torch.float32, device=device)
        W_tr_t = torch.tensor(W_tr, dtype=torch.float32, device=device)

        per_seed_mae, per_seed_p90, preds = [], [], []
        for seed in SEEDS:
            set_seed(seed)
            m = PhysBottleAttitudeAdapter(d_in=d_in, ch=48).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
            for _ in range(40):
                m.train()
                perm = torch.randperm(len(X_tr_n), device=device)
                for b in range(0, len(X_tr_n), 128):
                    ii = perm[b : b + 128]
                    opt.zero_grad()
                    gh = m(X_tr_n[ii], G_tr_t[ii])
                    loss_tgt = (W_tr_t[ii] * (1.0 - (gh * Yg_tr_t[ii]).sum(-1))).mean()
                    loss_reg = 0.05 * (1.0 - (gh * G_tr_t[ii]).sum(-1)).mean()
                    loss = loss_tgt + loss_reg
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sch.step()
            m.eval()
            with torch.no_grad():
                gp = m(X_te_n, G_te_t).cpu().numpy()
                preds.append(gp)
                ev = eval_attitude_vs_gt(gp, test_pack["g_true"])
                per_seed_mae.append(ev["tilt_geodesic_mae_deg"])
                per_seed_p90.append(ev["tilt_geodesic_p90_deg"])
        g_ens = np.mean(preds, axis=0)
        g_ens /= np.linalg.norm(g_ens, axis=1, keepdims=True) + 1e-8
        ev_ens = eval_attitude_vs_gt(g_ens, test_pack["g_true"])
        ev_bef = eval_attitude_vs_gt(test_pack["g_fused"], test_pack["g_true"])
        return {
            "before_mae": round(ev_bef["tilt_geodesic_mae_deg"], 2),
            "before_p90": round(ev_bef["tilt_geodesic_p90_deg"], 2),
            "after_mean": round(float(np.mean(per_seed_mae)), 2),
            "after_std": round(float(np.std(per_seed_mae)), 2),
            "after_ens": round(ev_ens["tilt_geodesic_mae_deg"], 2),
            "p90_mean": round(float(np.mean(per_seed_p90)), 2),
            "p90_std": round(float(np.std(per_seed_p90)), 2),
        }

    def slice_ext(p, s, e):
        return {k: (v[s:e] if isinstance(v, np.ndarray) else v) for k, v in p.items()}

    n_in = len(packs["indoor_9"]["feat"])
    tr_in = slice_ext(packs["indoor_9"], 0, int(0.55 * n_in))
    te_in = slice_ext(packs["indoor_9"], int(0.57 * n_in), n_in)

    res = {}
    for split_name, tr_ps, te_p in [
        ("indoor_9_chrono", [tr_in], te_in),
        ("cross_indoor9_to_outdoor1", [packs["indoor_9"]], packs["outdoor_1"]),
        ("cross_indoor9_to_outdoor5", [packs["indoor_9"]], packs["outdoor_5"]),
    ]:
        res[split_name] = {}
        for mode in ["laser_gt", "zero_gt_bidir", "zero_gt_mix"]:
            r = eval_adapter_mode(tr_ps, te_p, mode=mode)
            res[split_name][mode] = r
            print(f"  [{split_name} | {mode:14s}] {r['before_mae']:.2f} -> {r['after_mean']:.2f} +/- {r['after_std']:.2f} deg (ens {r['after_ens']:.2f}, P90 {r['before_p90']:.2f}->{r['p90_mean']:.2f})", flush=True)
    return res


def verify_mathematical_propositions():
    print("\n=== 3. Numerical Verification of S^2-AKF Propositions 2 & 3 ===", flush=True)
    # Prop 2: |theta_chordal(K, e) - K*e| vs cubic Taylor term (1/6)*|K(1-K)(1-2K)|*e^3
    es = np.linspace(0.0, math.radians(45.0), 451)
    Ks = np.linspace(0.0, 1.0, 101)
    max_ratio = 0.0
    max_err_at_15deg = 0.0
    for e in es[1:]:
        for K in Ks:
            # Chordal angle from g_pred=(1,0) to g_vlm=(cos e, sin e):
            # c = (1-K) + K cos e, s = K sin e -> theta_c = atan2(s, c)
            theta_c = math.atan2(K * math.sin(e), (1.0 - K) + K * math.cos(e))
            diff = abs(theta_c - K * e)
            # Leading Taylor term: theta_c - K*e = (1/6)*K*(1-K)*(1-2*K)*e^3 + O(e^5)
            cubic_coeff = abs(K * (1.0 - K) * (1.0 - 2.0 * K))
            if e <= math.radians(15.0) and diff > max_err_at_15deg:
                max_err_at_15deg = diff
            if cubic_coeff > 1e-6 and e <= math.radians(30.0):
                ratio = diff / ((1.0 / 6.0) * cubic_coeff * (e ** 3))
                if ratio > max_ratio:
                    max_ratio = ratio

    # Prop 3a: Riccati steady-state upper bound P_inf^- = 0.5*(Q_T + sqrt(Q_T^2 + 4*Q_T*R_max))
    # Compute analytical steady-state std for VI (sigma_gyro=0.02, w_typ=1.0, T=0.5..4.0s)
    riccati_table = {}
    R0 = math.radians(5.0) ** 2
    for rate_hz in [2.0, 1.0, 0.5, 0.25]:
        T = 1.0 / rate_hz
        # Assuming 30 Hz steps, Q_step = (sigma_gyro*(1+0.35*1.0)*dt)^2, N_steps = 30*T
        dt_step = 1.0 / 30.0
        n_steps = int(round(30 * T))
        Q_T = n_steps * ((0.02 * 1.35 * dt_step) ** 2)
        P_inf_minus = 0.5 * (Q_T + math.sqrt(Q_T * Q_T + 4.0 * Q_T * R0))
        P_inf_plus = (P_inf_minus * R0) / (P_inf_minus + R0)
        riccati_table[f"{rate_hz}Hz"] = {
            "Q_T_deg2": round(math.degrees(math.sqrt(Q_T)) ** 2, 4),
            "std_minus_deg": round(math.degrees(math.sqrt(P_inf_minus)), 3),
            "std_plus_deg": round(math.degrees(math.sqrt(P_inf_plus)), 3),
            "K_ss": round(P_inf_minus / (P_inf_minus + R0), 4),
        }

    # Prop 3b: Redescending influence curve psi(e) = K(e) * e with NIS exponent 1.5
    P_ex = math.radians(1.0) ** 2
    R_ex = math.radians(5.0) ** 2
    gamma = 3.0
    psi_samples = {}
    for e_deg in [2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 60.0, 90.0]:
        e = math.radians(e_deg)
        nis = (e * e) / (P_ex + R_ex)
        R_eff = R_ex * ((nis / (gamma * gamma)) ** 1.5) if nis > gamma * gamma else R_ex
        K = P_ex / (P_ex + R_eff)
        psi_samples[f"{int(e_deg)}deg"] = round(math.degrees(K * e), 4)

    res = {
        "prop2_max_chordal_vs_slerp_err_at_15deg_in_deg": round(math.degrees(max_err_at_15deg), 5),
        "prop2_max_ratio_to_cubic_term_upto_30deg": round(max_ratio, 4),
        "prop3_riccati_steady_state_vi": riccati_table,
        "prop3_redescending_influence_deg": psi_samples,
    }
    print("  Prop 2 max |Chordal - SLERP| for e<=15 deg:", res["prop2_max_chordal_vs_slerp_err_at_15deg_in_deg"], "deg (ratio to (1/6)|K(1-K)(1-2K)|e^3 <=", res["prop2_max_ratio_to_cubic_term_upto_30deg"], ")", flush=True)
    print("  Prop 3 Riccati SS (VI):", riccati_table, flush=True)
    print("  Prop 3 Redescending psi(e) [deg]:", psi_samples, flush=True)
    return res


def main():
    out = {
        "blind_init_9seqs": run_blind_init_audit(),
        "zero_gt_vs_supervised_adapter": run_zero_gt_adapter_ablation(),
        "math_propositions_verification": verify_mathematical_propositions(),
    }
    (ROOT / "v3_rigor_checks_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved v3_rigor_checks_results.json", flush=True)


if __name__ == "__main__":
    main()
