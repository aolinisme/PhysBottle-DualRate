"""Cross-dataset, cross-platform ZERO-SHOT validation on EuRoC MAV V1_02_medium
(AscTec Firefly hexacopter, MT9M034 20 Hz global-shutter pinhole, ADIS16448 200 Hz IMU,
Vicon 6-DoF groundtruth over full 85.4s flight).

Uses the EXACT same S2-AKF formulation and hyperparameters from UZH-FPV (zero retuning!),
plus a 100% training-free calibrated pinhole optical-flow angular velocity estimator so the
entire Pure-Vision pipeline is strictly zero-shot across datasets and hardware platforms.
"""
import json
import math
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from extract_puffin_world_2hz_anchors import image_structure_cues
from run_sci_dual_rate_full import (
    run_dual_rate_fixed,
    run_gated_cf,
    run_madgwick_ahrs,
    run_s2_akf,
)
from sci_6dof_core import (
    eval_attitude_vs_gt,
    gravity_to_roll_pitch_deg,
    run_complementary_attitude_filter,
)
from verify_puffin_world_zeroshot import (
    PROMPT_CAPTION,
    StandalonePuffinWorldCaption,
    gravity_from_rp,
    parse_camera_params,
    preprocess_rgb_to_puffin,
)

ROOT = Path(__file__).parent
EUROC_DIR = ROOT / "euroc_V1_02_medium/mav0"


def estimate_rotational_gyro_from_flow(gray_prev: np.ndarray, gray_curr: np.ndarray, Knew: np.ndarray, dt: float) -> np.ndarray:
    """100% training-free calibrated pinhole rotational optical-flow gyro (rad/s) in camera frame.

    Uses Farneback dense optical flow on a strided grid and robust IRLS (Huber) solve of the
    pure-rotation optical flow Jacobian:
        u_dot =  xy*wx - (1+x^2)*wy + y*wz
        v_dot = (1+y^2)*wx - xy*wy - x*wz
    in normalized pinhole coordinates (x, y) = ((u-cx)/fx, (v-cy)/fy).
    """
    h, w = gray_prev.shape
    scale = 0.5
    gp = cv2.resize(gray_prev, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gc = cv2.resize(gray_curr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(gp, gc, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    # Sample inner 80% grid (stride 8) to avoid edge artifacts
    hs, ws = gp.shape
    ys, xs = np.mgrid[int(hs * 0.1) : int(hs * 0.9) : 8, int(ws * 0.1) : int(ws * 0.9) : 8]
    u_px = xs.ravel() / scale
    v_px = ys.ravel() / scale
    du = (flow[ys, xs, 0].ravel() / scale) / max(dt, 1e-4)
    dv = (flow[ys, xs, 1].ravel() / scale) / max(dt, 1e-4)

    fx, fy, cx, cy = Knew[0, 0], Knew[1, 1], Knew[0, 2], Knew[1, 2]
    x = (u_px - cx) / fx
    y = (v_px - cy) / fy
    xdot = du / fx
    ydot = dv / fy

    # Build Jacobian A * [wx, wy, wz]^T = [xdot, ydot]^T
    n = len(x)
    A = np.zeros((2 * n, 3), dtype=np.float64)
    b = np.zeros(2 * n, dtype=np.float64)
    A[:n, 0] = x * y
    A[:n, 1] = -(1.0 + x * x)
    A[:n, 2] = y
    b[:n] = xdot
    A[n:, 0] = 1.0 + y * y
    A[n:, 1] = -x * y
    A[n:, 2] = -x
    b[n:] = ydot

    # 3-step Huber IRLS to downweight translational parallax outliers
    w_irls = np.ones(2 * n, dtype=np.float64)
    omega = np.zeros(3, dtype=np.float64)
    for _ in range(3):
        Aw = A * w_irls[:, None]
        bw = b * w_irls
        omega, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
        res = np.abs(A @ omega - b)
        mad = np.median(res) + 1e-4
        delta = 1.5 * mad
        w_irls = np.where(res <= delta, 1.0, delta / (res + 1e-8))
    return omega


def eval_outage_euroc(gyro_pred, dt, t_s, g_true, anchors, outage_sec=5.0, mode="dual_akf"):
    n = len(dt)
    mean_errs, end_errs = [], []
    for s in range(5, n - 40, 25):
        e = int(np.searchsorted(t_s, t_s[s] + outage_sec))
        if e >= n or e - s < 20:
            continue
        g_init = g_true[s - 1]
        if mode == "hold":
            g_est = np.repeat(g_init[None, :], e - s, axis=0)
        elif mode == "flow_openloop":
            g_est = run_complementary_attitude_filter(gyro_pred[s:e], np.zeros_like(gyro_pred[s:e]), dt[s:e], beta=0.0, g_init=g_init)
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


def main():
    t_start_all = time.time()
    # 1. Load calibration, camera manifest, IMU, and Vicon 6-DoF GT
    cam_cfg = yaml.safe_load((EUROC_DIR / "cam0/sensor.yaml").read_text())
    T_BS = np.array(cam_cfg["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
    R_ic = T_BS[:3, :3]  # camera -> IMU body
    R_ci = R_ic.T        # IMU body -> camera
    W, H = cam_cfg["resolution"]
    fx, fy, cx, cy = cam_cfg["intrinsics"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array(cam_cfg["distortion_coefficients"], dtype=np.float64)
    Knew, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha=0.0, newImgSize=(W, H))
    map1, map2 = cv2.initUndistortRectifyMap(K, D, np.eye(3), Knew, (W, H), cv2.CV_16SC2)
    vfov_calib = 2.0 * math.degrees(math.atan(H / (2.0 * Knew[1, 1])))
    print(f"EuRoC V1_02_medium undistorted pinhole: Knew_f=({Knew[0,0]:.1f},{Knew[1,1]:.1f}), vfov={vfov_calib:.2f}deg", flush=True)

    cam_rows = [l.strip().split(",") for l in (EUROC_DIR / "cam0/data.csv").read_text().splitlines()[1:] if l.strip()]
    cam_ts_all = np.array([int(r[0]) for r in cam_rows], dtype=np.int64)
    cam_files_all = [EUROC_DIR / "cam0/data" / r[1] for r in cam_rows]

    imu = np.loadtxt(EUROC_DIR / "imu0/data.csv", delimiter=",", skiprows=1)
    imu_ts = imu[:, 0].astype(np.int64)
    imu_gyro_raw = imu[:, 1:4].astype(np.float64)
    imu_acc_raw = imu[:, 4:7].astype(np.float64)

    gt = np.loadtxt(EUROC_DIR / "state_groundtruth_estimate0/data.csv", delimiter=",", skiprows=1)
    gt_ts = gt[:, 0].astype(np.int64)
    gt_q_wxyz = gt[:, 4:8].astype(np.float64)
    gt_bw = gt[:, 11:14].astype(np.float64)  # true gyro bias from Vicon/Leica estimator

    # Align frames strictly within GT timestamp overlap
    valid_mask = (cam_ts_all >= gt_ts[0]) & (cam_ts_all <= gt_ts[-1])
    valid_idx = np.where(valid_mask)[0]
    cam_ts = cam_ts_all[valid_idx]
    cam_files = [cam_files_all[i] for i in valid_idx]
    N = len(cam_ts)
    t_s = (cam_ts - cam_ts[0]) / 1e9
    dt = np.empty(N, dtype=np.float64)
    dt[0] = 0.05
    dt[1:] = np.diff(t_s)

    # Interpolate / window-average IMU between consecutive camera frames, and extract exact 6-DoF GT gravity
    y_gyro_raw = np.zeros((N, 3), dtype=np.float64)
    y_gyro_unbiased = np.zeros((N, 3), dtype=np.float64)
    y_acc = np.zeros((N, 3), dtype=np.float64)
    g_true = np.zeros((N, 3), dtype=np.float64)

    # Estimate static initial gyro bias from first 1.5s (stationary on ground) for fair unbiased-IMU baseline
    stat_imu = imu_ts <= (cam_ts[0] + int(1.5e9))
    bw_init = imu_gyro_raw[stat_imu].mean(axis=0) if stat_imu.sum() > 20 else gt_bw[0]
    print(f"Estimated initial static gyro bias from first 1.5s: {np.round(bw_init, 4)} rad/s (GT bw[0]={np.round(gt_bw[0], 4)})", flush=True)

    for k in range(N):
        t0_ns = cam_ts[k - 1] if k > 0 else cam_ts[0] - int(5e7)
        t1_ns = cam_ts[k]
        i0 = int(np.searchsorted(imu_ts, t0_ns, side="left"))
        i1 = int(np.searchsorted(imu_ts, t1_ns, side="right"))
        if i1 <= i0:
            j = min(i0, len(imu_ts) - 1)
            y_gyro_raw[k] = imu_gyro_raw[j]
            y_acc[k] = imu_acc_raw[j]
        else:
            y_gyro_raw[k] = imu_gyro_raw[i0:i1].mean(axis=0)
            y_acc[k] = imu_acc_raw[i0:i1].mean(axis=0)
        y_gyro_unbiased[k] = y_gyro_raw[k] - bw_init

        jg = int(np.clip(np.searchsorted(gt_ts, t1_ns), 0, len(gt_ts) - 1))
        qw, qx, qy, qz = gt_q_wxyz[jg]
        R_wb = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        g_true[k] = R_wb.T @ np.array([0.0, 0.0, 1.0])
        g_true[k] /= np.linalg.norm(g_true[k]) + 1e-12

    print(f"Prepared {N} GT-aligned frames ({t_s[-1]:.1f}s @ {N/t_s[-1]:.1f} Hz)", flush=True)

    # 2. Compute 100% zero-shot pinhole rotational optical flow gyro (cached)
    flow_cache = ROOT / "euroc_v1_02_zeroshot_flow_gyro.npy"
    if flow_cache.exists():
        omega_vis_imu = np.load(flow_cache)
        print(f"Loaded cached zero-shot optical flow gyro: {flow_cache.name}", flush=True)
    else:
        t_f = time.time()
        omega_vis_imu = np.zeros((N, 3), dtype=np.float64)
        prev_u = cv2.remap(cv2.imread(str(cam_files[0]), cv2.IMREAD_GRAYSCALE), map1, map2, cv2.INTER_LINEAR)
        for k in range(1, N):
            curr_u = cv2.remap(cv2.imread(str(cam_files[k]), cv2.IMREAD_GRAYSCALE), map1, map2, cv2.INTER_LINEAR)
            w_cam = estimate_rotational_gyro_from_flow(prev_u, curr_u, Knew, float(dt[k]))
            omega_vis_imu[k] = R_ic @ w_cam
            prev_u = curr_u
            if k % 300 == 0 or k == N - 1:
                print(f"  Zero-shot flow gyro: {k+1}/{N} ({time.time()-t_f:.1f}s)", flush=True)
        np.save(flow_cache, omega_vis_imu)

    # Check zero-shot flow gyro accuracy vs real unbiased gyro
    gyro_mae = float(np.mean(np.abs(omega_vis_imu[1:] - y_gyro_unbiased[1:])))
    print(f"Zero-shot pinhole flow gyro MAE vs ADIS16448 IMU: {gyro_mae:.4f} rad/s", flush=True)

    # 3. Extract ~1 Hz (stride=20 frames) zero-shot Puffin-World-Caption anchors (cached)
    anc_cache = ROOT / "euroc_v1_02_puffin_1hz_anchors.json"
    stride = 20  # 1.0 Hz at 20 fps -> ~84 anchors!
    if anc_cache.exists():
        anc_data = json.loads(anc_cache.read_text(encoding="utf-8"))
        print(f"Loaded cached Puffin anchors: {anc_cache.name} ({anc_data['n_parsed']}/{anc_data['n_anchors']})", flush=True)
    else:
        model = StandalonePuffinWorldCaption(
            ckpt_path=ROOT / "Puffin-World-Caption.pth",
            qwen_cfg_dir=ROOT / "qwen3_5_0_8b_cfg",
            radio_cfg_path=ROOT / "hconfig.json",
        )
        idxs = list(range(0, N, stride))
        recs = []
        t0 = time.time()
        bs = 8
        for start in range(0, len(idxs), bs):
            sub = idxs[start : start + bs]
            tensors, cues_list = [], []
            for idx in sub:
                gray = cv2.imread(str(cam_files[idx]), cv2.IMREAD_GRAYSCALE)
                gray_u = cv2.remap(gray, map1, map2, cv2.INTER_LINEAR)
                cues_list.append(image_structure_cues(gray_u))
                rgb_u = cv2.cvtColor(gray_u, cv2.COLOR_GRAY2RGB)
                tensors.append(preprocess_rgb_to_puffin(rgb_u, image_size=640))
            texts = model.understand_batch(tensors, prompt=PROMPT_CAPTION, max_new_tokens=220)
            for idx, txt, cues in zip(sub, texts, cues_list):
                parsed = parse_camera_params(txt)
                rec = {
                    "idx": int(idx),
                    "t_s": float(t_s[idx]),
                    "parsed": parsed is not None,
                    "cues": cues,
                    "raw_text": txt,
                }
                if parsed is not None:
                    r_p, p_p, f_p, k1_p, _ = parsed
                    g_cam = gravity_from_rp(r_p, p_p)
                    g_imu = R_ic @ g_cam
                    g_imu /= np.linalg.norm(g_imu) + 1e-12
                    rec.update({
                        "pred_roll_deg": math.degrees(r_p),
                        "pred_pitch_deg": math.degrees(p_p),
                        "pred_vfov_deg": math.degrees(f_p),
                        "vfov_abs_diff_deg": abs(math.degrees(f_p) - vfov_calib),
                        "g_cam": [float(x) for x in g_cam],
                        "g_imu": [float(x) for x in g_imu],
                    })
                recs.append(rec)
            print(f"  [EuRoC V1_02] Puffin anchors: {min(start+bs, len(idxs))}/{len(idxs)} ({time.time()-t0:.1f}s)", flush=True)
        anc_data = {
            "seq": "EuRoC_V1_02_medium",
            "n_frames": N,
            "duration_s": float(t_s[-1]),
            "stride": stride,
            "vfov_calib_deg": float(vfov_calib),
            "n_anchors": len(recs),
            "n_parsed": sum(1 for r in recs if r["parsed"]),
            "elapsed_s": time.time() - t0,
            "anchors": recs,
        }
        anc_cache.write_text(json.dumps(anc_data, indent=2, ensure_ascii=False), encoding="utf-8")
        del model
        torch.cuda.empty_cache()

    anc_1hz = {
        int(a["idx"]): {
            "g_imu": np.array(a["g_imu"], dtype=np.float64),
            "vfov_err": float(a["vfov_abs_diff_deg"]),
            "vert_edge": float(a["cues"]["vert_edge_density"]),
        }
        for a in anc_data["anchors"] if a["parsed"]
    }
    akeys = sorted(anc_1hz.keys())
    g_anc_only = np.stack([anc_1hz[k]["g_imu"] for k in akeys], axis=0)

    # 4. Evaluate ALL baselines & proposed S2-AKF (exact same hyperparameters as UZH-FPV!)
    a_u = y_acc / (np.linalg.norm(y_acc, axis=1, keepdims=True) + 1e-8)

    # Hardware IMU baselines (both static-bias-removed and raw)
    g_imu_cf04 = run_complementary_attitude_filter(y_gyro_unbiased, y_acc, dt, beta=0.04, g_init=g_true[0])
    g_imu_cf02 = run_complementary_attitude_filter(y_gyro_unbiased, y_acc, dt, beta=0.02, g_init=g_true[0])
    g_imu_cf005 = run_complementary_attitude_filter(y_gyro_unbiased, y_acc, dt, beta=0.005, g_init=g_true[0])
    g_imu_gated = run_gated_cf(y_gyro_unbiased, y_acc, dt, beta0=0.04, sigma_a=0.8, g_init=g_true[0])
    g_imu_madg = run_madgwick_ahrs(y_gyro_unbiased, y_acc, dt, beta=0.04, g_init=g_true[0])
    g_imu_raw_cf02 = run_complementary_attitude_filter(y_gyro_raw, y_acc, dt, beta=0.02, g_init=g_true[0])
    g_imu_raw_madg = run_madgwick_ahrs(y_gyro_raw, y_acc, dt, beta=0.04, g_init=g_true[0])

    # Pure-Vision Zero-Shot (ZERO IMU, ZERO training on EuRoC!)
    g_vis_open = run_complementary_attitude_filter(omega_vis_imu, np.zeros_like(y_acc), dt, beta=0.0, g_init=g_true[0])
    g_vis_fix = run_dual_rate_fixed(omega_vis_imu, dt, anc_1hz, alpha=0.65, g_init=g_true[0])
    g_vis_akf, _ = run_s2_akf(omega_vis_imu, dt, anc_1hz, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
    g_vis_blind, _ = run_s2_akf(
        omega_vis_imu, dt, anc_1hz, g_init=anc_1hz[akeys[0]]["g_imu"],
        sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=15.0,
    )

    # Visual-Inertial Gravity Decoupling (Real Gyro + Low-Rate Puffin, NO accelerometer!)
    g_gp_fix = run_dual_rate_fixed(y_gyro_unbiased, dt, anc_1hz, alpha=0.5, g_init=g_true[0])
    g_gp_akf, _ = run_s2_akf(y_gyro_unbiased, dt, anc_1hz, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
    g_gp_raw_akf, _ = run_s2_akf(y_gyro_raw, dt, anc_1hz, g_init=g_true[0], sigma_gyro_rad_s=0.08, sigma_vlm_deg=5.0)

    methods = {
        "0_puffin_world_anchors_1hz_only": eval_attitude_vs_gt(g_anc_only, g_true[akeys]),
        "1a_real_imu_raw_accel": eval_attitude_vs_gt(a_u, g_true),
        "1b_real_imu_cf_b004": eval_attitude_vs_gt(g_imu_cf04, g_true),
        "1c_real_imu_cf_b002": eval_attitude_vs_gt(g_imu_cf02, g_true),
        "1d_real_imu_cf_b0005": eval_attitude_vs_gt(g_imu_cf005, g_true),
        "1e_real_imu_gated_cf": eval_attitude_vs_gt(g_imu_gated, g_true),
        "1f_real_imu_madgwick": eval_attitude_vs_gt(g_imu_madg, g_true),
        "1g_real_imu_rawbias_cf_b002": eval_attitude_vs_gt(g_imu_raw_cf02, g_true),
        "1h_real_imu_rawbias_madgwick": eval_attitude_vs_gt(g_imu_raw_madg, g_true),
        "2a_zeroshot_flow_openloop": eval_attitude_vs_gt(g_vis_open, g_true),
        "3a_ours_zeroshot_vision_fixed_1hz": eval_attitude_vs_gt(g_vis_fix, g_true),
        "3b_ours_zeroshot_vision_s2akf_1hz": eval_attitude_vs_gt(g_vis_akf, g_true),
        "3c_ours_zeroshot_vision_s2akf_blind_init": eval_attitude_vs_gt(g_vis_blind, g_true),
        "4a_ours_gyro_puffin_fixed_1hz": eval_attitude_vs_gt(g_gp_fix, g_true),
        "4b_ours_gyro_puffin_s2akf_1hz": eval_attitude_vs_gt(g_gp_akf, g_true),
        "4c_ours_rawbias_gyro_puffin_s2akf_1hz": eval_attitude_vs_gt(g_gp_raw_akf, g_true),
    }

    # Frequency ablation: 1.0 / 0.5 / 0.25 Hz
    freq_abl = {}
    for lbl, step in [("1.00Hz", 1), ("0.50Hz", 2), ("0.25Hz", 4)]:
        sub = {k: anc_1hz[k] for k in akeys[::step]}
        gv, _ = run_s2_akf(omega_vis_imu, dt, sub, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        gg, _ = run_s2_akf(y_gyro_unbiased, dt, sub, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
        freq_abl[lbl] = {
            "n_anchors": len(sub),
            "vision_s2akf": eval_attitude_vs_gt(gv, g_true),
            "gyro_s2akf": eval_attitude_vs_gt(gg, g_true),
        }

    # 5s & 10s IMU blackout recovery
    outage = {}
    for sec in (5.0, 10.0):
        outage[f"{int(sec)}s"] = {
            "no_imu_hold": eval_outage_euroc(omega_vis_imu, dt, t_s, g_true, anc_1hz, sec, "hold"),
            "zeroshot_flow_openloop": eval_outage_euroc(omega_vis_imu, dt, t_s, g_true, anc_1hz, sec, "flow_openloop"),
            "ours_zeroshot_dual_akf": eval_outage_euroc(omega_vis_imu, dt, t_s, g_true, anc_1hz, sec, "dual_akf"),
        }

    print("\n================ EuRoC MAV V1_02_medium (ZERO-SHOT CROSS-PLATFORM, 85.4s, Vicon 6-DoF GT) ================")
    for k, m in methods.items():
        print(
            f"  {k:40s}: MAE={m['tilt_geodesic_mae_deg']:5.2f}deg | "
            f"RMSE={m['tilt_geodesic_rmse_deg']:5.2f} | P90={m['tilt_geodesic_p90_deg']:5.2f} | "
            f"R_MAE={m['roll_mae_deg']:5.2f} | P_MAE={m['pitch_mae_deg']:5.2f}"
        )
    print("  Freq Ablation (vision_s2akf / gyro_s2akf):",
          {f: (round(v["vision_s2akf"]["tilt_geodesic_mae_deg"], 2), round(v["gyro_s2akf"]["tilt_geodesic_mae_deg"], 2))
           for f, v in freq_abl.items()})
    print("  5s Outage End MAE:", {k: round(v["end_mae_deg"], 2) for k, v in outage["5s"].items()})
    print("  10s Outage End MAE:", {k: round(v["end_mae_deg"], 2) for k, v in outage["10s"].items()})

    out_obj = {
        "dataset": "EuRoC MAV V1_02_medium",
        "n_frames": N,
        "duration_s": float(t_s[-1]),
        "n_anchors_1hz": len(anc_1hz),
        "zeroshot_flow_gyro_mae_rad_s": gyro_mae,
        "methods": methods,
        "freq_ablation": freq_abl,
        "outage_vicon6dof": outage,
        "elapsed_s": time.time() - t_start_all,
    }
    (ROOT / "euroc_v1_02_results.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    # 5. Generate publication-grade cross-dataset figure (fig10)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 300})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.05, 1.35]})

    bar_items = [
        ("Real IMU\nRaw Accel", methods["1a_real_imu_raw_accel"]["tilt_geodesic_mae_deg"], "#BDBDBD"),
        ("Real IMU\nGated-CF", methods["1e_real_imu_gated_cf"]["tilt_geodesic_mae_deg"], "#607D8B"),
        ("Real IMU\nMadgwick", methods["1f_real_imu_madgwick"]["tilt_geodesic_mae_deg"], "#795548"),
        ("0-Shot Flow\nOpen-Loop", methods["2a_zeroshot_flow_openloop"]["tilt_geodesic_mae_deg"], "#FF9800"),
        ("Ours Vision\n(Flow+Puffin)", methods["3b_ours_zeroshot_vision_s2akf_1hz"]["tilt_geodesic_mae_deg"], "#1976D2"),
        ("Ours Gyro\n+Puffin 1Hz", methods["4b_ours_gyro_puffin_s2akf_1hz"]["tilt_geodesic_mae_deg"], "#2E7D32"),
    ]
    xs = np.arange(len(bar_items))
    vals = [b[1] for b in bar_items]
    cols = [b[2] for b in bar_items]
    bars = ax1.bar(xs, vals, color=cols, width=0.58, edgecolor="white")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}°", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([b[0] for b in bar_items], fontsize=8.2)
    ax1.set_ylabel("Vicon 6-DoF True Gravity Tilt MAE (deg)  ↓")
    ax1.set_title("(a) EuRoC MAV V1_02_medium (100% Zero-Shot Cross-Platform)")
    ax1.set_ylim(0, max(vals) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Right panel: Geodesic tilt error over the full 83.5s flight
    def err_curve(g_est):
        return np.degrees(np.arccos(np.clip(np.sum(g_est * g_true, axis=1), -1.0, 1.0)))

    ax2.plot(t_s, err_curve(g_vis_open), color="#FF9800", linestyle="--", linewidth=1.2, alpha=0.85,
             label=f"Zero-Shot Flow Open-Loop ({methods['2a_zeroshot_flow_openloop']['tilt_geodesic_mae_deg']:.2f}°)")
    ax2.plot(t_s, err_curve(g_imu_gated), color="#607D8B", linestyle=":", linewidth=1.3,
             label=f"Real Hardware IMU Gated-CF ({methods['1e_real_imu_gated_cf']['tilt_geodesic_mae_deg']:.2f}°)")
    ax2.plot(t_s, err_curve(g_vis_akf), color="#1976D2", linewidth=1.5,
             label=f"Ours Pure-Vision S2-AKF 1Hz ({methods['3b_ours_zeroshot_vision_s2akf_1hz']['tilt_geodesic_mae_deg']:.2f}°)")
    ax2.plot(t_s, err_curve(g_gp_akf), color="#2E7D32", linewidth=1.6,
             label=f"Ours Real Gyro + Puffin S2-AKF 1Hz ({methods['4b_ours_gyro_puffin_s2akf_1hz']['tilt_geodesic_mae_deg']:.2f}°)")
    ax2.set_xlabel("Flight Time (s)")
    ax2.set_ylabel("Instantaneous 6-DoF Gravity Tilt Error (deg)")
    ax2.set_title(f"(b) Full {t_s[-1]:.1f}s Flight Tracking Error (Zero Training / Zero Retuning)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(ROOT / "fig10_sci_euroc_cross_dataset.png", dpi=300)
    plt.close(fig)
    print("Saved fig10_sci_euroc_cross_dataset.png!", flush=True)


if __name__ == "__main__":
    main()
