"""Rigorous Horizontal Benchmark: Official VQF (Laidig & Seel, Information Fusion 2023)
and Mahony SO(3) (IEEE TAC 2008) across ALL 3 Heterogeneous Platforms x 3 Sequences = 9 Sequences:
  - UZH-FPV: indoor_9, outdoor_1, outdoor_5 (2,376 frames)
  - EuRoC MAV: V1_02_medium, V1_03_difficult, MH_01_easy (7,403 frames, BOTH 20 Hz frame-synced AND native 200 Hz raw IMU!)
  - KITTI Raw: drive_0009, drive_0051, drive_0056 (1,179 frames)
Plus High-G overload stratification (| ||a|| - g | < 1, 1-3, >= 3 m/s^2) vs Ours!
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import vqf

from run_kitti_3seq_eval import load_kitti_sequence
from run_sci_6dof_full import load_available_sequences
from run_sci_dual_rate_full import run_gated_cf, run_madgwick_ahrs, run_s2_akf
from sci_6dof_core import eval_attitude_vs_gt

ROOT = Path(__file__).parent


def run_mahony_so3(gyro, accel, dt, kp=1.0, ki=0.02, g_init=None):
    """Classic Mahony nonlinear complementary filter on SO(3) (IEEE TAC 2008)."""
    n = len(gyro)
    g0 = accel[0] / (np.linalg.norm(accel[0]) + 1e-8) if g_init is None else g_init / (np.linalg.norm(g_init) + 1e-8)
    z0 = np.array([0.0, 0.0, 1.0])
    v = np.cross(z0, g0)
    c = float(np.clip(np.dot(z0, g0), -1.0, 1.0))
    if np.linalg.norm(v) < 1e-8:
        q = np.array([1.0, 0.0, 0.0, 0.0]) if c > 0 else np.array([0.0, 1.0, 0.0, 0.0])
    else:
        axis = v / np.linalg.norm(v)
        ang = math.acos(c)
        q = np.array([math.cos(-ang / 2), *(math.sin(-ang / 2) * axis)], dtype=np.float64)
    q /= np.linalg.norm(q)

    e_int = np.zeros(3, dtype=np.float64)
    out = np.zeros((n, 3), dtype=np.float64)
    for k in range(n):
        qw, qx, qy, qz = q
        # Estimated gravity in body frame = R(q)^T [0, 0, 1]
        g_est = np.array([
            2.0 * (qx * qz - qw * qy),
            2.0 * (qw * qx + qy * qz),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ], dtype=np.float64)
        g_est /= np.linalg.norm(g_est) + 1e-12
        out[k] = g_est

        a = accel[k].astype(np.float64)
        an = np.linalg.norm(a)
        w = gyro[k].astype(np.float64).copy()
        dtk = float(dt[k])
        if an > 1e-6:
            a_u = a / an
            # Cross-product error: e = a_u x g_est
            err = np.cross(a_u, g_est)
            if ki > 0.0:
                e_int += err * dtk
            w = w + kp * err + ki * e_int
        wx, wy, wz = w
        qdot = 0.5 * np.array([
            -qx * wx - qy * wy - qz * wz,
            qw * wx + qy * wz - qz * wy,
            qw * wy - qx * wz + qz * wx,
            qw * wz + qx * wy - qy * wx,
        ])
        q = q + qdot * dtk
        q /= np.linalg.norm(q) + 1e-12
    return out


def quats_to_g_body(quats_wxyz: np.ndarray) -> np.ndarray:
    """Convert [N, 4] wxyz quaternions (R_wb) to body-frame unit gravity R_wb^T [0,0,1]."""
    qw, qx, qy, qz = quats_wxyz[:, 0], quats_wxyz[:, 1], quats_wxyz[:, 2], quats_wxyz[:, 3]
    gx = 2.0 * (qx * qz - qw * qy)
    gy = 2.0 * (qw * qx + qy * qz)
    gz = 1.0 - 2.0 * (qx * qx + qy * qy)
    g = np.stack([gx, gy, gz], axis=1)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
    return g


def run_vqf_filter(gyro: np.ndarray, accel: np.ndarray, dt_median: float, offline: bool = False) -> np.ndarray:
    """Run official VQF (Laidig & Seel, Information Fusion 2023) and return body-frame gravity."""
    g_c = np.ascontiguousarray(gyro, dtype=np.float64)
    a_c = np.ascontiguousarray(accel, dtype=np.float64)
    if offline:
        out = vqf.offlineVQF(g_c, a_c, None, float(dt_median))
    else:
        filt = vqf.VQF(float(dt_median))
        out = filt.updateBatch(g_c, a_c)
    return quats_to_g_body(out["quat6D"])


def err_deg(g1, g2):
    return np.degrees(np.arccos(np.clip(np.sum(g1 * g2, axis=1), -1.0, 1.0)))


def main():
    results = {"uzh_fpv": {}, "euroc_mav": {}, "kitti_raw": {}, "high_g_uzh_pooled": {}}

    # =========================================================================
    # 1. UZH-FPV (3 Full-GT Sequences: indoor_9, outdoor_1, outdoor_5)
    # =========================================================================
    anc_uzh = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    uzh_pool_errs = {"raw_accel": [], "mahony": [], "madgwick": [], "vqf": [], "ours_0_5hz": [], "ours_0_25hz": []}
    uzh_pool_dyn = []

    for seq_name, proc in [("indoor_9", "processed_indoor_9"), ("outdoor_1", "processed_outdoor_1"), ("outdoor_5", "processed_outdoor_5")]:
        seq = seqs[seq_name]
        s0, s1 = anc_uzh[seq_name]["s0"], anc_uzh[seq_name]["s1"] + 1
        dt = seq["dt"][s0:s1].astype(np.float64)
        yg = seq["y_gyro"][s0:s1].astype(np.float64)
        ya = seq["y_accel"][s0:s1].astype(np.float64)
        gt = np.loadtxt(ROOT / proc / "groundtruth.txt")
        gi = np.clip(np.searchsorted(gt[:, 0], seq["t_start"][s0:s1]), 0, len(gt) - 1)
        R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
        g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))

        # Also check native 500 Hz raw IMU on UZH if imu.txt exists!
        g_mah = run_mahony_so3(yg, ya, dt, kp=1.0, ki=0.02, g_init=g_true[0])
        g_mad = run_madgwick_ahrs(yg, ya, dt, beta=0.04, g_init=g_true[0])
        g_vqf_30 = run_vqf_filter(yg, ya, float(np.median(dt)), offline=False)

        # Native 500 Hz VQF (runs on full sequence from t=0 -> evaluated at exact s0:s1 timestamps!)
        imu_raw_path = ROOT / proc / "imu.txt"
        vqf_native_mae, vqf_native_rmse = None, None
        g_vqf_native_eval = g_vqf_30
        if imu_raw_path.exists():
            imu_raw = np.loadtxt(imu_raw_path)
            t_imu = imu_raw[:, 1]
            # Official Kalibr time shift already applied in seq["t_start"] vs raw imu
            ts_cam = seq["t_start"][s0:s1]
            # UZH imu.txt format: id timestamp ax ay az gx gy gz
            a_raw, g_raw_500 = imu_raw[:, 2:5], imu_raw[:, 5:8]
            dt_500 = float(np.median(np.diff(t_imu)))
            g_vqf_500 = run_vqf_filter(g_raw_500, a_raw, dt_500, offline=False)
            idx_500 = np.clip(np.searchsorted(t_imu, ts_cam), 0, len(t_imu) - 1)
            g_vqf_native_eval = g_vqf_500[idx_500]
            ev_n = eval_attitude_vs_gt(g_vqf_native_eval, g_true)
            vqf_native_mae = round(ev_n["tilt_geodesic_mae_deg"], 2)
            vqf_native_rmse = round(ev_n["tilt_geodesic_rmse_deg"], 2)

        ev_mah = eval_attitude_vs_gt(g_mah, g_true)
        ev_vqf = eval_attitude_vs_gt(g_vqf_30, g_true)
        results["uzh_fpv"][seq_name] = {
            "mahony_mae_deg": round(ev_mah["tilt_geodesic_mae_deg"], 2),
            "mahony_rmse_deg": round(ev_mah["tilt_geodesic_rmse_deg"], 2),
            "vqf_30hz_mae_deg": round(ev_vqf["tilt_geodesic_mae_deg"], 2),
            "vqf_30hz_rmse_deg": round(ev_vqf["tilt_geodesic_rmse_deg"], 2),
            "vqf_500hz_native_mae_deg": vqf_native_mae,
            "vqf_500hz_native_rmse_deg": vqf_native_rmse,
        }

        # Pool for High-G stratification (using canonical 0.5/0.25 Hz Ours + best/standard VQF)
        anc_2hz = {
            int(a["rel_idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in anc_uzh[seq_name]["anchors"] if a["parsed"]
        }
        keys = sorted(anc_2hz.keys())
        g_05, _ = run_s2_akf(yg, dt, {k: anc_2hz[k] for k in keys[::4]}, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
        g_025, _ = run_s2_akf(yg, dt, {k: anc_2hz[k] for k in keys[::8]}, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
        g_raw_u = ya / (np.linalg.norm(ya, axis=1, keepdims=True) + 1e-8)

        uzh_pool_errs["raw_accel"].append(err_deg(g_raw_u, g_true))
        uzh_pool_errs["mahony"].append(err_deg(g_mah, g_true))
        uzh_pool_errs["madgwick"].append(err_deg(g_mad, g_true))
        uzh_pool_errs["vqf"].append(err_deg(g_vqf_30, g_true))
        uzh_pool_errs["ours_0_5hz"].append(err_deg(g_05, g_true))
        uzh_pool_errs["ours_0_25hz"].append(err_deg(g_025, g_true))
        uzh_pool_dyn.append(np.abs(np.linalg.norm(ya, axis=1) - 9.81))

    uzh_keys = ["indoor_9", "outdoor_1", "outdoor_5"]
    results["uzh_fpv"]["mean_3seqs"] = {
        k: round(float(np.mean([results["uzh_fpv"][s][k] for s in uzh_keys if results["uzh_fpv"][s][k] is not None])), 2)
        for k in results["uzh_fpv"]["indoor_9"].keys()
    }

    uzh_pool_dyn = np.concatenate(uzh_pool_dyn)
    uzh_pool_errs = {k: np.concatenate(v) for k, v in uzh_pool_errs.items()}
    for name, m in [("low_g (<1.0)", uzh_pool_dyn < 1.0), ("mid_g (1-3)", (uzh_pool_dyn >= 1.0) & (uzh_pool_dyn < 3.0)), ("high_g (>=3.0)", uzh_pool_dyn >= 3.0)]:
        results["high_g_uzh_pooled"][name] = {"n": int(m.sum()), **{k: round(float(v[m].mean()), 2) for k, v in uzh_pool_errs.items()}}

    # =========================================================================
    # 2. EuRoC MAV (3 Zero-Shot Sequences: V1_02_medium, V1_03_difficult, MH_01_easy)
    # =========================================================================
    for seq_name in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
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

        # Auto stationary-window gyro bias (exact same as run_euroc_extra_eval.py)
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
            j = min(i0, len(imu_ts) - 1)
            yg[k] = (imu_g[j] if i1 <= i0 else imu_g[i0:i1].mean(0)) - bw
            ya[k] = imu_a[j] if i1 <= i0 else imu_a[i0:i1].mean(0)
            jg = int(np.clip(np.searchsorted(gt_ts, t1), 0, len(gt_ts) - 1))
            qw, qx, qy, qz = gt_q[jg]
            g_true[k] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix().T @ np.array([0.0, 0.0, 1.0])
            g_true[k] /= np.linalg.norm(g_true[k]) + 1e-12

        g_mah = run_mahony_so3(yg, ya, dt, kp=1.0, ki=0.02, g_init=g_true[0])
        g_vqf_20 = run_vqf_filter(yg, ya, 0.05, offline=False)

        # Native 200 Hz raw IMU VQF (full raw stream from start, no pre-subtracted bias -> VQF's own bias est!)
        g_vqf_200_raw = run_vqf_filter(imu_g, imu_a, 0.005, offline=False)
        idx_200 = np.clip(np.searchsorted(imu_ts, cam_ts), 0, len(imu_ts) - 1)
        g_vqf_200_eval = g_vqf_200_raw[idx_200]

        # Native 200 Hz unbiased VQF
        g_vqf_200_unb = run_vqf_filter(imu_g - bw, imu_a, 0.005, offline=False)[idx_200]

        results["euroc_mav"][seq_name] = {
            "mahony_mae_deg": round(eval_attitude_vs_gt(g_mah, g_true)["tilt_geodesic_mae_deg"], 2),
            "vqf_20hz_mae_deg": round(eval_attitude_vs_gt(g_vqf_20, g_true)["tilt_geodesic_mae_deg"], 2),
            "vqf_200hz_raw_mae_deg": round(eval_attitude_vs_gt(g_vqf_200_eval, g_true)["tilt_geodesic_mae_deg"], 2),
            "vqf_200hz_unbiased_mae_deg": round(eval_attitude_vs_gt(g_vqf_200_unb, g_true)["tilt_geodesic_mae_deg"], 2),
        }

    eu_keys = ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]
    results["euroc_mav"]["mean_3seqs"] = {
        k: round(float(np.mean([results["euroc_mav"][s][k] for s in eu_keys])), 2)
        for k in results["euroc_mav"]["V1_02_medium"].keys()
    }

    # =========================================================================
    # 3. KITTI Raw Autonomous Driving (3 Zero-Shot Sequences: 0009, 0051, 0056)
    # =========================================================================
    calib_dir = ROOT / "kitti_drive_0009/calib/2011_09_26"
    for tag in ["drive_0009", "drive_0051", "drive_0056"]:
        p = load_kitti_sequence(tag, calib_dir)
        g_mah = run_mahony_so3(p["y_gyro"], p["y_acc"], p["dt"], kp=1.0, ki=0.02, g_init=p["g_true"][0])
        g_vqf_10 = run_vqf_filter(p["y_gyro"], p["y_acc"], float(np.median(p["dt"])), offline=False)
        results["kitti_raw"][tag] = {
            "mahony_mae_deg": round(eval_attitude_vs_gt(g_mah, p["g_true"])["tilt_geodesic_mae_deg"], 2),
            "vqf_10hz_mae_deg": round(eval_attitude_vs_gt(g_vqf_10, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        }

    kt_keys = ["drive_0009", "drive_0051", "drive_0056"]
    results["kitti_raw"]["mean_3seqs"] = {
        k: round(float(np.mean([results["kitti_raw"][s][k] for s in kt_keys])), 2)
        for k in results["kitti_raw"]["drive_0009"].keys()
    }

    out_path = ROOT / "vqf_mahony_9seq_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
