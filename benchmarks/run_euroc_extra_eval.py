"""Evaluate Puffin-World-Caption + S^2-AKF zero-shot across 3 diverse EuRoC MAV sequences:
  1. V1_02_medium (already computed -> loaded from euroc_v1_02_results.json)
  2. V1_03_difficult (fast aggressive Vicon flight with severe motion blur, 104.6s)
  3. MH_01_easy (dark industrial machine hall, completely different environment, 181.8s)

Uses the EXACT same S^2-AKF formulation and hyperparameters from UZH-FPV (zero retuning!).
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from extract_puffin_world_2hz_anchors import image_structure_cues
from run_euroc_cross_dataset import eval_outage_euroc
from run_sci_dual_rate_full import (
    run_dual_rate_fixed,
    run_gated_cf,
    run_madgwick_ahrs,
    run_s2_akf,
)
from sci_6dof_core import eval_attitude_vs_gt, run_complementary_attitude_filter
from verify_puffin_world_zeroshot import (
    PROMPT_CAPTION,
    StandalonePuffinWorldCaption,
    gravity_from_rp,
    parse_camera_params,
    preprocess_rgb_to_puffin,
)

ROOT = Path(__file__).parent


def eval_single_euroc_seq(seq_name: str, model=None):
    eu_dir = ROOT / f"euroc_{seq_name}/mav0"
    cam_cfg = yaml.safe_load((eu_dir / "cam0/sensor.yaml").read_text())
    T_BS = np.array(cam_cfg["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
    R_ic = T_BS[:3, :3]
    R_ci = R_ic.T
    W, H = cam_cfg["resolution"]
    fx, fy, cx, cy = cam_cfg["intrinsics"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array(cam_cfg["distortion_coefficients"], dtype=np.float64)
    Knew, _ = cv2.getOptimalNewCameraMatrix(K, D, (W, H), alpha=0.0, newImgSize=(W, H))
    map1, map2 = cv2.initUndistortRectifyMap(K, D, np.eye(3), Knew, (W, H), cv2.CV_16SC2)
    vfov_calib = 2.0 * math.degrees(math.atan(H / (2.0 * Knew[1, 1])))

    cam_rows = [l.strip().split(",") for l in (eu_dir / "cam0/data.csv").read_text().splitlines()[1:] if l.strip()]
    cam_ts_all = np.array([int(r[0]) for r in cam_rows], dtype=np.int64)
    cam_files_all = [eu_dir / "cam0/data" / r[1] for r in cam_rows]

    imu = np.loadtxt(eu_dir / "imu0/data.csv", delimiter=",", skiprows=1)
    imu_ts, imu_g, imu_a = imu[:, 0].astype(np.int64), imu[:, 1:4], imu[:, 4:7]
    gt = np.loadtxt(eu_dir / "state_groundtruth_estimate0/data.csv", delimiter=",", skiprows=1)
    gt_ts, gt_q = gt[:, 0].astype(np.int64), gt[:, 4:8]

    valid = (cam_ts_all >= gt_ts[0]) & (cam_ts_all <= gt_ts[-1])
    cam_ts = cam_ts_all[valid]
    cam_files = [cam_files_all[i] for i in np.where(valid)[0]]
    N = len(cam_ts)
    t_s = (cam_ts - cam_ts[0]) / 1e9
    dt = np.empty(N, dtype=np.float64)
    dt[0] = 0.05
    dt[1:] = np.diff(t_s)

    # Zero-GT automatic stationary-window gyro bias estimation (find quietest 1.5s window in first 45s)
    # Handles both ground-start (V1_02/V1_03) and hand-shake-then-rest-start (MH_01_easy)!
    win_n = 300  # 1.5s at 200 Hz IMU
    search_end = min(len(imu_g), int(np.searchsorted(imu_ts, cam_ts[0] + int(45e9))))
    best_std, bw = 1e9, np.zeros(3, dtype=np.float64)
    for j0 in range(0, max(1, search_end - win_n), 40):
        seg = imu_g[j0 : j0 + win_n]
        s_val = float(seg.std(axis=0).max())
        if s_val < best_std:
            best_std = s_val
            bw = seg.mean(axis=0)
    print(f"[{seq_name}] Auto stationary-window gyro bias: {np.round(bw, 4)} rad/s (win_std={best_std:.4f})", flush=True)
    y_gyro_unbiased = np.zeros((N, 3), dtype=np.float64)
    y_acc = np.zeros((N, 3), dtype=np.float64)
    g_true = np.zeros((N, 3), dtype=np.float64)

    for k in range(N):
        t0 = cam_ts[k - 1] if k > 0 else cam_ts[0] - int(5e7)
        t1 = cam_ts[k]
        i0 = int(np.searchsorted(imu_ts, t0, side="left"))
        i1 = int(np.searchsorted(imu_ts, t1, side="right"))
        if i1 <= i0:
            j = min(i0, len(imu_ts) - 1)
            y_gyro_unbiased[k], y_acc[k] = imu_g[j] - bw, imu_a[j]
        else:
            y_gyro_unbiased[k], y_acc[k] = imu_g[i0:i1].mean(0) - bw, imu_a[i0:i1].mean(0)
        jg = int(np.clip(np.searchsorted(gt_ts, t1), 0, len(gt_ts) - 1))
        qw, qx, qy, qz = gt_q[jg]
        R_wb = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        g_true[k] = R_wb.T @ np.array([0.0, 0.0, 1.0])
        g_true[k] /= np.linalg.norm(g_true[k]) + 1e-12

    flow_path = ROOT / ("euroc_v1_02_zeroshot_flow_gyro.npy" if seq_name == "V1_02_medium" else f"euroc_{seq_name}_zeroshot_flow_gyro.npy")
    omega_vis_imu = np.load(flow_path)
    gyro_flow_mae = float(np.mean(np.abs(omega_vis_imu - y_gyro_unbiased)))

    anc_json = ROOT / ("euroc_v1_02_puffin_1hz_anchors.json" if seq_name == "V1_02_medium" else f"euroc_{seq_name}_puffin_1hz_anchors.json")
    if anc_json.exists():
        anc_data = json.loads(anc_json.read_text(encoding="utf-8"))
        print(f"[{seq_name}] Loaded cached Puffin 1 Hz anchors: {len(anc_data['anchors'])}", flush=True)
    else:
        assert model is not None
        stride = 20  # 1.0 Hz at 20 fps
        idxs = list(range(0, N, stride))
        print(f"[{seq_name}] Extracting {len(idxs)} Puffin-World-Caption 1 Hz anchors (vfov={vfov_calib:.2f}deg)...", flush=True)
        recs = []
        t0 = time.time()
        batch_size = 8
        for start in range(0, len(idxs), batch_size):
            sub = idxs[start : start + batch_size]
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
                rec = {"idx": int(idx), "t_s": float(t_s[idx]), "parsed": parsed is not None, "cues": cues}
                if parsed is not None:
                    r_p, p_p, f_p, k1_p, fmt = parsed
                    g_cam = gravity_from_rp(r_p, p_p)
                    g_imu = R_ci.T @ g_cam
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
            if (start // batch_size) % 4 == 0 or start + batch_size >= len(idxs):
                print(f"  [{seq_name}] {min(start+batch_size, len(idxs))}/{len(idxs)} ({time.time()-t0:.1f}s)", flush=True)
        anc_data = {"seq": seq_name, "stride": stride, "vfov_calib_deg": float(vfov_calib), "anchors": recs}
        anc_json.write_text(json.dumps(anc_data, indent=2, ensure_ascii=False), encoding="utf-8")

    anc_1hz = {
        int(a["idx"]): {
            "g_imu": np.array(a["g_imu"], dtype=np.float64),
            "vfov_err": float(a["vfov_abs_diff_deg"]),
            "vert_edge": float(a["cues"]["vert_edge_density"]),
        }
        for a in anc_data["anchors"] if a["parsed"]
    }
    keys_sorted = sorted(anc_1hz.keys())
    anc_05hz = {k: anc_1hz[k] for k in keys_sorted[::2]}
    anc_025hz = {k: anc_1hz[k] for k in keys_sorted[::4]}

    # Single-frame Puffin accuracy
    sf_errs = [
        math.degrees(math.acos(np.clip(np.dot(anc_1hz[k]["g_imu"], g_true[k]), -1.0, 1.0)))
        for k in keys_sorted
    ]
    puffin_sf_mae = float(np.mean(sf_errs))

    g_raw = y_acc / (np.linalg.norm(y_acc, axis=1, keepdims=True) + 1e-8)
    g_gcf = run_gated_cf(y_gyro_unbiased, y_acc, dt, g_init=g_true[0])
    g_mad = run_madgwick_ahrs(y_gyro_unbiased, y_acc, dt, beta=0.06, g_init=g_true[0])
    g_fl_ol = run_complementary_attitude_filter(omega_vis_imu, np.zeros_like(omega_vis_imu), dt, beta=0.0, g_init=g_true[0])
    g_vis_fix = run_dual_rate_fixed(omega_vis_imu, dt, anc_1hz, alpha=0.65, g_init=g_true[0])
    g_vis_akf, _ = run_s2_akf(omega_vis_imu, dt, anc_1hz, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
    g_vis_blind, _ = run_s2_akf(omega_vis_imu, dt, anc_1hz, g_init=anc_1hz[keys_sorted[0]]["g_imu"], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
    g_vi_1hz, _ = run_s2_akf(y_gyro_unbiased, dt, anc_1hz, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
    g_vi_05hz, _ = run_s2_akf(y_gyro_unbiased, dt, anc_05hz, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
    g_vi_025hz, _ = run_s2_akf(y_gyro_unbiased, dt, anc_025hz, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)

    res = {
        "seq": seq_name,
        "n_frames": N,
        "duration_s": round(float(t_s[-1]), 1),
        "n_anchors_1hz": len(anc_1hz),
        "zeroshot_flow_gyro_mae_rad_s": round(gyro_flow_mae, 4),
        "puffin_1hz_singleframe_mae_deg": round(puffin_sf_mae, 2),
        "methods_mae_deg": {
            "hw_raw_accel": round(eval_attitude_vs_gt(g_raw, g_true)["tilt_geodesic_mae_deg"], 2),
            "hw_gated_cf": round(eval_attitude_vs_gt(g_gcf, g_true)["tilt_geodesic_mae_deg"], 2),
            "hw_madgwick": round(eval_attitude_vs_gt(g_mad, g_true)["tilt_geodesic_mae_deg"], 2),
            "pure_flow_openloop": round(eval_attitude_vs_gt(g_fl_ol, g_true)["tilt_geodesic_mae_deg"], 2),
            "ours_pure_vision_fixed": round(eval_attitude_vs_gt(g_vis_fix, g_true)["tilt_geodesic_mae_deg"], 2),
            "ours_pure_vision_s2akf": round(eval_attitude_vs_gt(g_vis_akf, g_true)["tilt_geodesic_mae_deg"], 2),
            "ours_pure_vision_blind": round(eval_attitude_vs_gt(g_vis_blind, g_true)["tilt_geodesic_mae_deg"], 2),
            "ours_vi_1_0hz": round(eval_attitude_vs_gt(g_vi_1hz, g_true)["tilt_geodesic_mae_deg"], 2),
            "ours_vi_0_5hz": round(eval_attitude_vs_gt(g_vi_05hz, g_true)["tilt_geodesic_mae_deg"], 2),
            "ours_vi_0_25hz": round(eval_attitude_vs_gt(g_vi_025hz, g_true)["tilt_geodesic_mae_deg"], 2),
        },
        "outage_5s_end_deg": {
            "flow_openloop": round(eval_outage_euroc(omega_vis_imu, dt, t_s, g_true, anc_1hz, 5.0, "flow_openloop")["end_mae_deg"], 2),
            "ours_s2akf": round(eval_outage_euroc(omega_vis_imu, dt, t_s, g_true, anc_1hz, 5.0, "dual_akf")["end_mae_deg"], 2),
        },
        "outage_10s_end_deg": {
            "flow_openloop": round(eval_outage_euroc(omega_vis_imu, dt, t_s, g_true, anc_1hz, 10.0, "flow_openloop")["end_mae_deg"], 2),
            "ours_s2akf": round(eval_outage_euroc(omega_vis_imu, dt, t_s, g_true, anc_1hz, 10.0, "dual_akf")["end_mae_deg"], 2),
        },
    }
    print(f"\n[{seq_name}] SUMMARY:", json.dumps(res, indent=2), flush=True)
    return res


def main():
    # Only load Puffin model if either anchor cache is missing
    need_model = not (ROOT / "euroc_V1_03_difficult_puffin_1hz_anchors.json").exists() or not (ROOT / "euroc_MH_01_easy_puffin_1hz_anchors.json").exists()
    model = None
    if need_model:
        model = StandalonePuffinWorldCaption(
            ckpt_path=ROOT / "Puffin-World-Caption.pth",
            qwen_cfg_dir=ROOT / "qwen3_5_0_8b_cfg",
            radio_cfg_path=ROOT / "hconfig.json",
        )

    all_res = {}
    for seq_name in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
        all_res[seq_name] = eval_single_euroc_seq(seq_name, model=model)

    # Compute 3-sequence macro averages
    keys = list(all_res["V1_02_medium"]["methods_mae_deg"].keys())
    all_res["mean_3seqs"] = {
        k: round(float(np.mean([all_res[s]["methods_mae_deg"][k] for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]])), 2)
        for k in keys
    }
    out = ROOT / "euroc_multi_seq_results.json"
    out.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved 3-sequence EuRoC summary -> {out}", flush=True)
    print("3-SEQ MEAN:", json.dumps(all_res["mean_3seqs"], indent=2), flush=True)


if __name__ == "__main__":
    main()
