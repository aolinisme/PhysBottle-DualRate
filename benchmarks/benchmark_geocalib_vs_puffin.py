"""Head-to-head SOTA comparison: GeoCalib (ECCV 2024, official pinhole checkpoint) vs
Puffin-World-Caption (arXiv:2609.04196, 1.66B) on the EXACT same undistorted keyframes across:
  - UZH-FPV (indoor_9, outdoor_1, outdoor_5 @ 2 Hz, 160 keyframes)
  - EuRoC MAV (V1_02_medium, V1_03_difficult, MH_01_easy @ 1 Hz, 371 keyframes)

Evaluates single-frame MAE/P90, Pure-Vision S^2-AKF, Visual-Inertial S^2-AKF (Real Gyro + Anchor),
plus real GPU latency, VRAM, and parameter count on RTX 3070 8 GB.
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "geocalib_repo"))

from geocalib import GeoCalib
from run_sci_6dof_full import load_available_sequences
from run_sci_dual_rate_full import run_s2_akf
from sci_6dof_core import eval_attitude_vs_gt
from verify_puffin_world_zeroshot import build_undistort_maps, load_sequence_frames

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def run_geocalib_on_gray(model, gray_u: np.ndarray):
    rgb = cv2.cvtColor(gray_u, cv2.COLOR_GRAY2RGB)
    img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
    res = model.calibrate(img_t)
    g_cam = res["gravity"].vec3d[0].cpu().numpy().astype(np.float64)
    g_cam /= np.linalg.norm(g_cam) + 1e-12
    vfov_deg = math.degrees(float(res["camera"].vfov[0].item()))
    return g_cam, vfov_deg


def benchmark_geocalib_speed(model):
    n_params = sum(p.numel() for p in model.parameters())
    img = torch.rand(3, 480, 640, device=device)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(5):
            _ = model.calibrate(img)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            _ = model.calibrate(img)
        torch.cuda.synchronize()
        gpu_ms = 1000.0 * (time.perf_counter() - t0) / 30.0
    vram_mb = torch.cuda.max_memory_allocated() / 1024**2
    return {
        "params": n_params,
        "params_m": round(n_params / 1e6, 2),
        "gpu_ms": round(gpu_ms, 2),
        "gpu_fps": round(1000.0 / gpu_ms, 1),
        "peak_vram_mb": round(vram_mb, 1),
    }


def main():
    model = GeoCalib(weights=str(ROOT / "geocalib_repo/geocalib-pinhole.tar")).to(device).eval()
    eff = benchmark_geocalib_speed(model)
    print("GeoCalib Efficiency:", json.dumps(eff, indent=2), flush=True)

    results = {"geocalib_efficiency": eff, "uzh_fpv": {}, "euroc_mav": {}}

    # 1. UZH-FPV (exact same 2 Hz keyframes as Puffin-World)
    anc_uzh = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    for seq_name, proc_dir in [
        ("indoor_9", "processed_indoor_9"),
        ("outdoor_1", "processed_outdoor_1"),
        ("outdoor_5", "processed_outdoor_5"),
    ]:
        paths, _, _, _, calib_yaml = load_sequence_frames(seq_name)
        map1, map2, R_ci, vfov_calib = build_undistort_maps(calib_yaml, balance=0.0)
        seq = seqs[seq_name]
        s0, s1 = anc_uzh[seq_name]["s0"], anc_uzh[seq_name]["s1"] + 1
        dt = seq["dt"][s0:s1].astype(np.float64)
        yg = seq["y_gyro"][s0:s1].astype(np.float64)
        om_flow = np.load(ROOT / f"cached_flow_tcn_{seq_name}.npz")["g_hat"].astype(np.float64)

        gt = np.loadtxt(ROOT / proc_dir / "groundtruth.txt")
        gi = np.clip(np.searchsorted(gt[:, 0], seq["t_start"][s0:s1]), 0, len(gt) - 1)
        R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
        g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))

        anc_gc, anc_pw = {}, {}
        sf_gc, sf_pw = [], []
        for a in anc_uzh[seq_name]["anchors"]:
            rel_idx = int(a["rel_idx"])
            idx = int(a["idx"])
            vert = float(a["cues"]["vert_edge_density"])
            gray_u = cv2.remap(cv2.imread(str(paths[idx]), cv2.IMREAD_GRAYSCALE), map1, map2, cv2.INTER_LINEAR)
            g_cam_gc, vfov_gc = run_geocalib_on_gray(model, gray_u)
            g_imu_gc = R_ci.T @ g_cam_gc
            g_imu_gc /= np.linalg.norm(g_imu_gc) + 1e-12
            anc_gc[rel_idx] = {
                "g_imu": g_imu_gc,
                "vfov_err": abs(vfov_gc - vfov_calib),
                "vert_edge": vert,
            }
            sf_gc.append(math.degrees(math.acos(np.clip(np.dot(g_imu_gc, g_true[rel_idx]), -1.0, 1.0))))
            if a["parsed"]:
                g_imu_pw = np.array(a["g_imu"], dtype=np.float64)
                anc_pw[rel_idx] = {
                    "g_imu": g_imu_pw,
                    "vfov_err": float(a["vfov_abs_diff_deg"]),
                    "vert_edge": vert,
                }
                sf_pw.append(math.degrees(math.acos(np.clip(np.dot(g_imu_pw, g_true[rel_idx]), -1.0, 1.0))))

        # Evaluate S^2-AKF with identical canonical hyperparameters (matching Table 3!) for both GeoCalib & Puffin-World
        g_vis_gc, _ = run_s2_akf(om_flow, dt, anc_gc, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        g_vis_pw, _ = run_s2_akf(om_flow, dt, anc_pw, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        g_vi_gc, _ = run_s2_akf(yg, dt, anc_gc, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
        g_vi_pw, _ = run_s2_akf(yg, dt, anc_pw, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)

        results["uzh_fpv"][seq_name] = {
            "n_keyframes": len(sf_gc),
            "geocalib_sf_mae_deg": round(float(np.mean(sf_gc)), 2),
            "puffin_sf_mae_deg": round(float(np.mean(sf_pw)), 2),
            "geocalib_pure_vision_s2akf_deg": round(eval_attitude_vs_gt(g_vis_gc, g_true)["tilt_geodesic_mae_deg"], 2),
            "puffin_pure_vision_s2akf_deg": round(eval_attitude_vs_gt(g_vis_pw, g_true)["tilt_geodesic_mae_deg"], 2),
            "geocalib_vi_2hz_deg": round(eval_attitude_vs_gt(g_vi_gc, g_true)["tilt_geodesic_mae_deg"], 2),
            "puffin_vi_2hz_deg": round(eval_attitude_vs_gt(g_vi_pw, g_true)["tilt_geodesic_mae_deg"], 2),
        }
        print(f"[UZH {seq_name}]", results["uzh_fpv"][seq_name], flush=True)

    # 2. EuRoC MAV (exact same 1 Hz keyframes across all 3 sequences)
    for seq_name in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
        eu_dir = ROOT / f"euroc_{seq_name}/mav0"
        cam_cfg = yaml.safe_load((eu_dir / "cam0/sensor.yaml").read_text())
        R_ic = np.array(cam_cfg["T_BS"]["data"], dtype=np.float64).reshape(4, 4)[:3, :3]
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
        imu_ts, imu_g = imu[:, 0].astype(np.int64), imu[:, 1:4]
        gt = np.loadtxt(eu_dir / "state_groundtruth_estimate0/data.csv", delimiter=",", skiprows=1)
        gt_ts, gt_q = gt[:, 0].astype(np.int64), gt[:, 4:8]

        valid = (cam_ts_all >= gt_ts[0]) & (cam_ts_all <= gt_ts[-1])
        cam_ts = cam_ts_all[valid]
        cam_files = [cam_files_all[i] for i in np.where(valid)[0]]
        N = len(cam_ts)
        t_s = (cam_ts - cam_ts[0]) / 1e9
        dt = np.empty(N, dtype=np.float64); dt[0] = 0.05; dt[1:] = np.diff(t_s)

        # Auto stationary gyro bias
        win_n = 300
        search_end = min(len(imu_g), int(np.searchsorted(imu_ts, cam_ts[0] + int(45e9))))
        best_std, bw = 1e9, np.zeros(3)
        for j0 in range(0, max(1, search_end - win_n), 40):
            seg = imu_g[j0 : j0 + win_n]
            sv = float(seg.std(axis=0).max())
            if sv < best_std:
                best_std, bw = sv, seg.mean(axis=0)

        yg = np.zeros((N, 3), dtype=np.float64)
        g_true = np.zeros((N, 3), dtype=np.float64)
        for k in range(N):
            t0 = cam_ts[k - 1] if k > 0 else cam_ts[0] - int(5e7)
            t1 = cam_ts[k]
            i0 = int(np.searchsorted(imu_ts, t0, side="left"))
            i1 = int(np.searchsorted(imu_ts, t1, side="right"))
            yg[k] = (imu_g[min(i0, len(imu_ts) - 1)] if i1 <= i0 else imu_g[i0:i1].mean(0)) - bw
            jg = int(np.clip(np.searchsorted(gt_ts, t1), 0, len(gt_ts) - 1))
            qw, qx, qy, qz = gt_q[jg]
            g_true[k] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix().T @ np.array([0.0, 0.0, 1.0])
            g_true[k] /= np.linalg.norm(g_true[k]) + 1e-12

        flow_path = ROOT / ("euroc_v1_02_zeroshot_flow_gyro.npy" if seq_name == "V1_02_medium" else f"euroc_{seq_name}_zeroshot_flow_gyro.npy")
        om_flow = np.load(flow_path)
        anc_json = ROOT / ("euroc_v1_02_puffin_1hz_anchors.json" if seq_name == "V1_02_medium" else f"euroc_{seq_name}_puffin_1hz_anchors.json")
        anc_data = json.loads(anc_json.read_text(encoding="utf-8"))

        anc_gc, anc_pw = {}, {}
        sf_gc, sf_pw = [], []
        for a in anc_data["anchors"]:
            idx = int(a["idx"])
            vert = float(a["cues"]["vert_edge_density"])
            gray_u = cv2.remap(cv2.imread(str(cam_files[idx]), cv2.IMREAD_GRAYSCALE), map1, map2, cv2.INTER_LINEAR)
            g_cam_gc, vfov_gc = run_geocalib_on_gray(model, gray_u)
            g_imu_gc = R_ci.T @ g_cam_gc
            g_imu_gc /= np.linalg.norm(g_imu_gc) + 1e-12
            anc_gc[idx] = {"g_imu": g_imu_gc, "vfov_err": abs(vfov_gc - vfov_calib), "vert_edge": vert}
            sf_gc.append(math.degrees(math.acos(np.clip(np.dot(g_imu_gc, g_true[idx]), -1.0, 1.0))))
            if a["parsed"]:
                g_imu_pw = np.array(a["g_imu"], dtype=np.float64)
                anc_pw[idx] = {"g_imu": g_imu_pw, "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": vert}
                sf_pw.append(math.degrees(math.acos(np.clip(np.dot(g_imu_pw, g_true[idx]), -1.0, 1.0))))

        g_vis_gc, _ = run_s2_akf(om_flow, dt, anc_gc, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        g_vis_pw, _ = run_s2_akf(om_flow, dt, anc_pw, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        g_vi_gc, _ = run_s2_akf(yg, dt, anc_gc, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
        g_vi_pw, _ = run_s2_akf(yg, dt, anc_pw, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)

        results["euroc_mav"][seq_name] = {
            "n_keyframes": len(sf_gc),
            "geocalib_sf_mae_deg": round(float(np.mean(sf_gc)), 2),
            "puffin_sf_mae_deg": round(float(np.mean(sf_pw)), 2),
            "geocalib_pure_vision_s2akf_deg": round(eval_attitude_vs_gt(g_vis_gc, g_true)["tilt_geodesic_mae_deg"], 2),
            "puffin_pure_vision_s2akf_deg": round(eval_attitude_vs_gt(g_vis_pw, g_true)["tilt_geodesic_mae_deg"], 2),
            "geocalib_vi_1hz_deg": round(eval_attitude_vs_gt(g_vi_gc, g_true)["tilt_geodesic_mae_deg"], 2),
            "puffin_vi_1hz_deg": round(eval_attitude_vs_gt(g_vi_pw, g_true)["tilt_geodesic_mae_deg"], 2),
        }
        print(f"[EuRoC {seq_name}]", results["euroc_mav"][seq_name], flush=True)

    out_path = ROOT / "geocalib_vs_puffin_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
