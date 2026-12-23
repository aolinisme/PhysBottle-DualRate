"""4th Independent Heterogeneous Platform Validation: TUM-VI Handheld/Wearable AR Benchmark
(IDS UI-3241LE 20 Hz 512x512 equidistant 195-deg fisheye + Bosch BMI160 200 Hz IMU + 120 Hz OptiTrack 6-DoF GT).

100% ZERO-TRAINING, ZERO-RETUNING evaluation on unseen handheld sequences (room4, room1):
  - Uses EXACT canonical S^2-AKF hyperparameters (sigma_gyro=0.22 PV / 0.03 VI, sigma_vlm=5.0,
    sigma_fov=15.0, vert_ref=0.012, mahal_thresh=3.0) with ZERO tuning on TUM-VI!
  - Evaluates Raw Accel, Mahony (2008), Madgwick (2011), VQF (2023, 20 Hz & native 200 Hz raw/unbiased),
    Gated-CF, Flow Open-Loop, Puffin-World-Caption (1.66B) vs GeoCalib (ECCV 2024) head-to-head,
    Ours Pure-Vision S^2-AKF (Aligned & 100% Blind-Init), Ours VI S^2-AKF (1.0/0.5/0.25 Hz, Aligned & Blind),
    5s/10s IMU Blackout survival, and High-G stratification.
  - Saves tumvi_handheld_results.json and publication-grade 300-DPI fig_sci_tumvi_4th_platform.png.
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "geocalib_repo"))

from benchmark_vqf_mahony_9seqs import run_mahony_so3, run_vqf_filter
from extract_puffin_world_2hz_anchors import image_structure_cues
from geocalib import GeoCalib
from run_euroc_cross_dataset import estimate_rotational_gyro_from_flow, eval_outage_euroc
from run_sci_dual_rate_full import run_dual_rate_fixed, run_gated_cf, run_madgwick_ahrs, run_s2_akf
from sci_6dof_core import eval_attitude_vs_gt, run_complementary_attitude_filter
from verify_puffin_world_zeroshot import (
    PROMPT_CAPTION,
    StandalonePuffinWorldCaption,
    gravity_from_rp,
    parse_camera_params,
    preprocess_rgb_to_puffin,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Official TUM-VI 512x512 cam0 equidistant calibration (verified identically in OpenVINS & ORB-SLAM3)
TUMVI_K = np.array([
    [190.97847715128717, 0.0, 254.93170605935475],
    [0.0, 190.9733070521226, 256.8974428996504],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
TUMVI_D = np.array([0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202, 0.00020293673591811182], dtype=np.float64)
# T_cam_imu[:3, :3]: rotation from IMU body frame to cam0 frame (R_ItoC)
TUMVI_R_CI = np.array([
    [-0.9995250378696743, 0.029615343885863205, -0.008522328211654736],
    [0.0075019185074052044, -0.03439736061393144, -0.9993800792498829],
    [-0.02989013031643309, -0.998969345370175, 0.03415885127385616],
], dtype=np.float64)
TUMVI_R_IC = TUMVI_R_CI.T  # cam0 -> IMU body frame


GAMMA_LUT = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** (1.0 / 2.2)) * 255.0, 0, 255).astype(np.uint8)


def read_tumvi_undistorted_srgb(path: Path, map1, map2) -> np.ndarray:
    """Undistort linear photometric TUM-VI frame and apply standard sRGB gamma (1/2.2)."""
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    u = cv2.remap(raw, map1, map2, cv2.INTER_LINEAR)
    return cv2.LUT(u, GAMMA_LUT)


def build_tumvi_pinhole_maps(out_size=512, f_new=256.0):
    """Undistort 195-deg KB4 fisheye into clean zero-black-border 90-deg rectilinear pinhole."""
    Knew = np.array([
        [f_new, 0.0, out_size / 2.0],
        [0.0, f_new, out_size / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        TUMVI_K, TUMVI_D, np.eye(3), Knew, (out_size, out_size), cv2.CV_16SC2
    )
    vfov_deg = 2.0 * math.degrees(math.atan(out_size / (2.0 * f_new)))
    return Knew, map1, map2, vfov_deg


def load_tumvi_sequence(seq_name: str):
    tdir = ROOT / f"tumvi_{seq_name}"
    Knew, map1, map2, vfov_calib = build_tumvi_pinhole_maps(512, 256.0)

    cam_rows = [l.strip().split(",") for l in (tdir / "cam0/data.csv").read_text().splitlines()[1:] if l.strip()]
    cam_ts_all = np.array([int(r[0]) for r in cam_rows], dtype=np.int64)
    cam_files_all = [tdir / "cam0/data" / r[1] for r in cam_rows]

    imu = np.loadtxt(tdir / "imu0/data.csv", delimiter=",", skiprows=1)
    imu_ts = imu[:, 0].astype(np.int64)
    imu_g = imu[:, 1:4].astype(np.float64)
    imu_a = imu[:, 4:7].astype(np.float64)

    # gt_imu.txt: timestamp(s) tx ty tz qx qy qz qw (120 Hz Vicon GT in IMU frame)
    gt = np.loadtxt(tdir / "gt_imu.txt", comments="#")
    gt_ts = np.round(gt[:, 0] * 1e9).astype(np.int64)
    gt_q_xyzw = gt[:, 4:8].astype(np.float64)

    # Strictly keep camera frames within GT overlap
    t_lo = max(gt_ts[0], imu_ts[0])
    t_hi = min(gt_ts[-1], imu_ts[-1])
    valid = (cam_ts_all >= t_lo) & (cam_ts_all <= t_hi)
    cam_ts = cam_ts_all[valid]
    cam_files = [cam_files_all[i] for i in np.where(valid)[0]]
    N = len(cam_ts)
    t_s = (cam_ts - cam_ts[0]) / 1e9
    dt = np.empty(N, dtype=np.float64); dt[0] = 0.05; dt[1:] = np.diff(t_s)

    # Truly stationary gyro bias check: only subtract bias if rig is genuinely stationary (low |w| AND low std)
    win_n = 300
    search_end = min(len(imu_g), int(np.searchsorted(imu_ts, cam_ts[0] + int(45e9))))
    best_score, bw = 1e9, np.zeros(3)
    for j0 in range(0, max(1, search_end - win_n), 40):
        seg = imu_g[j0 : j0 + win_n]
        sc = float(np.linalg.norm(seg, axis=1).mean() + 2.0 * seg.std(axis=0).max())
        if sc < best_score:
            best_score = sc
            if sc < 0.05:
                bw = seg.mean(axis=0)
    if best_score >= 0.05:
        bw = np.zeros(3, dtype=np.float64)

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
        R_wb = Rotation.from_quat(gt_q_xyzw[jg]).as_matrix()
        g_true[k] = R_wb.T @ np.array([0.0, 0.0, 1.0])
        g_true[k] /= np.linalg.norm(g_true[k]) + 1e-12

    # Physical alignment sanity check: compare quiet-frame accelerometer unit vector vs g_true
    a_norm = np.linalg.norm(ya, axis=1)
    a_u = ya / (a_norm[:, None] + 1e-8)
    quiet = np.abs(a_norm - 9.81) < 0.5
    ang_pos = float(np.degrees(np.arccos(np.clip(np.sum(a_u[quiet] * g_true[quiet], axis=1), -1.0, 1.0))).mean())
    ang_neg = float(np.degrees(np.arccos(np.clip(np.sum(a_u[quiet] * (-g_true[quiet]), axis=1), -1.0, 1.0))).mean())
    print(f"[TUM-VI {seq_name}] N={N} ({t_s[-1]:.1f}s @ {N/t_s[-1]:.1f}Hz) | bw={np.round(bw,4)} | quiet accel vs +g_true: {ang_pos:.2f} deg (vs -g: {ang_neg:.2f} deg)", flush=True)
    assert ang_pos < 10.0, f"Unexpected gravity convention on TUM-VI {seq_name}: pos={ang_pos:.2f}, neg={ang_neg:.2f}"

    # Native 200 Hz IMU slice aligned to camera start..end
    j0_200 = int(np.searchsorted(imu_ts, cam_ts[0]))
    j1_200 = min(len(imu_ts), int(np.searchsorted(imu_ts, cam_ts[-1])) + 1)
    imu_ts_200 = imu_ts[j0_200:j1_200]
    imu_g_200_raw = imu_g[j0_200:j1_200]
    imu_g_200_unb = imu_g_200_raw - bw
    imu_a_200 = imu_a[j0_200:j1_200]
    idx_200_to_cam = np.clip(np.searchsorted(imu_ts_200, cam_ts), 0, len(imu_ts_200) - 1)

    # Training-free calibrated pinhole rotational optical-flow gyro (cached)
    flow_cache = ROOT / f"tumvi_{seq_name}_zeroshot_flow_gyro.npy"
    if flow_cache.exists():
        omega_vis_imu = np.load(flow_cache)
    else:
        t_f = time.time()
        omega_vis_imu = np.zeros((N, 3), dtype=np.float64)
        prev_u = read_tumvi_undistorted_srgb(cam_files[0], map1, map2)
        for k in range(1, N):
            curr_u = read_tumvi_undistorted_srgb(cam_files[k], map1, map2)
            w_cam = estimate_rotational_gyro_from_flow(prev_u, curr_u, Knew, float(dt[k]))
            omega_vis_imu[k] = TUMVI_R_IC @ w_cam
            prev_u = curr_u
            if k % 500 == 0 or k == N - 1:
                print(f"  [{seq_name}] Zero-shot flow gyro: {k+1}/{N} ({time.time()-t_f:.1f}s)", flush=True)
        np.save(flow_cache, omega_vis_imu)

    corr_axes = [float(np.corrcoef(omega_vis_imu[1:, ax], yg[1:, ax])[0, 1]) for ax in range(3)]
    flow_mae = float(np.mean(np.abs(omega_vis_imu[1:] - yg[1:])))
    print(f"  [{seq_name}] Flow-gyro vs Bosch BMI160: MAE={flow_mae:.4f} rad/s, r={[round(c,3) for c in corr_axes]}", flush=True)

    return {
        "seq": seq_name, "N": N, "t_s": t_s, "dt": dt, "cam_files": cam_files,
        "Knew": Knew, "map1": map1, "map2": map2, "vfov_calib": vfov_calib,
        "yg": yg, "ya": ya, "g_true": g_true, "omega_vis_imu": omega_vis_imu,
        "flow_gyro_mae": flow_mae, "flow_gyro_corr": corr_axes,
        "imu_ts_200": imu_ts_200, "imu_g_200_raw": imu_g_200_raw, "imu_g_200_unb": imu_g_200_unb,
        "imu_a_200": imu_a_200, "idx_200_to_cam": idx_200_to_cam,
    }


def extract_or_load_anchors(packs):
    pw_anchors, gc_anchors = {}, {}
    pw_model, gc_model = None, None

    # 1. Puffin-World-Caption 1.66B (1 Hz, stride=20 @ 20 fps)
    for seq, p in packs.items():
        cache = ROOT / f"tumvi_{seq}_puffin_1hz_anchors.json"
        idxs = list(range(0, p["N"], 20))
        if cache.exists():
            recs = json.loads(cache.read_text(encoding="utf-8"))["anchors"]
        else:
            if pw_model is None:
                pw_model = StandalonePuffinWorldCaption(
                    ckpt_path=ROOT / "Puffin-World-Caption.pth",
                    qwen_cfg_dir=ROOT / "qwen3_5_0_8b_cfg",
                    radio_cfg_path=ROOT / "hconfig.json",
                )
            print(f"[TUM-VI {seq}] Extracting 1 Hz Puffin-World-Caption anchors ({len(idxs)} keyframes)...", flush=True)
            recs = []
            t0 = time.time()
            for start in range(0, len(idxs), 8):
                sub = idxs[start : start + 8]
                tensors, cues_l = [], []
                for idx in sub:
                    gu = read_tumvi_undistorted_srgb(p["cam_files"][idx], p["map1"], p["map2"])
                    cues_l.append(image_structure_cues(gu))
                    tensors.append(preprocess_rgb_to_puffin(cv2.cvtColor(gu, cv2.COLOR_GRAY2RGB), image_size=640))
                texts = pw_model.understand_batch(tensors, prompt=PROMPT_CAPTION, max_new_tokens=220)
                for idx, txt, cues in zip(sub, texts, cues_l):
                    parsed = parse_camera_params(txt)
                    rec = {"idx": int(idx), "t_s": float(p["t_s"][idx]), "parsed": parsed is not None, "cues": cues}
                    if parsed is not None:
                        r_p, p_p, f_p, _, _ = parsed
                        g_cam = gravity_from_rp(r_p, p_p)
                        g_imu = TUMVI_R_IC @ g_cam
                        g_imu /= np.linalg.norm(g_imu) + 1e-12
                        rec.update({
                            "pred_roll_deg": math.degrees(r_p),
                            "pred_pitch_deg": math.degrees(p_p),
                            "pred_vfov_deg": math.degrees(f_p),
                            "vfov_abs_diff_deg": abs(math.degrees(f_p) - p["vfov_calib"]),
                            "g_cam": [float(x) for x in g_cam],
                            "g_imu": [float(x) for x in g_imu],
                        })
                    recs.append(rec)
                if (start + 8) % 40 == 0 or start + 8 >= len(idxs):
                    print(f"  [{seq}] Puffin {min(start+8, len(idxs))}/{len(idxs)} ({time.time()-t0:.1f}s)", flush=True)
            cache.write_text(json.dumps({"seq": f"TUM-VI_{seq}", "vfov_calib_deg": p["vfov_calib"], "anchors": recs}, indent=2), encoding="utf-8")
        pw_anchors[seq] = {
            int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in recs if a.get("parsed", False)
        }
    if pw_model is not None:
        del pw_model
        torch.cuda.empty_cache()

    # 2. GeoCalib (ECCV 2024) on identical 1 Hz keyframes
    for seq, p in packs.items():
        cache = ROOT / f"tumvi_{seq}_geocalib_1hz_anchors.json"
        idxs = list(range(0, p["N"], 20))
        if cache.exists():
            recs = json.loads(cache.read_text(encoding="utf-8"))["anchors"]
        else:
            if gc_model is None:
                gc_model = GeoCalib(weights=str(ROOT / "geocalib_repo/geocalib-pinhole.tar")).to(device).eval()
            print(f"[TUM-VI {seq}] Running GeoCalib (ECCV 2024) on {len(idxs)} keyframes...", flush=True)
            recs = []
            with torch.no_grad():
                for idx in idxs:
                    gu = read_tumvi_undistorted_srgb(p["cam_files"][idx], p["map1"], p["map2"])
                    cues = image_structure_cues(gu)
                    rgb = cv2.cvtColor(gu, cv2.COLOR_GRAY2RGB)
                    img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
                    res = gc_model.calibrate(img_t)
                    g_cam = res["gravity"].vec3d[0].cpu().numpy().astype(np.float64)
                    g_cam /= np.linalg.norm(g_cam) + 1e-12
                    vfov_gc = math.degrees(float(res["camera"].vfov[0].item()))
                    g_imu = TUMVI_R_IC @ g_cam
                    g_imu /= np.linalg.norm(g_imu) + 1e-12
                    recs.append({
                        "idx": int(idx), "cues": cues, "pred_vfov_deg": vfov_gc,
                        "vfov_abs_diff_deg": abs(vfov_gc - p["vfov_calib"]),
                        "g_imu": [float(x) for x in g_imu],
                    })
            cache.write_text(json.dumps({"seq": f"TUM-VI_{seq}", "vfov_calib_deg": p["vfov_calib"], "anchors": recs}, indent=2), encoding="utf-8")
        gc_anchors[seq] = {
            int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in recs
        }
    if gc_model is not None:
        del gc_model
        torch.cuda.empty_cache()

    return pw_anchors, gc_anchors


def err_deg(g1, g2):
    return np.degrees(np.arccos(np.clip(np.sum(g1 * g2, axis=1), -1.0, 1.0)))


def make_tumvi_figure(packs, traces, results):
    """Create crisp 3-panel IEEE-style 300-DPI English figure for the 4th independent platform (TUM-VI)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.8, "axes.labelsize": 9.2,
        "axes.titlesize": 9.6, "legend.fontsize": 7.6, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
    })
    fig = plt.figure(figsize=(13.2, 4.1), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.35, 1.15], wspace=0.28)

    # Panel (a): Undistorted 90-deg rectilinear handheld AR view from TUM-VI room4 with gravity projection
    ax0 = fig.add_subplot(gs[0, 0])
    p4 = packs["room4"]
    sample_idx = min(len(p4["cam_files"]) - 1, 600)
    gu = read_tumvi_undistorted_srgb(p4["cam_files"][sample_idx], p4["map1"], p4["map2"])
    rgb = cv2.cvtColor(gu, cv2.COLOR_GRAY2RGB)
    # Draw true & estimated horizon/gravity arrows on camera image
    H, W = gu.shape
    cx, cy = W / 2.0, H / 2.0
    for g_vec, col, lbl in [
        (TUMVI_R_CI @ p4["g_true"][sample_idx], "#16A34A", "OptiTrack GT"),
        (TUMVI_R_CI @ traces["room4"]["vi_1hz"][sample_idx], "#2563EB", "Ours VI S2-AKF"),
    ]:
        # Gravity vector in image plane (note: g_cam points UP, downward gravity is -g_cam -> project x, y)
        dx, dy = -g_vec[0], -g_vec[1]
        dn = math.hypot(dx, dy) + 1e-6
        L = 105.0
        ax0.annotate("", xy=(cx + L * dx / dn, cy + L * dy / dn), xytext=(cx, cy),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=2.3, mutation_scale=13))
        # Horizon perpendicular
        hx, hy = -dy / dn, dx / dn
        ax0.plot([cx - 170 * hx, cx + 170 * hx], [cy - 170 * hy, cy + 170 * hy], color=col, lw=1.6, ls="--" if "GT" in lbl else "-", label=lbl)
    ax0.imshow(rgb)
    ax0.set_xlim(0, W); ax0.set_ylim(H, 0)
    ax0.set_xticks([]); ax0.set_yticks([])
    ax0.set_title("(a) TUM-VI Handheld AR (90° Rectified)", fontweight="bold", pad=6)
    ax0.legend(loc="lower left", framealpha=0.88, edgecolor="#CBD5E1")

    # Panel (b): Time-series tilt error on TUM-VI room4 (Ours VI vs Raw Accel / Madgwick / VQF)
    ax1 = fig.add_subplot(gs[0, 1])
    t = p4["t_s"]
    e_raw = err_deg(p4["ya"] / (np.linalg.norm(p4["ya"], axis=1, keepdims=True) + 1e-8), p4["g_true"])
    e_mad = err_deg(traces["room4"]["madgwick"], p4["g_true"])
    e_vqf = err_deg(traces["room4"]["vqf_200_raw"], p4["g_true"])
    e_pv = err_deg(traces["room4"]["pv_1hz"], p4["g_true"])
    e_vi = err_deg(traces["room4"]["vi_1hz"], p4["g_true"])
    ax1.plot(t, e_raw, color="#CBD5E1", lw=0.75, alpha=0.8, label=f"Raw Accel ({e_raw.mean():.2f}°)")
    ax1.plot(t, e_mad, color="#D97706", lw=1.1, alpha=0.85, label=f"Madgwick ({e_mad.mean():.2f}°)")
    ax1.plot(t, e_vqf, color="#7C3AED", lw=1.1, alpha=0.85, label=f"VQF 200 Hz Raw ({e_vqf.mean():.2f}°)")
    ax1.plot(t, e_pv, color="#0891B2", lw=1.2, alpha=0.9, label=f"Ours Pure-Vis ({e_pv.mean():.2f}°)")
    ax1.plot(t, e_vi, color="#DC2626", lw=1.55, label=f"Ours VI 1 Hz ({e_vi.mean():.2f}°)")
    ax1.set_xlim(t[0], t[-1])
    ax1.set_ylim(0, min(25.0, float(np.percentile(e_raw, 98)) * 1.15))
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("6-DoF Tilt Geodesic Error (deg)")
    ax1.set_title("(b) Zero-Training Tracking on TUM-VI room4", fontweight="bold", pad=6)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", ncol=2, framealpha=0.9, fontsize=7.0)

    # Panel (c): Mean 2-seq TUM-VI summary bar comparison across methods
    ax2 = fig.add_subplot(gs[0, 2])
    m = results["mean_2seqs"]
    labels = ["Raw\nAccel", "Flow\nOpen", "Mahony\n2008", "Madgwick\n2011", "VQF 200\nRaw", "Ours PV\n(Zero-IMU)", "Ours VI\n(0.5 Hz)", "Ours VI\n(1.0 Hz)"]
    vals = [m["raw_accel_mae"], m["flow_openloop_mae"], m["mahony_mae"], m["madgwick_mae"], m["vqf_200hz_raw_mae"], m["ours_pv_1hz_mae"], m["ours_vi_05hz_mae"], m["ours_vi_1hz_mae"]]
    cols = ["#94A3B8", "#64748B", "#F59E0B", "#EA580C", "#7C3AED", "#0891B2", "#2563EB", "#DC2626"]
    bars = ax2.bar(np.arange(len(labels)), vals, color=cols, width=0.62, edgecolor="#1E293B", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + max(vals) * 0.02, f"{v:.2f}°", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels, fontsize=7.1)
    ax2.set_ylabel("Mean 6-DoF Tilt MAE (deg)")
    ax2.set_ylim(0, max(vals) * 1.18)
    ax2.set_title("(c) TUM-VI 2-Seq Mean (Zero-Retuning)", fontweight="bold", pad=6)
    ax2.grid(True, axis="y", ls="--", alpha=0.35)

    out_png = ROOT / "fig_sci_tumvi_4th_platform.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png.name}", flush=True)


def main():
    seqs = [s for s in ["room4", "room1"] if (ROOT / f"tumvi_{s}/cam0/data.csv").exists()]
    assert len(seqs) >= 1, "No extracted TUM-VI sequences found!"
    print(f"=== Evaluating 4th Independent Platform: TUM-VI {seqs} ===", flush=True)
    packs = {s: load_tumvi_sequence(s) for s in seqs}
    pw_anchors, gc_anchors = extract_or_load_anchors(packs)

    results = {"sequences": {}, "high_g_pooled": {}}
    traces = {}
    pool_dyn = []
    pool_errs = {"raw_accel": [], "mahony": [], "madgwick": [], "vqf_200_raw": [], "vqf_200_unb": [], "ours_vi_1hz": [], "ours_vi_05hz": []}

    for seq in seqs:
        p = packs[seq]
        yg, ya, dt, g_true, om_flow = p["yg"], p["ya"], p["dt"], p["g_true"], p["omega_vis_imu"]
        anc_pw = pw_anchors[seq]
        anc_gc = gc_anchors[seq]
        keys_pw = sorted(anc_pw.keys())
        keys_gc = sorted(anc_gc.keys())
        anc_pw_05 = {k: anc_pw[k] for k in keys_pw[::2]}
        anc_pw_025 = {k: anc_pw[k] for k in keys_pw[::4]}
        anc_gc_05 = {k: anc_gc[k] for k in keys_gc[::2]}

        # Hardware IMU & Pure-Flow Baselines
        g_raw = ya / (np.linalg.norm(ya, axis=1, keepdims=True) + 1e-8)
        g_mah = run_mahony_so3(yg, ya, dt, kp=1.0, ki=0.02, g_init=g_true[0])
        g_mad = run_madgwick_ahrs(yg, ya, dt, beta=0.04, g_init=g_true[0])
        g_mad_bl = run_madgwick_ahrs(yg, ya, dt, beta=0.04, g_init=None)
        g_gcf = run_gated_cf(yg, ya, dt, beta0=0.04, sigma_a=1.0, g_init=g_true[0])
        g_vqf_20 = run_vqf_filter(yg, ya, float(np.median(dt)), offline=False)
        dt_200 = float(np.median(np.diff(p["imu_ts_200"]))) / 1e9
        g_vqf_200_raw = run_vqf_filter(p["imu_g_200_raw"], p["imu_a_200"], dt_200, offline=False)[p["idx_200_to_cam"]]
        g_vqf_200_unb = run_vqf_filter(p["imu_g_200_unb"], p["imu_a_200"], dt_200, offline=False)[p["idx_200_to_cam"]]
        g_flow_ol = run_complementary_attitude_filter(om_flow, np.zeros_like(om_flow), dt, beta=0.0, g_init=g_true[0])

        # Single-frame Puffin vs GeoCalib
        sf_pw = eval_attitude_vs_gt(np.stack([anc_pw[k]["g_imu"] for k in keys_pw]), g_true[keys_pw])["tilt_geodesic_mae_deg"]
        sf_gc = eval_attitude_vs_gt(np.stack([anc_gc[k]["g_imu"] for k in keys_gc]), g_true[keys_gc])["tilt_geodesic_mae_deg"]

        # Ours S^2-AKF (EXACT canonical hyperparameters from EuRoC/UZH/KITTI, ZERO tuning!)
        g0_bl = anc_pw[keys_pw[0]]["g_imu"]
        g_pv_fix = run_dual_rate_fixed(om_flow, dt, anc_pw, alpha=0.25, g_init=g_true[0])
        g_pv_akf, _ = run_s2_akf(om_flow, dt, anc_pw, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        g_pv_bl, _ = run_s2_akf(om_flow, dt, anc_pw, g_init=g0_bl, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_pv_gc, _ = run_s2_akf(om_flow, dt, anc_gc, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)

        g_vi_1hz, _ = run_s2_akf(yg, dt, anc_pw, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
        g_vi_1hz_bl, _ = run_s2_akf(yg, dt, anc_pw, g_init=g0_bl, sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi_05hz, _ = run_s2_akf(yg, dt, anc_pw_05, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
        g_vi_05hz_bl, _ = run_s2_akf(yg, dt, anc_pw_05, g_init=g0_bl, sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=15.0)
        g_vi_025hz, _ = run_s2_akf(yg, dt, anc_pw_025, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
        g_vi_gc_1hz, _ = run_s2_akf(yg, dt, anc_gc, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
        g_vi_gc_05hz, _ = run_s2_akf(yg, dt, anc_gc_05, g_init=g_true[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)

        # 5s & 10s IMU Blackout Survival
        out5_ol = eval_outage_euroc(om_flow, dt, p["t_s"], g_true, anc_pw, outage_sec=5.0, mode="flow_openloop")
        out5_akf = eval_outage_euroc(om_flow, dt, p["t_s"], g_true, anc_pw, outage_sec=5.0, mode="dual_akf")
        out10_ol = eval_outage_euroc(om_flow, dt, p["t_s"], g_true, anc_pw, outage_sec=10.0, mode="flow_openloop")
        out10_akf = eval_outage_euroc(om_flow, dt, p["t_s"], g_true, anc_pw, outage_sec=10.0, mode="dual_akf")

        def mae(g): return round(eval_attitude_vs_gt(g, g_true)["tilt_geodesic_mae_deg"], 2)
        def rmse(g): return round(eval_attitude_vs_gt(g, g_true)["tilt_geodesic_rmse_deg"], 2)

        rec = {
            "n_frames": p["N"], "duration_s": round(float(p["t_s"][-1]), 1),
            "n_anchors_parsed": len(anc_pw), "flow_gyro_mae_rad_s": round(p["flow_gyro_mae"], 4),
            "raw_accel_mae": mae(g_raw), "raw_accel_rmse": rmse(g_raw),
            "flow_openloop_mae": mae(g_flow_ol),
            "mahony_mae": mae(g_mah), "mahony_rmse": rmse(g_mah),
            "madgwick_mae": mae(g_mad), "madgwick_rmse": rmse(g_mad), "madgwick_blind_mae": mae(g_mad_bl),
            "gated_cf_mae": mae(g_gcf),
            "vqf_20hz_unb_mae": mae(g_vqf_20),
            "vqf_200hz_raw_mae": mae(g_vqf_200_raw), "vqf_200hz_raw_rmse": rmse(g_vqf_200_raw),
            "vqf_200hz_unb_mae": mae(g_vqf_200_unb), "vqf_200hz_unb_rmse": rmse(g_vqf_200_unb),
            "puffin_sf_mae": round(sf_pw, 2), "geocalib_sf_mae": round(sf_gc, 2),
            "ours_pv_fixed_mae": mae(g_pv_fix),
            "ours_pv_1hz_mae": mae(g_pv_akf), "ours_pv_1hz_rmse": rmse(g_pv_akf), "ours_pv_1hz_blind_mae": mae(g_pv_bl),
            "geocalib_pv_1hz_mae": mae(g_pv_gc),
            "ours_vi_1hz_mae": mae(g_vi_1hz), "ours_vi_1hz_rmse": rmse(g_vi_1hz), "ours_vi_1hz_blind_mae": mae(g_vi_1hz_bl),
            "ours_vi_05hz_mae": mae(g_vi_05hz), "ours_vi_05hz_rmse": rmse(g_vi_05hz), "ours_vi_05hz_blind_mae": mae(g_vi_05hz_bl),
            "ours_vi_025hz_mae": mae(g_vi_025hz), "ours_vi_025hz_rmse": rmse(g_vi_025hz),
            "geocalib_vi_1hz_mae": mae(g_vi_gc_1hz), "geocalib_vi_05hz_mae": mae(g_vi_gc_05hz),
            "blackout_5s_flow_open_end": round(out5_ol["end_mae_deg"], 2),
            "blackout_5s_ours_akf_end": round(out5_akf["end_mae_deg"], 2),
            "blackout_10s_flow_open_end": round(out10_ol["end_mae_deg"], 2),
            "blackout_10s_ours_akf_end": round(out10_akf["end_mae_deg"], 2),
        }
        results["sequences"][seq] = rec
        traces[seq] = {"madgwick": g_mad, "vqf_200_raw": g_vqf_200_raw, "pv_1hz": g_pv_akf, "vi_1hz": g_vi_1hz}
        print(f"\n[TUM-VI {seq}] SUMMARY:", json.dumps(rec, indent=2), flush=True)

        pool_dyn.append(np.abs(np.linalg.norm(ya, axis=1) - 9.81))
        pool_errs["raw_accel"].append(err_deg(g_raw, g_true))
        pool_errs["mahony"].append(err_deg(g_mah, g_true))
        pool_errs["madgwick"].append(err_deg(g_mad, g_true))
        pool_errs["vqf_200_raw"].append(err_deg(g_vqf_200_raw, g_true))
        pool_errs["vqf_200_unb"].append(err_deg(g_vqf_200_unb, g_true))
        pool_errs["ours_vi_1hz"].append(err_deg(g_vi_1hz, g_true))
        pool_errs["ours_vi_05hz"].append(err_deg(g_vi_05hz, g_true))

    num_keys = [k for k, v in results["sequences"][seqs[0]].items() if isinstance(v, (int, float)) and k not in ("n_frames", "n_anchors_parsed")]
    results["mean_2seqs"] = {
        k: round(float(np.mean([results["sequences"][s][k] for s in seqs])), 2) for k in num_keys
    }
    results["total_frames"] = int(sum(results["sequences"][s]["n_frames"] for s in seqs))
    results["total_duration_s"] = round(sum(results["sequences"][s]["duration_s"] for s in seqs), 1)

    pool_dyn = np.concatenate(pool_dyn)
    pool_errs = {k: np.concatenate(v) for k, v in pool_errs.items()}
    for bname, mask in [
        ("low_g (<1.0)", pool_dyn < 1.0),
        ("mid_g (1-2)", (pool_dyn >= 1.0) & (pool_dyn < 2.0)),
        ("high_g (>=2.0)", pool_dyn >= 2.0),
    ]:
        if mask.sum() > 0:
            results["high_g_pooled"][bname] = {"n": int(mask.sum()), **{k: round(float(v[mask].mean()), 2) for k, v in pool_errs.items()}}

    print("\n=== TUM-VI 2-SEQ MEAN ===", json.dumps(results["mean_2seqs"], indent=2), flush=True)
    print("=== TUM-VI HIGH-G STRATIFICATION ===", json.dumps(results["high_g_pooled"], indent=2), flush=True)
    (ROOT / "tumvi_handheld_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_tumvi_figure(packs, traces, results)
    print("Saved tumvi_handheld_results.json + fig_sci_tumvi_4th_platform.png", flush=True)


if __name__ == "__main__":
    main()
