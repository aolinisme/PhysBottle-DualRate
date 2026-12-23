"""Unified 3-Sequence KITTI Raw Autonomous Driving Zero-Shot Evaluation:
  - 2011_09_26_drive_0009_sync (City/Residential mixed turns & braking, 447 frames / 46.2s)
  - 2011_09_26_drive_0051_sync (City street / intersections & urban traffic)
  - 2011_09_26_drive_0056_sync (Road / higher-speed curves & slopes)
  (auto-detects whichever 2 extra KITTI drives were downloaded in kitti_drive_*)

Uses the EXACT SAME canonical S^2-AKF hyperparameters across ALL 3 platforms (UZH, EuRoC, KITTI):
  - Pure-Vision S^2-AKF: sigma_gyro_rad_s = 0.22, sigma_vlm_deg = 5.0
  - Visual-Inertial S^2-AKF: sigma_gyro_rad_s = 0.02, sigma_vlm_deg = 5.0
  - Evaluates BOTH Puffin-World-Caption (1.66B) AND GeoCalib (ECCV 2024) head-to-head
    on every sequence (1 Hz & 0.5 Hz) + 5s/10s Car IMU blackout survival!
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "geocalib_repo"))

from extract_puffin_world_2hz_anchors import image_structure_cues
from geocalib import GeoCalib
from run_euroc_cross_dataset import estimate_rotational_gyro_from_flow, eval_outage_euroc
from run_kitti_autonomous_driving_eval import parse_kitti_calib, parse_timestamps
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


def load_kitti_sequence(drive_tag: str, calib_dir: Path):
    K, W, H, R_ci, R_ic, vfov_calib = parse_kitti_calib(calib_dir)
    kdir = ROOT / f"kitti_{drive_tag}"
    drive_dir = kdir / f"2011_09_26/2011_09_26_{drive_tag}_sync"
    img_files = sorted((drive_dir / "image_02/data").glob("*.png"))
    oxts_files = sorted((drive_dir / "oxts/data").glob("*.txt"))
    t_s = parse_timestamps(drive_dir / "image_02/timestamps.txt")
    N = min(len(img_files), len(oxts_files), len(t_s))
    img_files, oxts_files, t_s = img_files[:N], oxts_files[:N], t_s[:N]
    dt = np.empty(N, dtype=np.float64); dt[0] = 0.10; dt[1:] = np.diff(t_s)

    y_gyro = np.zeros((N, 3), dtype=np.float64)
    y_acc = np.zeros((N, 3), dtype=np.float64)
    g_true = np.zeros((N, 3), dtype=np.float64)
    for k in range(N):
        vals = [float(x) for x in oxts_files[k].read_text().split()]
        roll, pitch, yaw = vals[3], vals[4], vals[5]
        R_wb = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
        g_true[k] = R_wb.T @ np.array([0.0, 0.0, 1.0])
        g_true[k] /= np.linalg.norm(g_true[k]) + 1e-12
        y_acc[k] = np.array(vals[11:14], dtype=np.float64)
        y_gyro[k] = np.array(vals[17:20], dtype=np.float64)

    flow_cache = ROOT / f"kitti_{drive_tag}_zeroshot_flow_gyro.npy"
    if flow_cache.exists():
        omega_vis_imu = np.load(flow_cache)
    else:
        print(f"[{drive_tag}] Computing training-free pinhole rotational optical-flow gyro ({N} frames)...", flush=True)
        omega_vis_imu = np.zeros((N, 3), dtype=np.float64)
        prev_g = cv2.imread(str(img_files[0]), cv2.IMREAD_GRAYSCALE)
        for k in range(1, N):
            curr_g = cv2.imread(str(img_files[k]), cv2.IMREAD_GRAYSCALE)
            om_cam = estimate_rotational_gyro_from_flow(prev_g, curr_g, K, dt[k])
            omega_vis_imu[k] = R_ic @ om_cam
            prev_g = curr_g
        np.save(flow_cache, omega_vis_imu)

    return {
        "drive_tag": drive_tag, "K": K, "R_ci": R_ci, "R_ic": R_ic, "vfov_calib": vfov_calib,
        "img_files": img_files, "t_s": t_s, "dt": dt, "N": N,
        "y_gyro": y_gyro, "y_acc": y_acc, "g_true": g_true, "omega_vis_imu": omega_vis_imu,
    }


def main():
    calib_dir = ROOT / "kitti_drive_0009/calib/2011_09_26"
    # Discover all available KITTI drive directories (drive_0009 + newly downloaded 2 drives)
    tags = []
    for cand in ["drive_0009", "drive_0051", "drive_0056", "drive_0019", "drive_0036"]:
        d = ROOT / f"kitti_{cand}/2011_09_26/2011_09_26_{cand}_sync/image_02/data"
        if d.exists() and len(list(d.glob("*.png"))) > 50:
            tags.append(cand)
    tags = tags[:3]
    print(f"Evaluating {len(tags)} KITTI sequences: {tags}", flush=True)

    packs = {t: load_kitti_sequence(t, calib_dir) for t in tags}

    # 1. Run GeoCalib (ECCV 2024) on 1 Hz keyframes of any sequence without cached GeoCalib anchors
    gc_model = None
    gc_anchors = {}
    cues_all = {}
    for tag, p in packs.items():
        idxs = list(range(0, p["N"], 10))
        gc_cache = ROOT / f"kitti_{tag}_geocalib_1hz_anchors.json"
        if gc_cache.exists():
            recs = json.loads(gc_cache.read_text(encoding="utf-8"))["anchors"]
            gc_anchors[tag] = {
                int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
                for a in recs
            }
            cues_all[tag] = {int(a["idx"]): a["cues"] for a in recs}
            continue
        if gc_model is None:
            gc_model = GeoCalib(weights=str(ROOT / "geocalib_repo/geocalib-pinhole.tar")).to(device).eval()
        print(f"[{tag}] Running GeoCalib on {len(idxs)} 1 Hz keyframes...", flush=True)
        recs = []
        cues_all[tag] = {}
        with torch.no_grad():
            for idx in idxs:
                bgr = cv2.imread(str(p["img_files"][idx]))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                cues = image_structure_cues(gray)
                cues_all[tag][idx] = cues
                img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
                res = gc_model.calibrate(img_t)
                g_cam = res["gravity"].vec3d[0].cpu().numpy().astype(np.float64)
                g_cam /= np.linalg.norm(g_cam) + 1e-12
                vfov_gc = math.degrees(float(res["camera"].vfov[0].item()))
                g_imu = p["R_ic"] @ g_cam
                g_imu /= np.linalg.norm(g_imu) + 1e-12
                recs.append({
                    "idx": int(idx), "cues": cues, "pred_vfov_deg": vfov_gc,
                    "vfov_abs_diff_deg": abs(vfov_gc - p["vfov_calib"]),
                    "g_imu": [float(x) for x in g_imu],
                })
        gc_cache.write_text(json.dumps({"vfov_calib_deg": p["vfov_calib"], "anchors": recs}, indent=2), encoding="utf-8")
        gc_anchors[tag] = {
            int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in recs
        }
    if gc_model is not None:
        del gc_model
        torch.cuda.empty_cache()

    # 2. Run Puffin-World-Caption (1.66B) on 1 Hz keyframes of any sequence without cached Puffin anchors
    pw_model = None
    pw_anchors = {}
    for tag, p in packs.items():
        idxs = list(range(0, p["N"], 10))
        pw_cache = ROOT / f"kitti_{tag}_puffin_1hz_anchors.json"
        if pw_cache.exists():
            recs = json.loads(pw_cache.read_text(encoding="utf-8"))["anchors"]
        else:
            if pw_model is None:
                pw_model = StandalonePuffinWorldCaption(
                    ckpt_path=ROOT / "Puffin-World-Caption.pth",
                    qwen_cfg_dir=ROOT / "qwen3_5_0_8b_cfg",
                    radio_cfg_path=ROOT / "hconfig.json",
                )
            print(f"[{tag}] Running Puffin-World-Caption (1.66B) on {len(idxs)} 1 Hz keyframes...", flush=True)
            recs = []
            t0 = time.time()
            for start in range(0, len(idxs), 8):
                sub = idxs[start : start + 8]
                tensors = [preprocess_rgb_to_puffin(cv2.cvtColor(cv2.imread(str(p["img_files"][i])), cv2.COLOR_BGR2RGB), image_size=640) for i in sub]
                texts = pw_model.understand_batch(tensors, prompt=PROMPT_CAPTION, max_new_tokens=220)
                for idx, txt in zip(sub, texts):
                    parsed = parse_camera_params(txt)
                    rec = {"idx": int(idx), "parsed": parsed is not None, "cues": cues_all[tag][idx]}
                    if parsed is not None:
                        r_p, p_p, f_p, _, _ = parsed
                        g_cam = gravity_from_rp(r_p, p_p)
                        g_imu = p["R_ic"] @ g_cam
                        g_imu /= np.linalg.norm(g_imu) + 1e-12
                        rec.update({
                            "pred_roll_deg": math.degrees(r_p), "pred_pitch_deg": math.degrees(p_p),
                            "pred_vfov_deg": math.degrees(f_p), "vfov_abs_diff_deg": abs(math.degrees(f_p) - p["vfov_calib"]),
                            "g_cam": [float(x) for x in g_cam], "g_imu": [float(x) for x in g_imu],
                        })
                    recs.append(rec)
                print(f"  [{tag} Puffin] {min(start+8, len(idxs))}/{len(idxs)} ({time.time()-t0:.1f}s)", flush=True)
            pw_cache.write_text(json.dumps({"vfov_calib_deg": p["vfov_calib"], "anchors": recs}, indent=2), encoding="utf-8")
        pw_anchors[tag] = {
            int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in recs if a["parsed"]
        }
    if pw_model is not None:
        del pw_model
        torch.cuda.empty_cache()

    # 3. Unified evaluation across all 3 KITTI drives (canonical sigma_gyro_rad_s=0.02 for VI, 0.22 for Pure-Vis!)
    out = {}
    for tag, p in packs.items():
        y_acc, y_gyro, dt, t_s, g_true, om = p["y_acc"], p["y_gyro"], p["dt"], p["t_s"], p["g_true"], p["omega_vis_imu"]
        anc_pw = pw_anchors[tag]
        anc_gc = gc_anchors[tag]
        keys_pw = sorted(anc_pw.keys())
        anc_pw_05 = {k: anc_pw[k] for k in keys_pw[::2]}

        sf_gc = [math.degrees(math.acos(np.clip(np.dot(anc_gc[k]["g_imu"], g_true[k]), -1.0, 1.0))) for k in sorted(anc_gc.keys())]
        sf_pw = [math.degrees(math.acos(np.clip(np.dot(anc_pw[k]["g_imu"], g_true[k]), -1.0, 1.0))) for k in keys_pw]

        g_raw = y_acc / (np.linalg.norm(y_acc, axis=1, keepdims=True) + 1e-8)
        g_gcf = run_gated_cf(y_gyro, y_acc, dt, g_init=g_true[0])
        g_mad = run_madgwick_ahrs(y_gyro, y_acc, dt, beta=0.04, g_init=g_true[0])
        g_fl_ol = run_complementary_attitude_filter(om, np.zeros_like(om), dt, beta=0.0, g_init=g_true[0])

        g_vis_pw_fix = run_dual_rate_fixed(om, dt, anc_pw, alpha=0.65, g_init=g_true[0])
        g_vis_pw_akf, _ = run_s2_akf(om, dt, anc_pw, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        g_vis_gc_akf, _ = run_s2_akf(om, dt, anc_gc, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)

        g_vi_pw_1hz, _ = run_s2_akf(y_gyro, dt, anc_pw, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
        g_vi_pw_05hz, _ = run_s2_akf(y_gyro, dt, anc_pw_05, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
        g_vi_gc_1hz, _ = run_s2_akf(y_gyro, dt, anc_gc, g_init=g_true[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)

        out[tag] = {
            "n_frames": p["N"],
            "duration_s": round(float(t_s[-1]), 1),
            "n_keyframes_1hz": len(keys_pw),
            "zeroshot_flow_gyro_mae_rad_s": round(float(np.mean(np.abs(om - y_gyro))), 4),
            "single_frame_mae_deg": {"geocalib_eccv24": round(float(np.mean(sf_gc)), 2), "puffin_world_1_66b": round(float(np.mean(sf_pw)), 2)},
            "methods_mae_deg": {
                "hw_raw_accel": round(eval_attitude_vs_gt(g_raw, g_true)["tilt_geodesic_mae_deg"], 2),
                "hw_gated_cf": round(eval_attitude_vs_gt(g_gcf, g_true)["tilt_geodesic_mae_deg"], 2),
                "hw_madgwick": round(eval_attitude_vs_gt(g_mad, g_true)["tilt_geodesic_mae_deg"], 2),
                "pure_flow_openloop": round(eval_attitude_vs_gt(g_fl_ol, g_true)["tilt_geodesic_mae_deg"], 2),
                "ours_pure_vision_puffin_fixed": round(eval_attitude_vs_gt(g_vis_pw_fix, g_true)["tilt_geodesic_mae_deg"], 2),
                "ours_pure_vision_puffin_s2akf": round(eval_attitude_vs_gt(g_vis_pw_akf, g_true)["tilt_geodesic_mae_deg"], 2),
                "ours_pure_vision_geocalib_s2akf": round(eval_attitude_vs_gt(g_vis_gc_akf, g_true)["tilt_geodesic_mae_deg"], 2),
                "ours_vi_puffin_1hz": round(eval_attitude_vs_gt(g_vi_pw_1hz, g_true)["tilt_geodesic_mae_deg"], 2),
                "ours_vi_puffin_0_5hz": round(eval_attitude_vs_gt(g_vi_pw_05hz, g_true)["tilt_geodesic_mae_deg"], 2),
                "ours_vi_geocalib_1hz": round(eval_attitude_vs_gt(g_vi_gc_1hz, g_true)["tilt_geodesic_mae_deg"], 2),
            },
            "outage_5s_end_deg": {
                "flow_openloop": round(eval_outage_euroc(om, dt, t_s, g_true, anc_pw, 5.0, "flow_openloop")["end_mae_deg"], 2),
                "ours_s2akf_puffin": round(eval_outage_euroc(om, dt, t_s, g_true, anc_pw, 5.0, "dual_akf")["end_mae_deg"], 2),
                "ours_s2akf_geocalib": round(eval_outage_euroc(om, dt, t_s, g_true, anc_gc, 5.0, "dual_akf")["end_mae_deg"], 2),
            },
            "outage_10s_end_deg": {
                "flow_openloop": round(eval_outage_euroc(om, dt, t_s, g_true, anc_pw, 10.0, "flow_openloop")["end_mae_deg"], 2),
                "ours_s2akf_puffin": round(eval_outage_euroc(om, dt, t_s, g_true, anc_pw, 10.0, "dual_akf")["end_mae_deg"], 2),
                "ours_s2akf_geocalib": round(eval_outage_euroc(om, dt, t_s, g_true, anc_gc, 10.0, "dual_akf")["end_mae_deg"], 2),
            },
        }
        print(f"[KITTI {tag}]", json.dumps(out[tag], indent=2), flush=True)

    # Aggregate 3-sequence means
    mean_m = {}
    for mk in out[tags[0]]["methods_mae_deg"].keys():
        mean_m[mk] = round(float(np.mean([out[t]["methods_mae_deg"][mk] for t in tags])), 2)
    out["mean_3seqs"] = {
        "n_frames_total": int(sum(out[t]["n_frames"] for t in tags)),
        "duration_s_total": round(float(sum(out[t]["duration_s"] for t in tags)), 1),
        "single_frame_mae_deg": {
            "geocalib_eccv24": round(float(np.mean([out[t]["single_frame_mae_deg"]["geocalib_eccv24"] for t in tags])), 2),
            "puffin_world_1_66b": round(float(np.mean([out[t]["single_frame_mae_deg"]["puffin_world_1_66b"] for t in tags])), 2),
        },
        "methods_mae_deg": mean_m,
        "outage_5s_end_deg": {k: round(float(np.mean([out[t]["outage_5s_end_deg"][k] for t in tags])), 2) for k in ["flow_openloop", "ours_s2akf_puffin", "ours_s2akf_geocalib"]},
        "outage_10s_end_deg": {k: round(float(np.mean([out[t]["outage_10s_end_deg"][k] for t in tags])), 2) for k in ["flow_openloop", "ours_s2akf_puffin", "ours_s2akf_geocalib"]},
    }
    res_path = ROOT / "kitti_3seq_results.json"
    res_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED 3-SEQ KITTI RESULTS -> {res_path}", flush=True)
    print(json.dumps(out["mean_3seqs"], indent=2), flush=True)


if __name__ == "__main__":
    main()
