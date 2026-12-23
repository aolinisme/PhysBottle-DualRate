"""Step 2 of v3 Defense: Target-Camera Zero-GT Self-Distillation on EuRoC (59.7 deg pinhole)
and KITTI (29.1 deg wide-aspect color road camera).

Demonstrates directly how our Teacher -> Student offline distillation paradigm resolves
cross-lens FoV degradation with ZERO ground-truth labels:
  1. EuRoC MAV (59.7 deg pinhole):
     - Before: UZH-trained (99.1 deg) student gets 22.88 deg SF / 22.20 deg PV on V1_02_medium
               and 25.55 deg SF / 24.68 deg PV on V1_03_difficult.
     - Target-Camera Zero-GT Self-Distillation (ZERO GT!):
       * Fold A: Train 3.22M EdgeGravityNet (3 seeds) ONLY on 2 Hz unlabeled Puffin pseudo-labels
                 from V1_03_difficult + MH_01_easy -> evaluate strictly held-out V1_02_medium!
       * Fold B: Train 3.22M EdgeGravityNet (3 seeds) ONLY on 2 Hz unlabeled Puffin pseudo-labels
                 from V1_02_medium + MH_01_easy -> evaluate strictly held-out V1_03_difficult!
  2. KITTI Raw (29.1 deg wide-aspect color road):
     - Before: Evaluate UZH-trained student zero-shot on KITTI drive_0009.
     - Target-Camera Zero-GT Self-Distillation (ZERO GT!):
       * Extract 3.3 Hz unlabeled Puffin pseudo-labels on drive_0051 + drive_0056 (~244 frames, 0 GT).
       * Train 3.22M EdgeGravityNet (3 seeds) at aspect-preserving (512, 160) (exact same 81,920 px
         as 320x256 -> identical ~10 ms GPU latency!) -> evaluate strictly held-out drive_0009!
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader, Dataset

from distill_2_train_edge_student import EdgeGravityNet, IMAGENET_MEAN, IMAGENET_STD
from extract_puffin_world_2hz_anchors import image_structure_cues
from run_kitti_3seq_eval import load_kitti_sequence
from run_sci_6dof_full import SEEDS
from run_sci_dual_rate_full import run_s2_akf
from sci_6dof_core import eval_attitude_vs_gt
from verify_puffin_world_zeroshot import (
    PROMPT_CAPTION,
    StandalonePuffinWorldCaption,
    gravity_from_rp,
    parse_camera_params,
    preprocess_rgb_to_puffin,
)

ROOT = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TargetCamDataset(Dataset):
    """Preloaded RGB or Gray-RGB dataset with exact physics-equivariant gravity augmentation."""
    def __init__(self, items, augment=True, max_roll_deg=20.0):
        # items: list of (rgb_uint8 [H, W, 3], g_cam [3], w_conf float)
        self.items = items
        self.augment = augment
        self.max_roll_deg = max_roll_deg

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img, g_cam, w = self.items[idx]
        img = img.copy()
        g = g_cam.copy()
        h, w_img = img.shape[:2]

        if self.augment:
            # 1. Exact horizontal flip: g_cam[0] -> -g_cam[0]
            if np.random.rand() < 0.5:
                img = cv2.flip(img, 1)
                g[0] = -g[0]
            # 2. Exact in-plane optical-axis roll rotation
            if np.random.rand() < 0.8 and self.max_roll_deg > 0:
                ang_deg = float(np.random.uniform(-self.max_roll_deg, self.max_roll_deg))
                sc = float(np.random.uniform(0.94, 1.06))
                M = cv2.getRotationMatrix2D((w_img / 2.0, h / 2.0), ang_deg, sc)
                img = cv2.warpAffine(img, M, (w_img, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                th = math.radians(ang_deg)
                c, s = math.cos(th), math.sin(th)
                gx_new = g[0] * c + g[1] * s
                gy_new = -g[0] * s + g[1] * c
                g[0], g[1] = gx_new, gy_new
                g /= np.linalg.norm(g) + 1e-12
            # 3. Photometric jitter (gravity is invariant to lighting/exposure/blur)
            alpha = float(np.random.uniform(0.72, 1.32))
            beta = float(np.random.uniform(-22.0, 22.0))
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if np.random.rand() < 0.25:
                k = int(np.random.choice([3, 5]))
                img = cv2.GaussianBlur(img, (k, k), 0)

        rgb = img.astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(rgb.transpose(2, 0, 1))
        return x, torch.from_numpy(g.astype(np.float32)), torch.tensor(w, dtype=torch.float32)


def train_target_student(train_items, epochs=55, batch_size=32, lr=6e-4, seed=42, max_roll_deg=20.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = TargetCamDataset(train_items, augment=True, max_roll_deg=max_roll_deg)
    bs = min(batch_size, max(8, len(train_items) // 4))
    dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=True)
    model = EdgeGravityNet(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        model.train()
        for x, g_t, w in dl:
            x, g_t, w = x.to(device), g_t.to(device), w.to(device)
            opt.zero_grad()
            g_p, log_sig = model(x)
            cos = (g_p * g_t).sum(dim=-1).clamp(-0.9999, 0.9999)
            ang = torch.acos(cos)
            loss_geo = (w * (ang + 0.5 * (1.0 - cos))).mean()
            sig = torch.exp(log_sig.squeeze(-1))
            loss_unc = 0.05 * (w * ((ang.detach() - sig) ** 2)).mean()
            (loss_geo + loss_unc).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sch.step()
    model.eval()
    return model


@torch.no_grad()
def predict_rgb_batch(model, rgb_list, R_ic, batch_size=64):
    g_imu_all = []
    for i in range(0, len(rgb_list), batch_size):
        sub = rgb_list[i : i + batch_size]
        xs = np.stack([((im.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1) for im in sub], axis=0)
        g_cam, _ = model(torch.from_numpy(xs).to(device))
        g_cam_np = g_cam.cpu().numpy().astype(np.float64)
        g_imu = (R_ic @ g_cam_np.T).T
        g_imu /= np.linalg.norm(g_imu, axis=1, keepdims=True) + 1e-12
        g_imu_all.append(g_imu)
    return np.concatenate(g_imu_all, axis=0)


def load_euroc_full(seq_name: str):
    eu_dir = ROOT / f"euroc_{seq_name}/mav0"
    cam_cfg = yaml.safe_load((eu_dir / "cam0/sensor.yaml").read_text())
    T_BS = np.array(cam_cfg["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
    R_ic = T_BS[:3, :3]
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

    win_n = 300
    search_end = min(len(imu_g), int(np.searchsorted(imu_ts, cam_ts[0] + int(45e9))))
    best_std, bw = 1e9, np.zeros(3)
    for j0 in range(0, max(1, search_end - win_n), 40):
        seg = imu_g[j0 : j0 + win_n]
        sv = float(seg.std(axis=0).max())
        if sv < best_std:
            best_std, bw = sv, seg.mean(axis=0)

    yg = np.zeros((N, 3)); g_true = np.zeros((N, 3))
    for k in range(N):
        t0 = cam_ts[k - 1] if k > 0 else cam_ts[0] - int(5e7)
        t1 = cam_ts[k]
        i0 = int(np.searchsorted(imu_ts, t0, side="left"))
        i1 = int(np.searchsorted(imu_ts, t1, side="right"))
        yg[k] = (imu_g[min(i0, len(imu_ts) - 1)] if i1 <= i0 else imu_g[i0:i1].mean(0)) - bw
        jg = int(np.clip(np.searchsorted(gt_ts, t1), 0, len(gt_ts) - 1))
        qw, qx, qy, qz = gt_q[jg]
        R_wb = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        g_true[k] = R_wb.T @ np.array([0.0, 0.0, 1.0])
        g_true[k] /= np.linalg.norm(g_true[k]) + 1e-12

    flow_path = ROOT / ("euroc_v1_02_zeroshot_flow_gyro.npy" if seq_name == "V1_02_medium" else f"euroc_{seq_name}_zeroshot_flow_gyro.npy")
    return {
        "name": seq_name, "R_ic": R_ic, "map1": map1, "map2": map2, "vfov_calib": vfov_calib,
        "cam_files": cam_files, "N": N, "dt": dt, "yg": yg, "g_true": g_true, "om_flow": np.load(flow_path),
    }


def extract_or_load_extra_teacher_labels(eu_packs, kitti_packs):
    eu_cache = ROOT / "euroc_distill_teacher_2hz.json"
    kt_cache = ROOT / "kitti_distill_teacher_3hz.json"
    need_eu = not eu_cache.exists()
    need_kt = not kt_cache.exists()
    pw_model = None

    if need_eu or need_kt:
        pw_model = StandalonePuffinWorldCaption(
            ckpt_path=ROOT / "Puffin-World-Caption.pth",
            qwen_cfg_dir=ROOT / "qwen3_5_0_8b_cfg",
            radio_cfg_path=ROOT / "hconfig.json",
        )

    # 1. EuRoC 2 Hz unlabeled teacher labels (reusing cached 1 Hz frames!)
    if need_eu:
        eu_teacher = {}
        for sname, p in eu_packs.items():
            old_p = ROOT / ("euroc_v1_02_puffin_1hz_anchors.json" if sname == "V1_02_medium" else f"euroc_{sname}_puffin_1hz_anchors.json")
            old_ancs = {int(a["idx"]): a for a in json.loads(old_p.read_text(encoding="utf-8"))["anchors"]}
            want_idxs = list(range(0, p["N"], 10))  # 2 Hz @ 20 fps
            missing = [i for i in want_idxs if i not in old_ancs]
            print(f"[EuRoC {sname}] 2 Hz teacher: {len(want_idxs)} total, reusing {len(want_idxs)-len(missing)}, inferring {len(missing)}...", flush=True)
            t0 = time.time()
            for start in range(0, len(missing), 8):
                sub = missing[start : start + 8]
                tensors, cues_l = [], []
                for idx in sub:
                    gu = cv2.remap(cv2.imread(str(p["cam_files"][idx]), cv2.IMREAD_GRAYSCALE), p["map1"], p["map2"], cv2.INTER_LINEAR)
                    cues_l.append(image_structure_cues(gu))
                    tensors.append(preprocess_rgb_to_puffin(cv2.cvtColor(gu, cv2.COLOR_GRAY2RGB), image_size=640))
                texts = pw_model.understand_batch(tensors, prompt=PROMPT_CAPTION, max_new_tokens=220)
                for idx, txt, cues in zip(sub, texts, cues_l):
                    parsed = parse_camera_params(txt)
                    rec = {"idx": int(idx), "parsed": parsed is not None, "cues": cues}
                    if parsed is not None:
                        r_p, p_p, f_p, _, _ = parsed
                        g_cam = gravity_from_rp(r_p, p_p)
                        rec.update({
                            "pred_vfov_deg": math.degrees(f_p),
                            "vfov_abs_diff_deg": abs(math.degrees(f_p) - p["vfov_calib"]),
                            "g_cam": [float(x) for x in g_cam],
                        })
                    old_ancs[idx] = rec
                if (start + 8) % 64 == 0 or start + 8 >= len(missing):
                    print(f"  [{sname}] {min(start+8, len(missing))}/{len(missing)} ({time.time()-t0:.1f}s)", flush=True)
            recs = [old_ancs[i] for i in want_idxs]
            eu_teacher[sname] = recs
        eu_cache.write_text(json.dumps(eu_teacher, indent=2), encoding="utf-8")
    else:
        eu_teacher = json.loads(eu_cache.read_text(encoding="utf-8"))

    # 2. KITTI 3.3 Hz unlabeled teacher labels on drive_0051 + drive_0056 (reusing cached 1 Hz!)
    if need_kt:
        kt_teacher = {}
        for tag in ["drive_0051", "drive_0056"]:
            p = kitti_packs[tag]
            old_ancs = {int(a["idx"]): a for a in json.loads((ROOT / f"kitti_{tag}_puffin_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]}
            want_idxs = list(range(0, p["N"], 3))  # 3.3 Hz @ 10 fps -> 146 + 98 = 244 frames
            missing = [i for i in want_idxs if i not in old_ancs]
            print(f"[KITTI {tag}] 3.3 Hz teacher: {len(want_idxs)} total, reusing {len(want_idxs)-len(missing)}, inferring {len(missing)}...", flush=True)
            t0 = time.time()
            for start in range(0, len(missing), 8):
                sub = missing[start : start + 8]
                tensors, cues_l = [], []
                for idx in sub:
                    bgr = cv2.imread(str(p["img_files"][idx]))
                    cues_l.append(image_structure_cues(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
                    tensors.append(preprocess_rgb_to_puffin(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), image_size=640))
                texts = pw_model.understand_batch(tensors, prompt=PROMPT_CAPTION, max_new_tokens=220)
                for idx, txt, cues in zip(sub, texts, cues_l):
                    parsed = parse_camera_params(txt)
                    rec = {"idx": int(idx), "parsed": parsed is not None, "cues": cues}
                    if parsed is not None:
                        r_p, p_p, f_p, _, _ = parsed
                        g_cam = gravity_from_rp(r_p, p_p)
                        rec.update({
                            "pred_vfov_deg": math.degrees(f_p),
                            "vfov_abs_diff_deg": abs(math.degrees(f_p) - p["vfov_calib"]),
                            "g_cam": [float(x) for x in g_cam],
                        })
                    old_ancs[idx] = rec
                if (start + 8) % 48 == 0 or start + 8 >= len(missing):
                    print(f"  [{tag}] {min(start+8, len(missing))}/{len(missing)} ({time.time()-t0:.1f}s)", flush=True)
            kt_teacher[tag] = [old_ancs[i] for i in want_idxs]
        kt_cache.write_text(json.dumps(kt_teacher, indent=2), encoding="utf-8")
    else:
        kt_teacher = json.loads(kt_cache.read_text(encoding="utf-8"))

    if pw_model is not None:
        del pw_model
        torch.cuda.empty_cache()
    return eu_teacher, kt_teacher


def build_eu_items(eu_packs, eu_teacher, seq_names):
    items = []
    for sname in seq_names:
        p = eu_packs[sname]
        for a in eu_teacher[sname]:
            if not a.get("parsed", True):
                continue
            vf_err = float(a.get("vfov_abs_diff_deg", 0.0))
            if vf_err > 22.0:
                continue
            gu = cv2.remap(cv2.imread(str(p["cam_files"][int(a["idx"])]), cv2.IMREAD_GRAYSCALE), p["map1"], p["map2"], cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(cv2.resize(gu, (320, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
            g_cam = np.array(a["g_cam"], dtype=np.float32)
            wf = max(0.05, math.exp(-((vf_err / 15.0) ** 2)))
            ws = min(1.0, max(0.15, float(a["cues"]["vert_edge_density"]) / 0.012))
            items.append((rgb, g_cam, float(wf * ws)))
    return items


def eval_eu_student(model, p):
    rgb_list = [
        cv2.cvtColor(cv2.resize(cv2.remap(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), p["map1"], p["map2"], cv2.INTER_LINEAR), (320, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
        for f in p["cam_files"]
    ]
    g_stu = predict_rgb_batch(model, rgb_list, p["R_ic"])
    N = p["N"]
    sf = eval_attitude_vs_gt(g_stu, p["g_true"])["tilt_geodesic_mae_deg"]
    anc_2hz = {k: {"g_imu": g_stu[k], "vfov_err": 0.0, "vert_edge": 0.12} for k in range(0, N, 10)}
    anc_20hz = {k: {"g_imu": g_stu[k], "vfov_err": 0.0, "vert_edge": 0.12} for k in range(0, N, 1)}
    g_pv2, _ = run_s2_akf(p["om_flow"], p["dt"], anc_2hz, g_init=p["g_true"][0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
    g_pv20, _ = run_s2_akf(p["om_flow"], p["dt"], anc_20hz, g_init=p["g_true"][0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=8.0)
    g_pv20_bl, _ = run_s2_akf(p["om_flow"], p["dt"], anc_20hz, g_init=g_stu[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=8.0, init_std_deg=15.0)
    g_vi2, _ = run_s2_akf(p["yg"], p["dt"], anc_2hz, g_init=p["g_true"][0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
    g_vi2_bl, _ = run_s2_akf(p["yg"], p["dt"], anc_2hz, g_init=g_stu[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0, init_std_deg=15.0)
    return {
        "sf_mae": round(sf, 2),
        "pv_2hz": round(eval_attitude_vs_gt(g_pv2, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        "pv_20hz": round(eval_attitude_vs_gt(g_pv20, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        "pv_20hz_blind": round(eval_attitude_vs_gt(g_pv20_bl, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        "vi_2hz": round(eval_attitude_vs_gt(g_vi2, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        "vi_2hz_blind": round(eval_attitude_vs_gt(g_vi2_bl, p["g_true"])["tilt_geodesic_mae_deg"], 2),
    }


def eval_kitti_student(model, p, size_wh=(512, 160)):
    rgb_list = [cv2.resize(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB), size_wh, interpolation=cv2.INTER_AREA) for f in p["img_files"]]
    g_stu = predict_rgb_batch(model, rgb_list, p["R_ic"])
    N = p["N"]
    sf = eval_attitude_vs_gt(g_stu, p["g_true"])["tilt_geodesic_mae_deg"]
    anc_1hz = {k: {"g_imu": g_stu[k], "vfov_err": 0.0, "vert_edge": 0.12} for k in range(0, N, 10)}
    anc_10hz = {k: {"g_imu": g_stu[k], "vfov_err": 0.0, "vert_edge": 0.12} for k in range(0, N, 1)}
    g_pv1, _ = run_s2_akf(p["omega_vis_imu"], p["dt"], anc_1hz, g_init=p["g_true"][0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
    g_pv10, _ = run_s2_akf(p["omega_vis_imu"], p["dt"], anc_10hz, g_init=p["g_true"][0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=6.0)
    g_pv10_bl, _ = run_s2_akf(p["omega_vis_imu"], p["dt"], anc_10hz, g_init=g_stu[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=6.0, init_std_deg=15.0)
    g_vi1, _ = run_s2_akf(p["y_gyro"], p["dt"], anc_1hz, g_init=p["g_true"][0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
    g_vi1_bl, _ = run_s2_akf(p["y_gyro"], p["dt"], anc_1hz, g_init=g_stu[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, init_std_deg=15.0)
    return {
        "sf_mae": round(sf, 2),
        "pv_1hz": round(eval_attitude_vs_gt(g_pv1, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        "pv_10hz": round(eval_attitude_vs_gt(g_pv10, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        "pv_10hz_blind": round(eval_attitude_vs_gt(g_pv10_bl, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        "vi_1hz": round(eval_attitude_vs_gt(g_vi1, p["g_true"])["tilt_geodesic_mae_deg"], 2),
        "vi_1hz_blind": round(eval_attitude_vs_gt(g_vi1_bl, p["g_true"])["tilt_geodesic_mae_deg"], 2),
    }


def summarize_seeds(rows):
    out = {"per_seed": rows}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 2)
        out[f"{k}_std"] = round(float(np.std(vals)), 2)
    return out


def main():
    calib_dir = ROOT / "kitti_drive_0009/calib/2011_09_26"
    eu_packs = {s: load_euroc_full(s) for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]}
    kitti_packs = {t: load_kitti_sequence(t, calib_dir) for t in ["drive_0009", "drive_0051", "drive_0056"]}

    eu_teacher, kt_teacher = extract_or_load_extra_teacher_labels(eu_packs, kitti_packs)
    results = {}

    # 0. Check UZH-trained student cross-FoV degradation on KITTI drive_0009 (for fair Before/After)
    uzh_stu = EdgeGravityNet(pretrained=False).to(device)
    uzh_stu.load_state_dict(torch.load(ROOT / "distill_edge_gravity_student.pt", map_location=device))
    uzh_stu.eval()
    results["kitti_drive0009_before_uzh_student"] = eval_kitti_student(uzh_stu, kitti_packs["drive_0009"], size_wh=(320, 256))
    print(f"[BEFORE] UZH-trained student on KITTI drive_0009: {results['kitti_drive0009_before_uzh_student']}", flush=True)

    # 1. EuRoC Target-Camera Zero-GT Self-Distillation (2 held-out folds x 3 seeds!)
    for fold_name, tr_seqs, te_seq in [
        ("euroc_heldout_V1_02", ["V1_03_difficult", "MH_01_easy"], "V1_02_medium"),
        ("euroc_heldout_V1_03", ["V1_02_medium", "MH_01_easy"], "V1_03_difficult"),
    ]:
        items = build_eu_items(eu_packs, eu_teacher, tr_seqs)
        print(f"\n=== [{fold_name}] Training 3-seed EdgeGravityNet on {len(items)} ZERO-GT EuRoC Puffin frames ===", flush=True)
        rows = []
        for s in SEEDS:
            m = train_target_student(items, epochs=55, batch_size=32, lr=6e-4, seed=s, max_roll_deg=22.0)
            r = eval_eu_student(m, eu_packs[te_seq])
            rows.append(r)
            print(f"  seed={s}: {r}", flush=True)
        results[fold_name] = {"n_unlabeled_frames": len(items), **summarize_seeds(rows)}
        print(f"  SUMMARY [{fold_name}]: SF={results[fold_name]['sf_mae_mean']}+/-{results[fold_name]['sf_mae_std']}, "
              f"PV20Hz={results[fold_name]['pv_20hz_mean']}+/-{results[fold_name]['pv_20hz_std']}, "
              f"VI2Hz={results[fold_name]['vi_2hz_mean']}+/-{results[fold_name]['vi_2hz_std']}", flush=True)

    # 2. KITTI Target-Camera Zero-GT Self-Distillation (Train drive_0051+0056 -> Held-out drive_0009, 3 seeds!)
    kt_items = []
    for tag in ["drive_0051", "drive_0056"]:
        p = kitti_packs[tag]
        for a in kt_teacher[tag]:
            if not a.get("parsed", True):
                continue
            vf_err = float(a.get("vfov_abs_diff_deg", 0.0))
            if vf_err > 22.0:
                continue
            rgb = cv2.resize(cv2.cvtColor(cv2.imread(str(p["img_files"][int(a["idx"])])), cv2.COLOR_BGR2RGB), (512, 160), interpolation=cv2.INTER_AREA)
            g_cam = np.array(a["g_cam"], dtype=np.float32)
            wf = max(0.05, math.exp(-((vf_err / 15.0) ** 2)))
            ws = min(1.0, max(0.15, float(a["cues"]["vert_edge_density"]) / 0.012))
            kt_items.append((rgb, g_cam, float(wf * ws)))
    print(f"\n=== [kitti_heldout_drive0009] Training 3-seed EdgeGravityNet on {len(kt_items)} ZERO-GT KITTI Puffin frames ===", flush=True)
    kt_rows = []
    for s in SEEDS:
        m = train_target_student(kt_items, epochs=65, batch_size=24, lr=5e-4, seed=s, max_roll_deg=10.0)
        r = eval_kitti_student(m, kitti_packs["drive_0009"], size_wh=(512, 160))
        kt_rows.append(r)
        print(f"  seed={s}: {r}", flush=True)
    results["kitti_heldout_drive0009"] = {"n_unlabeled_frames": len(kt_items), **summarize_seeds(kt_rows)}
    print(f"  SUMMARY [kitti_heldout_drive0009]: SF={results['kitti_heldout_drive0009']['sf_mae_mean']}+/-{results['kitti_heldout_drive0009']['sf_mae_std']}, "
          f"PV10Hz={results['kitti_heldout_drive0009']['pv_10hz_mean']}+/-{results['kitti_heldout_drive0009']['pv_10hz_std']}, "
          f"VI1Hz={results['kitti_heldout_drive0009']['vi_1hz_mean']}+/-{results['kitti_heldout_drive0009']['vi_1hz_std']}", flush=True)

    (ROOT / "distill_target_cameras_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved distill_target_cameras_results.json", flush=True)


if __name__ == "__main__":
    main()
