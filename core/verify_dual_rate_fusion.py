"""Post-analysis + Dual-Rate S^2 Fusion using `puffin_world_caption_zeroshot_results.json`.

1. Evaluates Puffin-World-Caption zero-shot gravity against BOTH:
   - instantaneous IMU specific-force unit vector (`y_accel_cal / ||y_accel_cal||`)
   - IMU-filtered true gravity trajectory (`g_gt` from S^2 complementary filter on real IMU)
2. Audits roll/pitch sign & correlation, blur/motion stratification, and raw vs undistorted gain.
3. Tests Dual-Rate S^2 Fusion: 30 Hz indoor-trained Flow-TCN gyro + sparse (~0.75 Hz, 60 anchors)
   Puffin-World-Caption zero-shot gravity anchors on `outdoor_1` and `outdoor_5`.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from run_sci_6dof_full import (
    SEEDS,
    concat_multi_seq,
    load_available_sequences,
    wrap_tcn,
)
from run_step3_fusion_and_temporal import SEQ_LEN, make_causal_index_matrix, set_seed
from sci_6dof_core import (
    eval_attitude_vs_gt,
    rodrigues_rotate,
    run_complementary_attitude_filter,
)

ROOT = Path(__file__).parent
device = torch.device("cuda")


def gravity_from_rp_cam(roll_rad: float, pitch_rad: float) -> np.ndarray:
    sr, cr = math.sin(roll_rad), math.cos(roll_rad)
    sp, cp = math.sin(pitch_rad), math.cos(pitch_rad)
    v = np.array([-sr * cp, -cr * cp, sp], dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def load_R_ci(seq_name: str) -> np.ndarray:
    if seq_name.startswith("outdoor"):
        cal = ROOT / "calib/outdoor_forward_calib_snapdragon/camchain-imucam-..outdoor_forward_calib_snapdragon_imu.yaml"
    else:
        cal = ROOT / "calib/indoor_forward_calib_snapdragon/camchain-imucam-..indoor_forward_calib_snapdragon_imu.yaml"
    return np.array(yaml.safe_load(cal.read_text())["cam0"]["T_cam_imu"], dtype=np.float64)[:3, :3]


def train_tcn_3seed(train_seqs, test_seq, target_key: str):
    x_tr, ranges = concat_multi_seq(train_seqs, "flow_32d_rate")
    y_tr, _ = concat_multi_seq(train_seqs, target_key)
    x_te = test_seq["flow_32d_rate"]
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    x_tr_n = (x_tr - mu) / sd
    x_te_n = (x_te - mu) / sd

    idx_list = []
    for s, e in ranges:
        loc = make_causal_index_matrix(np.arange(e - s), SEQ_LEN).cpu().numpy() + s
        idx_list.append(loc)
    idx_tr = np.concatenate(idx_list, axis=0)
    idx_te = make_causal_index_matrix(np.arange(len(x_te_n)), SEQ_LEN).cpu().numpy()

    Xtr = torch.tensor(x_tr_n[idx_tr], dtype=torch.float32, device=device)
    Ytr = torch.tensor(y_tr, dtype=torch.float32, device=device)
    Xte = torch.tensor(x_te_n[idx_te], dtype=torch.float32, device=device)

    preds = []
    for seed in SEEDS:
        set_seed(seed)
        model = wrap_tcn(x_tr.shape[1], 0).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
        bs = 256
        n = len(Xtr)
        for _ in range(35):
            model.train()
            perm = torch.randperm(n, device=device)
            for b in range(0, n, bs):
                ii = perm[b : b + bs]
                opt.zero_grad()
                loss = F.smooth_l1_loss(model(Xtr[ii]), Ytr[ii], beta=0.5)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            p = model(Xte).cpu().numpy()
        preds.append(p)
    return np.mean(preds, axis=0)


def run_dual_rate_filter(
    gyro: np.ndarray,
    dt: np.ndarray,
    anchor_map: dict,
    alpha: float = 0.35,
    gate_deg: float = 180.0,
    g_init: np.ndarray = None,
):
    n = len(gyro)
    g_est = np.zeros((n, 3), dtype=np.float64)
    first_idx = min(anchor_map.keys())
    g = (
        g_init / (np.linalg.norm(g_init) + 1e-8)
        if g_init is not None
        else anchor_map[first_idx] / (np.linalg.norm(anchor_map[first_idx]) + 1e-8)
    ).astype(np.float64)

    n_used, n_skipped = 0, 0
    for k in range(n):
        g = rodrigues_rotate(g, -gyro[k].astype(np.float64) * float(dt[k]))
        if k in anchor_map:
            anc = anchor_map[k]
            diff = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(g, anc))))))
            if diff <= gate_deg:
                g = (1.0 - alpha) * g + alpha * anc
                g = g / (np.linalg.norm(g) + 1e-12)
                n_used += 1
            else:
                n_skipped += 1
        g_est[k] = g
    return g_est, n_used, n_skipped


def main():
    pw = json.loads((ROOT / "puffin_world_caption_zeroshot_results.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    indoor_seqs = [seqs[k] for k in ("indoor_3", "indoor_6", "indoor_9")]

    report = {"per_run_vs_true_gravity": {}, "dual_rate_fusion": {}}

    # 1. Exact evaluation vs IMU-filtered true gravity g_gt + roll/pitch correlation audit
    for key, recs in pw["records"].items():
        seq_name = "_".join(key.split("_")[:2])
        mode = key.split("_")[2]
        seq = seqs[seq_name]
        R_ci = load_R_ci(seq_name)
        g_gt = run_complementary_attitude_filter(seq["y_gyro"], seq["y_accel"], seq["dt"], beta=0.04)

        valid = [r for r in recs if r.get("parsed")]
        err_g_exact, err_g_flip_r, err_g_flip_p, err_g_flip_rp = [], [], [], []
        err_a_exact = []
        pr_list, gr_list, pp_list, gp_list = [], [], [], []
        for r in valid:
            idx = int(r["idx"])
            rp = math.radians(r["pred_roll_deg"])
            pp = math.radians(r["pred_pitch_deg"])
            g_true_imu = g_gt[idx]
            g_true_cam = R_ci @ g_true_imu
            g_true_cam /= np.linalg.norm(g_true_cam) + 1e-12
            gt_p = math.degrees(math.asin(max(-1.0, min(1.0, float(g_true_cam[2])))))
            gt_r = math.degrees(math.atan2(-float(g_true_cam[0]), -float(g_true_cam[1])))
            pr_list.append(r["pred_roll_deg"])
            gr_list.append(gt_r)
            pp_list.append(r["pred_pitch_deg"])
            gp_list.append(gt_p)

            for sgn_r, sgn_p, bucket in [
                (1, 1, err_g_exact),
                (-1, 1, err_g_flip_r),
                (1, -1, err_g_flip_p),
                (-1, -1, err_g_flip_rp),
            ]:
                u_cam = gravity_from_rp_cam(sgn_r * rp, sgn_p * pp)
                u_imu = R_ci.T @ u_cam
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u_imu, g_true_imu))))))
                bucket.append(ang)
            err_a_exact.append(r["tilt_err_deg"])

        corr_r = float(np.corrcoef(pr_list, gr_list)[0, 1]) if len(pr_list) > 2 else 0.0
        corr_p = float(np.corrcoef(pp_list, gp_list)[0, 1]) if len(pp_list) > 2 else 0.0
        stats = {
            "n_valid": len(valid),
            "vs_true_gravity_mean_deg": float(np.mean(err_g_exact)),
            "vs_true_gravity_median_deg": float(np.median(err_g_exact)),
            "vs_true_gravity_p90_deg": float(np.percentile(err_g_exact, 90)),
            "vs_inst_accel_mean_deg": float(np.mean(err_a_exact)),
            "sign_audit_vs_g_gt": {
                "exact_(+r,+p)": float(np.mean(err_g_exact)),
                "flip_r_(-r,+p)": float(np.mean(err_g_flip_r)),
                "flip_p_(+r,-p)": float(np.mean(err_g_flip_p)),
                "flip_rp_(-r,-p)": float(np.mean(err_g_flip_rp)),
            },
            "roll_pearson_r": corr_r,
            "pitch_pearson_r": corr_p,
            "pred_roll_mean_std": [float(np.mean(pr_list)), float(np.std(pr_list))],
            "gt_roll_mean_std": [float(np.mean(gr_list)), float(np.std(gr_list))],
            "pred_pitch_mean_std": [float(np.mean(pp_list)), float(np.std(pp_list))],
            "gt_pitch_mean_std": [float(np.mean(gp_list)), float(np.std(gp_list))],
            "sec_per_frame": pw["summaries"][key]["sec_per_frame"],
        }
        report["per_run_vs_true_gravity"][key] = stats
        print(f"=== {key} vs TRUE GRAVITY ===", flush=True)
        print(json.dumps(stats, indent=2), flush=True)

    # 2. Dual-Rate S^2 Fusion on outdoor_1 & outdoor_5
    for seq_name in ("outdoor_1", "outdoor_5"):
        seq = seqs[seq_name]
        R_ci = load_R_ci(seq_name)
        g_gt = run_complementary_attitude_filter(seq["y_gyro"], seq["y_accel"], seq["dt"], beta=0.04)

        t0 = time.time()
        g_hat = train_tcn_3seed(indoor_seqs, seq, "y_gyro")
        a_hat = train_tcn_3seed(indoor_seqs, seq, "y_accel")
        print(f"\n[{seq_name}] Flow-TCN 3-seed trained in {time.time()-t0:.1f}s (gyro MAE={np.abs(g_hat - seq['y_gyro']).mean():.4f})", flush=True)

        # Pick best mode (undistorted) and check both exact and best sign if sign flipped
        key = f"{seq_name}_undistorted"
        recs = [r for r in pw["records"][key] if r.get("parsed")]
        s_audit = report["per_run_vs_true_gravity"][key]["sign_audit_vs_g_gt"]
        # Build anchor map with exact official convention first
        anchor_exact = {}
        anchor_best_sign = {}
        best_sign_name = min(s_audit, key=s_audit.get)
        sgn_map = {"exact_(+r,+p)": (1, 1), "flip_r_(-r,+p)": (-1, 1), "flip_p_(+r,-p)": (1, -1), "flip_rp_(-r,-p)": (-1, -1)}
        bsr, bsp = sgn_map[best_sign_name]

        for r in recs:
            idx = int(r["idx"])
            rp, pp = math.radians(r["pred_roll_deg"]), math.radians(r["pred_pitch_deg"])
            anchor_exact[idx] = R_ci.T @ gravity_from_rp_cam(rp, pp)
            anchor_best_sign[idx] = R_ci.T @ gravity_from_rp_cam(bsr * rp, bsp * pp)

        res = {}
        g_ol = run_complementary_attitude_filter(g_hat, a_hat, seq["dt"], beta=0.0, g_init=g_gt[0])
        res["flow_gyro_openloop"] = eval_attitude_vs_gt(g_ol, g_gt)

        g_flow = run_complementary_attitude_filter(g_hat, a_hat, seq["dt"], beta=0.04, g_init=g_gt[0])
        res["flow32r_tcn_6axis"] = eval_attitude_vs_gt(g_flow, g_gt)

        for label, amap in [("official_sign", anchor_exact), (f"best_sign_{best_sign_name}", anchor_best_sign)]:
            for alpha in [0.25, 0.5]:
                for gate in [180.0, 15.0]:
                    g_dr, nu, ns = run_dual_rate_filter(g_hat, seq["dt"], amap, alpha=alpha, gate_deg=gate, g_init=g_gt[0])
                    m = eval_attitude_vs_gt(g_dr, g_gt)
                    m["anchors_used"] = nu
                    m["anchors_skipped"] = ns
                    res[f"dual_{label}_a{alpha}_g{int(gate)}"] = m

        report["dual_rate_fusion"][seq_name] = res
        print(f"=== {seq_name} Dual-Rate Fusion ===", flush=True)
        for k, v in res.items():
            print(
                f"  {k:44s}: mae={v['tilt_geodesic_mae_deg']:.2f}deg, rmse={v['tilt_geodesic_rmse_deg']:.2f}deg, "
                f"roll_mae={v['roll_mae_deg']:.2f}, pitch_mae={v['pitch_mae_deg']:.2f}",
                flush=True,
            )

    (ROOT / "dual_rate_fusion_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved dual_rate_fusion_verification.json", flush=True)


if __name__ == "__main__":
    main()
