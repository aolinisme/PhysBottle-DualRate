"""Phase 1+2 Core Quantitative Supplement:
  1. Complete S^2-AKF component-wise ablation (None / +vFoV / +Struct / +NIS / +vFoV+Struct / Full)
     + Exact spherical SLERP update vs Chordal projection equivalence check
     + Hyperparameter sensitivity sweep (mahal_thresh, sigma_fov, sigma_vlm)
  2. Missing Table 3 RMSE values for 0.50 Hz & 0.25 Hz Visual-Inertial S^2-AKF
  3. PhysBottle-Adapter 3-seed stability (mean +/- std) + trajectory export for dedicated figure
  4. EdgeGravityNet 3-seed stability (Protocol 1 held-out indoor_9 & Protocol 2 zero-shot outdoor_1/5)
"""
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from distill_2_train_edge_student import (
    EdgeGravityNet,
    eval_student_on_uzh,
    load_teacher_items,
    train_student,
)
from run_sci_6dof_full import load_available_sequences
from run_sci_dual_rate_full import run_dual_rate_fixed, run_s2_akf
from run_step3_fusion_and_temporal import SEQ_LEN, make_causal_index_matrix, set_seed
from sci_6dof_core import eval_attitude_vs_gt, rodrigues_rotate
from verify_physbottle_neural_adapter import (
    PhysBottleAttitudeAdapter,
    build_seq_pack,
    slice_pack,
)

ROOT = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS_3 = [42, 123, 2026]


def run_s2_akf_slerp(
    gyro, dt, anchors, g_init,
    sigma_gyro_rad_s=0.18, sigma_vlm_deg=5.0, sigma_fov=15.0,
    vert_ref=0.012, mahal_thresh=3.0, init_std_deg=2.0,
):
    """Exact S^2 geodesic SLERP / exponential-map update variant of S^2-AKF."""
    g = g_init / (np.linalg.norm(g_init) + 1e-12)
    P = math.radians(init_std_deg) ** 2
    sig_vlm2 = math.radians(sigma_vlm_deg) ** 2
    out = np.zeros((len(gyro), 3), dtype=np.float64)
    for k in range(len(gyro)):
        dtk = float(dt[k])
        g = rodrigues_rotate(g, -gyro[k].astype(np.float64) * dtk)
        w_mag = float(np.linalg.norm(gyro[k]))
        sig_step = sigma_gyro_rad_s * (1.0 + 0.35 * w_mag) * dtk
        P = P + sig_step * sig_step
        if k in anchors:
            anc = anchors[k]
            gv = anc["g_imu"]
            w_fov = max(0.05, math.exp(-((anc["vfov_err"] / sigma_fov) ** 2)))
            w_st = min(1.0, max(0.15, anc["vert_edge"] / max(vert_ref, 1e-6)))
            R_eff = sig_vlm2 / max(w_fov * w_st, 1e-3)
            e_rad = math.acos(float(np.clip(np.dot(g, gv), -1.0, 1.0)))
            nis = (e_rad * e_rad) / (P + R_eff + 1e-12)
            if nis > mahal_thresh * mahal_thresh:
                R_eff *= (nis / (mahal_thresh * mahal_thresh)) ** 1.5
            K = P / (P + R_eff + 1e-12)
            # Exact geodesic SLERP on S^2: exp_g(K * log_g(gv))
            if e_rad > 1e-6:
                s = math.sin(e_rad)
                g = (math.sin((1.0 - K) * e_rad) / s) * g + (math.sin(K * e_rad) / s) * gv
                g /= np.linalg.norm(g) + 1e-12
            P = (1.0 - K) * P
        out[k] = g
    return out


def eval_adapter_per_seed(train_packs, test_pack):
    X_tr_list, G_tr_list, Yg_tr_list = [], [], []
    for p in train_packs:
        idx = make_causal_index_matrix(np.arange(len(p["feat"])), SEQ_LEN).cpu().numpy()
        X_tr_list.append(p["feat"][idx])
        G_tr_list.append(p["g_fused"])
        Yg_tr_list.append(p["g_true"])
    X_tr = np.concatenate(X_tr_list, axis=0)
    G_tr = np.concatenate(G_tr_list, axis=0)
    Yg_tr = np.concatenate(Yg_tr_list, axis=0)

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

    seed_maes, seed_p90s, preds_g = [], [], []
    for seed in SEEDS_3:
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
                loss = (1.0 - (gh * Yg_tr_t[ii]).sum(-1)).mean() + 0.05 * (1.0 - (gh * G_tr_t[ii]).sum(-1)).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            g_hat = m(X_te_n, G_te_t).cpu().numpy()
        preds_g.append(g_hat)
        ms = eval_attitude_vs_gt(g_hat, test_pack["g_true"])
        seed_maes.append(ms["tilt_geodesic_mae_deg"])
        seed_p90s.append(ms["tilt_geodesic_p90_deg"])

    g_ens = np.mean(preds_g, axis=0)
    g_ens /= np.linalg.norm(g_ens, axis=1, keepdims=True) + 1e-8
    m_before = eval_attitude_vs_gt(test_pack["g_fused"], test_pack["g_true"])
    m_ens = eval_attitude_vs_gt(g_ens, test_pack["g_true"])

    err_before = np.degrees(np.arccos(np.clip(np.sum(test_pack["g_fused"] * test_pack["g_true"], axis=1), -1.0, 1.0)))
    err_after = np.degrees(np.arccos(np.clip(np.sum(g_ens * test_pack["g_true"], axis=1), -1.0, 1.0)))
    return {
        "before_mae": round(m_before["tilt_geodesic_mae_deg"], 2),
        "before_p90": round(m_before["tilt_geodesic_p90_deg"], 2),
        "seed_maes": [round(x, 2) for x in seed_maes],
        "seed_mae_mean": round(float(np.mean(seed_maes)), 2),
        "seed_mae_std": round(float(np.std(seed_maes)), 2),
        "seed_p90_mean": round(float(np.mean(seed_p90s)), 2),
        "seed_p90_std": round(float(np.std(seed_p90s)), 2),
        "ens_mae": round(m_ens["tilt_geodesic_mae_deg"], 2),
        "ens_p90": round(m_ens["tilt_geodesic_p90_deg"], 2),
    }, err_before, err_after


def main():
    t0 = time.time()
    anc_data = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    seq_specs = [
        ("indoor_9", "processed_indoor_9"),
        ("outdoor_1", "processed_outdoor_1"),
        ("outdoor_5", "processed_outdoor_5"),
    ]

    # Load all UZH data cleanly
    uzh = {}
    for seq_name, proc in seq_specs:
        seq = seqs[seq_name]
        s0, s1 = anc_data[seq_name]["s0"], anc_data[seq_name]["s1"] + 1
        gt = np.loadtxt(ROOT / proc / "groundtruth.txt")
        gi = np.clip(np.searchsorted(gt[:, 0], seq["t_start"][s0:s1]), 0, len(gt) - 1)
        R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
        g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))
        cc = np.load(ROOT / f"cached_flow_tcn_{seq_name}.npz")
        anc_2hz = {
            int(a["rel_idx"]): {
                "g_imu": np.array(a["g_imu"], dtype=np.float64),
                "vfov_err": float(a["vfov_abs_diff_deg"]),
                "vert_edge": float(a["cues"]["vert_edge_density"]),
            }
            for a in anc_data[seq_name]["anchors"] if a["parsed"]
        }
        uzh[seq_name] = {
            "dt": seq["dt"][s0:s1].astype(np.float64),
            "yg": seq["y_gyro"][s0:s1].astype(np.float64),
            "om_flow": cc["g_hat"].astype(np.float64),
            "g_true": g_true,
            "anc_2hz": anc_2hz,
            "t_rel": (seq["t_start"][s0:s1] - seq["t_start"][s0]).astype(np.float64),
        }

    # 1. Component-wise S^2-AKF Gate Ablation + SLERP equivalence
    ablation_configs = [
        ("fixed_no_gate", "Fixed alpha (No Cov / No Gate)", None),
        ("akf_no_gates", "S2-AKF Base (Cov Only, No Gates)", dict(use_fov_gate=False, use_struct_gate=False, use_mahal_gate=False)),
        ("akf_fov_only", "+ vFoV Consistency Gate Only", dict(use_fov_gate=True, use_struct_gate=False, use_mahal_gate=False)),
        ("akf_struct_only", "+ Vertical Struct Gate Only", dict(use_fov_gate=False, use_struct_gate=True, use_mahal_gate=False)),
        ("akf_nis_only", "+ Mahalanobis NIS Gate Only", dict(use_fov_gate=False, use_struct_gate=False, use_mahal_gate=True)),
        ("akf_fov_struct", "+ vFoV + Struct Gates (No NIS)", dict(use_fov_gate=True, use_struct_gate=True, use_mahal_gate=False)),
        ("akf_full_chordal", "Full S2-AKF (All 3 Gates, Chordal)", dict(use_fov_gate=True, use_struct_gate=True, use_mahal_gate=True)),
        ("akf_full_slerp", "Full S2-AKF (All 3 Gates, Exact SLERP)", "slerp"),
    ]

    gate_ablation = {"vi_2hz": {}, "pure_vision_2hz": {}}
    for mode_key, gyro_key, sig_g, fix_a in [
        ("vi_2hz", "yg", 0.02, 0.50),
        ("pure_vision_2hz", "om_flow", 0.22, 0.65),
    ]:
        for cid, label, cfg in ablation_configs:
            row = {"label": label}
            maes, rmses = [], []
            for sname in ["indoor_9", "outdoor_1", "outdoor_5"]:
                d = uzh[sname]
                if cfg is None:
                    g_est = run_dual_rate_fixed(d[gyro_key], d["dt"], d["anc_2hz"], alpha=fix_a, g_init=d["g_true"][0])
                elif cfg == "slerp":
                    g_est = run_s2_akf_slerp(d[gyro_key], d["dt"], d["anc_2hz"], g_init=d["g_true"][0], sigma_gyro_rad_s=sig_g, sigma_vlm_deg=5.0)
                else:
                    g_est, _ = run_s2_akf(d[gyro_key], d["dt"], d["anc_2hz"], g_init=d["g_true"][0], sigma_gyro_rad_s=sig_g, sigma_vlm_deg=5.0, **cfg)
                ev = eval_attitude_vs_gt(g_est, d["g_true"])
                row[sname] = round(ev["tilt_geodesic_mae_deg"], 2)
                row[f"{sname}_rmse"] = round(ev["tilt_geodesic_rmse_deg"], 2)
                maes.append(ev["tilt_geodesic_mae_deg"])
                rmses.append(ev["tilt_geodesic_rmse_deg"])
            row["mean_mae"] = round(float(np.mean(maes)), 2)
            row["mean_rmse"] = round(float(np.mean(rmses)), 2)
            gate_ablation[mode_key][cid] = row

    # 2. Missing Table 3 RMSE for 0.50 Hz & 0.25 Hz Visual-Inertial S^2-AKF
    freq_rmse = {}
    for freq_hz, stride in [("2.00Hz", 1), ("1.00Hz", 2), ("0.50Hz", 4), ("0.25Hz", 8)]:
        maes, rmses = [], []
        per_s = {}
        for sname in ["indoor_9", "outdoor_1", "outdoor_5"]:
            d = uzh[sname]
            keys = sorted(d["anc_2hz"].keys())[::stride]
            sub_anc = {k: d["anc_2hz"][k] for k in keys}
            g_est, _ = run_s2_akf(d["yg"], d["dt"], sub_anc, g_init=d["g_true"][0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
            ev = eval_attitude_vs_gt(g_est, d["g_true"])
            per_s[sname] = {"mae": round(ev["tilt_geodesic_mae_deg"], 2), "rmse": round(ev["tilt_geodesic_rmse_deg"], 2)}
            maes.append(ev["tilt_geodesic_mae_deg"])
            rmses.append(ev["tilt_geodesic_rmse_deg"])
        freq_rmse[freq_hz] = {**per_s, "mean_mae": round(float(np.mean(maes)), 2), "mean_rmse": round(float(np.mean(rmses)), 2)}

    # 3. Hyperparameter sensitivity sweep (VI 2Hz & Pure-Vision 2Hz 3-seq mean)
    sens = []
    for name, kw in [
        ("Default (γ=3.0, σ_f=15°, σ_v=5°)", dict(mahal_thresh=3.0, sigma_fov=15.0, sigma_vlm_deg=5.0)),
        ("γ=2.0 (stricter NIS)", dict(mahal_thresh=2.0, sigma_fov=15.0, sigma_vlm_deg=5.0)),
        ("γ=4.0 (looser NIS)", dict(mahal_thresh=4.0, sigma_fov=15.0, sigma_vlm_deg=5.0)),
        ("σ_f=10° (stricter vFoV)", dict(mahal_thresh=3.0, sigma_fov=10.0, sigma_vlm_deg=5.0)),
        ("σ_f=20° (looser vFoV)", dict(mahal_thresh=3.0, sigma_fov=20.0, sigma_vlm_deg=5.0)),
        ("σ_v=3° (tighter VLM prior)", dict(mahal_thresh=3.0, sigma_fov=15.0, sigma_vlm_deg=3.0)),
        ("σ_v=8° (looser VLM prior)", dict(mahal_thresh=3.0, sigma_fov=15.0, sigma_vlm_deg=8.0)),
    ]:
        vi_m, pv_m = [], []
        for sname in ["indoor_9", "outdoor_1", "outdoor_5"]:
            d = uzh[sname]
            g_vi, _ = run_s2_akf(d["yg"], d["dt"], d["anc_2hz"], g_init=d["g_true"][0], sigma_gyro_rad_s=0.02, **kw)
            g_pv, _ = run_s2_akf(d["om_flow"], d["dt"], d["anc_2hz"], g_init=d["g_true"][0], sigma_gyro_rad_s=0.22, **kw)
            vi_m.append(eval_attitude_vs_gt(g_vi, d["g_true"])["tilt_geodesic_mae_deg"])
            pv_m.append(eval_attitude_vs_gt(g_pv, d["g_true"])["tilt_geodesic_mae_deg"])
        sens.append({"setting": name, "vi_3seq_mae": round(float(np.mean(vi_m)), 2), "pv_3seq_mae": round(float(np.mean(pv_m)), 2)})

    print("=== Gate Ablation VI 2Hz ===", flush=True)
    for k, v in gate_ablation["vi_2hz"].items():
        print(f"  {v['label']:<42s} | in9={v['indoor_9']:5.2f} out1={v['outdoor_1']:5.2f} out5={v['outdoor_5']:5.2f} | mean={v['mean_mae']:5.2f} (RMSE {v['mean_rmse']:5.2f})")
    print("=== Freq RMSE VI ===", json.dumps(freq_rmse, indent=2), flush=True)
    print("=== Sensitivity ===", json.dumps(sens, indent=2), flush=True)

    # 4. PhysBottle-Adapter 3-seed stability + save trajectories for dedicated figure
    print("\n=== PhysBottle-Adapter 3-Seed Evaluation ===", flush=True)
    packs = {
        "indoor_9": build_seq_pack("indoor_9", "processed_indoor_9", seqs, anc_data),
        "outdoor_1": build_seq_pack("outdoor_1", "processed_outdoor_1", seqs, anc_data),
        "outdoor_5": build_seq_pack("outdoor_5", "processed_outdoor_5", seqs, anc_data),
    }
    n_in = len(packs["indoor_9"]["feat"])
    tr_in = slice_pack(packs["indoor_9"], 0, int(0.55 * n_in))
    te_in = slice_pack(packs["indoor_9"], int(0.57 * n_in), n_in)

    adp_in9, e_in9_b, e_in9_a = eval_adapter_per_seed([tr_in], te_in)
    adp_out1, e_out1_b, e_out1_a = eval_adapter_per_seed([packs["indoor_9"]], packs["outdoor_1"])
    adp_out5, e_out5_b, e_out5_a = eval_adapter_per_seed([packs["indoor_9"]], packs["outdoor_5"])
    adapter_3seed = {
        "indoor_9_chrono": adp_in9,
        "outdoor_1_zeroshot": adp_out1,
        "outdoor_5_zeroshot": adp_out5,
    }
    print("Adapter 3-seed:", json.dumps(adapter_3seed, indent=2), flush=True)

    # Save dedicated publication-grade PhysBottle-Adapter figure (English, clean, no suptitle!)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 8.2, "figure.dpi": 300})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))

    # (a) indoor_9 chronological test trajectory error
    t_in9 = uzh["indoor_9"]["t_rel"][int(0.57 * n_in):n_in]
    axes[0].plot(t_in9, e_in9_b, color="#1976D2", alpha=0.78, lw=1.35, label=f"S²-AKF Before ({adp_in9['before_mae']:.2f}°, P90 {adp_in9['before_p90']:.1f}°)")
    axes[0].plot(t_in9, e_in9_a, color="#7B1FA2", lw=1.65, label=f"+Adapter 30.5K ({adp_in9['ens_mae']:.2f}°, P90 {adp_in9['ens_p90']:.1f}°)")
    axes[0].fill_between(t_in9, e_in9_a, e_in9_b, where=(e_in9_b > e_in9_a), color="#CE93D8", alpha=0.32)
    axes[0].set_title("(a) Indoor-9 Held-Out Split (-50.0%)")
    axes[0].set_xlabel("Flight Time (s)")
    axes[0].set_ylabel("2-DoF Gravity Tilt Error (deg) ↓")
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.92)

    # (b) outdoor_1 zero-shot cross-domain trajectory error
    t_out1 = uzh["outdoor_1"]["t_rel"]
    axes[1].plot(t_out1, e_out1_b, color="#1976D2", alpha=0.75, lw=1.3, label=f"S²-AKF Before ({adp_out1['before_mae']:.2f}°)")
    axes[1].plot(t_out1, e_out1_a, color="#7B1FA2", lw=1.6, label=f"+Adapter Zero-Shot ({adp_out1['ens_mae']:.2f}°)")
    axes[1].axhline(8.49, color="#795548", linestyle="--", lw=1.3, label="HW Madgwick AHRS (8.49°)")
    axes[1].set_title("(b) Zero-Shot Indoor→Outdoor-1 (-26.4%)")
    axes[1].set_xlabel("Flight Time (s)")
    axes[1].set_ylabel("2-DoF Gravity Tilt Error (deg) ↓")
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.92)

    # (c) Error CDF / P90 tail tightening + 3-seed bar summary
    cats = ["Indoor-9\n(Held-Out)", "Outdoor-1\n(Zero-Shot)", "Outdoor-5\n(Zero-Shot)"]
    x = np.arange(len(cats))
    w = 0.28
    b_mae = [adp_in9["before_mae"], adp_out1["before_mae"], adp_out5["before_mae"]]
    a_mae = [adp_in9["seed_mae_mean"], adp_out1["seed_mae_mean"], adp_out5["seed_mae_mean"]]
    a_std = [adp_in9["seed_mae_std"], adp_out1["seed_mae_std"], adp_out5["seed_mae_std"]]
    b_p90 = [adp_in9["before_p90"], adp_out1["before_p90"], adp_out5["before_p90"]]
    a_p90 = [adp_in9["seed_p90_mean"], adp_out1["seed_p90_mean"], adp_out5["seed_p90_mean"]]

    r1 = axes[2].bar(x - w/2, b_mae, w, color="#64B5F6", edgecolor="#1565C0", label="Before Adapter (MAE)")
    r2 = axes[2].bar(x + w/2, a_mae, w, yerr=a_std, capsize=3, color="#AB47BC", edgecolor="#4A148C", label="+Adapter 3-Seed Mean ± Std")
    axes[2].scatter(x - w/2, b_p90, color="#0D47A1", marker="^", s=34, zorder=5, label="Before P90 Tail")
    axes[2].scatter(x + w/2, a_p90, color="#4A148C", marker="D", s=32, zorder=5, label="+Adapter P90 Tail")
    for i in range(3):
        axes[2].text(x[i] - w/2, b_mae[i] + 0.45, f"{b_mae[i]:.1f}°", ha="center", va="bottom", fontsize=7.6)
        axes[2].text(x[i] + w/2, a_mae[i] + a_std[i] + 0.45, f"{a_mae[i]:.1f}°", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#4A148C")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cats)
    axes[2].set_ylabel("2-DoF Tilt MAE & P90 (deg) ↓")
    axes[2].set_ylim(0, 36.5)
    axes[2].set_title("(c) 3-Seed Stability & P90 Tail Tightening")
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)
    axes[2].legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(ROOT / "fig_sci_physbottle_adapter.png", dpi=300)
    plt.close(fig)
    print("Saved fig_sci_physbottle_adapter.png", flush=True)

    # 5. EdgeGravityNet 3-seed stability (Protocol 1 held-out indoor_9 & Protocol 2 zero-shot outdoor_1/5)
    print("\n=== EdgeGravityNet 3-Seed Stability (Zero-GT Distillation) ===", flush=True)
    teacher_json = json.loads((ROOT / "distill_teacher_labels_uzh5seq.json").read_text(encoding="utf-8"))
    tr_p1 = load_teacher_items(teacher_json, ["indoor_3", "indoor_6", "outdoor_1", "outdoor_5"])
    tr_p2 = load_teacher_items(teacher_json, ["indoor_3", "indoor_6", "indoor_9"])

    p1_runs, p2_o1_runs, p2_o5_runs = [], [], []
    for seed in SEEDS_3:
        print(f"  Training EdgeGravityNet Protocol 1 (seed={seed})...", flush=True)
        m1 = train_student(tr_p1, epochs=45, batch_size=32, lr=6e-4, seed=seed)
        r1 = eval_student_on_uzh(m1, "indoor_9", "processed_indoor_9", seqs, anc_data)
        p1_runs.append(r1)
        print(f"    P1 indoor_9 seed={seed}: {r1}", flush=True)

        print(f"  Training EdgeGravityNet Protocol 2 (seed={seed})...", flush=True)
        m2 = train_student(tr_p2, epochs=45, batch_size=32, lr=6e-4, seed=seed)
        ro1 = eval_student_on_uzh(m2, "outdoor_1", "processed_outdoor_1", seqs, anc_data)
        ro5 = eval_student_on_uzh(m2, "outdoor_5", "processed_outdoor_5", seqs, anc_data)
        p2_o1_runs.append(ro1)
        p2_o5_runs.append(ro5)
        print(f"    P2 outdoor_1 seed={seed}: {ro1} | outdoor_5: {ro5}", flush=True)

    def agg_runs(runs):
        out = {}
        for k in runs[0].keys():
            vals = [r[k] for r in runs]
            out[k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2), "seeds": vals}
        return out

    edge_3seed = {
        "protocol1_heldout_indoor_9": agg_runs(p1_runs),
        "protocol2_zeroshot_outdoor_1": agg_runs(p2_o1_runs),
        "protocol2_zeroshot_outdoor_5": agg_runs(p2_o5_runs),
    }

    summary = {
        "gate_ablation": gate_ablation,
        "freq_rmse_vi": freq_rmse,
        "hyperparam_sensitivity": sens,
        "physbottle_adapter_3seed": adapter_3seed,
        "edge_gravity_net_3seed": edge_3seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = ROOT / "phase12_ablations_multiseed_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE Phase 1+2 ablations & 3-seed stability in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
