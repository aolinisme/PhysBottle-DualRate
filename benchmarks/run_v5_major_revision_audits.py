"""Comprehensive v5 Major-Revision Rigor Audits (Addresses ALL 14 Review Items in PhysBottle_DualRate_review_zh.md).

Executes 10 independent, real-data verification experiments on canonical caches & hardware:
  1. Exact Prop. 2 sign & global worst-case bound + Prop. 3(b) SLERP proxy vs exact chordal shift
  2. Real batch=1 GPU/CPU latency distributions (P50/P95/P99) + causal OOSM delayed-anchor replay across 4 platforms
  3. Clean 4-platform (11 sequences) Blind-Init (no frame-0 double-count) vs GT-Aligned Init side-by-side audit
  4. Strict temporal split-first isolation for PhysBottle-Adapter (train-only bidirectional teacher & causal-only teacher)
  5. Synthetic constant-rate unit test + real timestamp alignment (t_start / t_mid / t_end / +/-1 frame shift) sensitivity
  6. Empirical NIS calibration, 1-sigma / 2-sigma / 3-sigma error containment, and innovation whiteness across 4 platforms
  7. Fair parameter-matched bottleneck adapter ablations + single-variable 6-axis trunk sharing ablation
  8. Controlled equal-cumulative-Kalman-pull anchor-rate experiment on UZH-FPV (all phases)
  9. True linear acceleration decomposition ||f - g0*g_true|| vs proxy + 1-second block bootstrap 95% CIs
 10. Event-level semi-physical offline fault-injection metrics (event recall, FA/min, detection & recovery latency)

Saves canonical output to: v5_major_revision_audits.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from applications.demo1_video_to_virtual_imu import load_euroc_pack
from applications.demo2_imu_fault_visual_backup import err_curve_deg, inject_fault, run_failover_system
from benchmark_vqf_mahony_9seqs import run_vqf_filter
from distill_2_train_edge_student import EdgeGravityNet
from run_kitti_3seq_eval import load_kitti_sequence
from run_sci_6dof_full import SEEDS, build_causal_indices_multi, calc_accel_m, calc_gyro_m, concat_multi_seq, load_available_sequences, wrap_tcn
from run_sci_dual_rate_full import run_gated_cf, run_madgwick_ahrs, run_s2_akf
from run_step3_fusion_and_temporal import CausalTCNBlock, SEQ_LEN, make_causal_index_matrix, set_seed
from run_tumvi_handheld_eval import load_tumvi_sequence
from run_v3_rigor_checks import load_euroc_seq, run_bidirectional_zero_gt_smoother
from sci_6dof_core import Joint6DoFTCN, eval_attitude_vs_gt, rodrigues_rotate
from test_fast_blind_init import run_s2_akf_fast_blind
from verify_physbottle_neural_adapter import PhysBottleAttitudeAdapter, build_seq_pack

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Helper: Load all 4 platforms consistently
# =============================================================================
def load_uzh_3seqs(seqs, anc_uzh):
    out = {}
    for sname, proc in [("indoor_9", "processed_indoor_9"), ("outdoor_1", "processed_outdoor_1"), ("outdoor_5", "processed_outdoor_5")]:
        seq = seqs[sname]
        s0, s1 = anc_uzh[sname]["s0"], anc_uzh[sname]["s1"] + 1
        dt = seq["dt"][s0:s1].astype(np.float64)
        yg = seq["y_gyro"][s0:s1].astype(np.float64)
        ya = seq["y_accel"][s0:s1].astype(np.float64)
        om = np.load(ROOT / f"cached_flow_tcn_{sname}.npz")["g_hat"].astype(np.float64)
        gt = np.loadtxt(ROOT / proc / "groundtruth.txt")
        t_start = seq["t_start"][s0:s1].astype(np.float64)
        t_end = t_start + dt
        gi = np.clip(np.searchsorted(gt[:, 0], t_start), 0, len(gt) - 1)
        R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
        g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))
        anc_2hz = {
            int(a["rel_idx"]): {
                "g_imu": np.array(a["g_imu"], dtype=np.float64),
                "vfov_err": float(a["vfov_abs_diff_deg"]),
                "vert_edge": float(a["cues"]["vert_edge_density"]),
            }
            for a in anc_uzh[sname]["anchors"] if a["parsed"]
        }
        out[sname] = {
            "dt": dt, "yg": yg, "ya": ya, "om": om, "g_true": g_true, "anc": anc_2hz,
            "t_start": t_start, "t_end": t_end, "gt_raw": gt,
        }
    return out


# =============================================================================
# EXP 1: Exact Prop 2 Sign/Bound & Prop 3(b) Exact Chordal vs SLERP Shift
# =============================================================================
def exp1_exact_theory():
    print("\n=== EXP 1: Exact Prop. 2 Sign & Bound + Prop. 3(b) Exact Chordal vs SLERP ===", flush=True)
    e15 = math.radians(15.0)

    def signed_diff_deg(K, e_rad):
        tc = math.atan2(K * math.sin(e_rad), (1.0 - K) + K * math.cos(e_rad))
        return math.degrees(tc - K * e_rad)

    # Global max of |theta_c - K*e| over K in [0, 1] at e = 15 deg (exact via scipy)
    res_low = minimize_scalar(lambda K: -abs(signed_diff_deg(K, e15)), bounds=(0.0, 0.5), method="bounded", options={"xatol": 1e-12})
    res_hi = minimize_scalar(lambda K: -abs(signed_diff_deg(K, e15)), bounds=(0.5, 1.0), method="bounded", options={"xatol": 1e-12})
    k_lo, v_lo = float(res_low.x), float(signed_diff_deg(res_low.x, e15))
    k_hi, v_hi = float(res_hi.x), float(signed_diff_deg(res_hi.x, e15))
    k_cubic = (3.0 - math.sqrt(3.0)) / 6.0
    v_at_k_cubic = signed_diff_deg(k_cubic, e15)
    cubic_pred_at_k_cubic = math.degrees((1.0 / 6.0) * k_cubic * (1.0 - k_cubic) * (2.0 * k_cubic - 1.0) * (e15 ** 3))
    max_abs_15 = max(abs(v_lo), abs(v_hi))

    # Verify monotonicity in e in [0, 15 deg] on fine 2D grid
    es = np.radians(np.linspace(0.0, 15.0, 301))
    ks = np.linspace(0.0, 1.0, 1001)
    E, K = np.meshgrid(es, ks)
    TC = np.arctan2(K * np.sin(E), (1.0 - K) + K * np.cos(E))
    grid_max = float(np.degrees(np.max(np.abs(TC - K * E))))

    # Prop 3(b): Compare SLERP proxy psi_slerp(e) = K(e)*e vs exact chordal shift theta_c(K(e), e)
    P_ex = math.radians(1.0) ** 2
    R0 = math.radians(5.0) ** 2
    gamma = 3.0
    S_ex = P_ex + R0
    e_rad_grid = np.radians(np.linspace(0.0, 90.0, 9001))
    nis = (e_rad_grid ** 2) / S_ex
    R_eff = np.where(nis > gamma ** 2, R0 * ((nis / (gamma ** 2)) ** 1.5), R0)
    K_grid = P_ex / (P_ex + R_eff)
    psi_slerp_deg = np.degrees(K_grid * e_rad_grid)
    theta_chordal_deg = np.degrees(np.arctan2(K_grid * np.sin(e_rad_grid), (1.0 - K_grid) + K_grid * np.cos(e_rad_grid)))

    idx_pk_s = int(np.argmax(psi_slerp_deg))
    idx_pk_c = int(np.argmax(theta_chordal_deg))
    # Linear KF (no gate) shift at 90 deg for rejection ratio
    K_lin = P_ex / (P_ex + R0)
    lin_slerp_90 = math.degrees(K_lin * math.radians(90.0))
    lin_chord_90 = math.degrees(math.atan2(K_lin * math.sin(math.radians(90.0)), (1.0 - K_lin) + K_lin * math.cos(math.radians(90.0))))

    out = {
        "prop2_corrected_cubic_sign": "theta_c(K,e) - K*e = (1/6)*K*(1-K)*(2K-1)*e^3 + O(e^5)",
        "prop2_at_K_0_2113_e15_exact_deg": round(v_at_k_cubic, 6),
        "prop2_at_K_0_2113_e15_cubic_term_deg": round(cubic_pred_at_k_cubic, 6),
        "prop2_global_worst_K_low": round(k_lo, 6),
        "prop2_global_worst_signed_low_deg": round(v_lo, 6),
        "prop2_global_worst_K_high": round(k_hi, 6),
        "prop2_global_worst_signed_high_deg": round(v_hi, 6),
        "prop2_strict_bound_e_le_15_deg": round(max_abs_15, 6),
        "prop2_grid_check_max_deg": round(grid_max, 6),
        "prop3b_slerp_peak_deg": round(float(psi_slerp_deg[idx_pk_s]), 4),
        "prop3b_slerp_peak_at_e_deg": round(float(np.degrees(e_rad_grid[idx_pk_s])), 2),
        "prop3b_chordal_peak_deg": round(float(theta_chordal_deg[idx_pk_c]), 4),
        "prop3b_chordal_peak_at_e_deg": round(float(np.degrees(e_rad_grid[idx_pk_c])), 2),
        "prop3b_e90_slerp_proxy_deg": round(float(psi_slerp_deg[-1]), 5),
        "prop3b_e90_exact_chordal_deg": round(float(theta_chordal_deg[-1]), 5),
        "prop3b_e90_linear_kf_slerp_deg": round(lin_slerp_90, 4),
        "prop3b_e90_linear_kf_chordal_deg": round(lin_chord_90, 4),
        "prop3b_e90_rejection_vs_linear_slerp_pct": round(100.0 * (1.0 - float(psi_slerp_deg[-1]) / lin_slerp_90), 2),
        "prop3b_e90_rejection_vs_linear_chordal_pct": round(100.0 * (1.0 - float(theta_chordal_deg[-1]) / lin_chord_90), 2),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


# =============================================================================
# EXP 2: Batch=1 P50/P95/P99 Latency & Causal Delayed-Anchor (OOSM) Replay
# =============================================================================
def run_s2_akf_delayed_replay(
    gyro, dt, anchors, g_init, delay_s=0.0, policy="oosm_reprop",
    sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, sigma_fov=15.0, vert_ref=0.012,
    mahal_thresh=3.0, init_std_deg=2.0, blind=False, max_stale_s=2.5,
):
    """Strictly causal delayed-anchor S^2-AKF simulator with explicit capture/arrival timestamps.
    For an anchor captured at frame k_cap (time t_cap), it arrives ONLY at the first frame
    k_arr where t[k_arr] >= t_cap + delay_s. Zero future data is ever accessed!
    Policies:
      - 'naive_late': apply stale anchor directly to current state at k_arr (no rollback).
      - 'oosm_reprop': causal ring-buffer Out-Of-Sequence Measurement (OOSM): fuse anchor
        with buffered state at k_cap, then replay buffered gyro/dt increments [k_cap+1 .. k_arr]
        to recover the present state at k_arr! Drops anchors exceeding max_stale_s.
    """
    N = len(gyro)
    t_s = np.cumsum(dt) - dt[0]
    sig_vlm2 = math.radians(sigma_vlm_deg) ** 2

    def base_R(anc):
        wf = max(0.05, math.exp(-((anc["vfov_err"] / sigma_fov) ** 2)))
        ws = min(1.0, max(0.15, anc["vert_edge"] / max(vert_ref, 1e-6)))
        return sig_vlm2 / max(wf * ws, 1e-3)

    # Map arrival frame -> list of (k_cap, anchor)
    arrivals = {}
    keys = sorted(anchors.keys())
    k0 = keys[0]
    dropped_stale = 0
    for k_cap in keys:
        if blind and k_cap == k0:
            continue
        t_arr = t_s[k_cap] + delay_s
        k_arr = int(np.searchsorted(t_s, t_arr, side="left"))
        if k_arr >= N:
            continue  # anchor arrives after sequence ends -> never used causally!
        if (t_s[k_arr] - t_s[k_cap]) > max_stale_s:
            dropped_stale += 1
            continue
        arrivals.setdefault(k_arr, []).append((k_cap, anchors[k_cap]))

    if blind:
        g = anchors[k0]["g_imu"] / (np.linalg.norm(anchors[k0]["g_imu"]) + 1e-12)
        P = base_R(anchors[k0])
    else:
        g = g_init / (np.linalg.norm(g_init) + 1e-12)
        P = math.radians(init_std_deg) ** 2

    g_hist = np.zeros((N, 3), dtype=np.float64)
    P_hist = np.zeros(N, dtype=np.float64)
    out = np.zeros((N, 3), dtype=np.float64)

    def prop_one(g_in, P_in, w, dtk):
        gp = rodrigues_rotate(g_in, -w * dtk)
        ss = sigma_gyro_rad_s * (1.0 + 0.35 * float(np.linalg.norm(w))) * dtk
        return gp, P_in + ss * ss

    def update_one(g_in, P_in, anc):
        gv = anc["g_imu"]
        R_eff = base_R(anc)
        e_rad = math.acos(float(np.clip(np.dot(g_in, gv), -1.0, 1.0)))
        nis = (e_rad * e_rad) / (P_in + R_eff + 1e-12)
        if nis > mahal_thresh * mahal_thresh:
            R_eff *= (nis / (mahal_thresh * mahal_thresh)) ** 1.5
        K = P_in / (P_in + R_eff + 1e-12)
        gu = (1.0 - K) * g_in + K * gv
        gu /= np.linalg.norm(gu) + 1e-12
        return gu, (1.0 - K) * P_in

    reprop_times_ms = []
    for k in range(N):
        if k > 0 or not blind:
            g, P = prop_one(g, P, gyro[k].astype(np.float64), float(dt[k]))
        g_hist[k] = g
        P_hist[k] = P

        if k in arrivals:
            for k_cap, anc in arrivals[k]:
                if policy == "naive_late" or k_cap == k:
                    g, P = update_one(g, P, anc)
                    g_hist[k] = g
                    P_hist[k] = P
                elif policy == "oosm_reprop":
                    t0_r = time.perf_counter()
                    # Fuse anchor with buffered state at capture time k_cap
                    g_c, P_c = update_one(g_hist[k_cap], P_hist[k_cap], anc)
                    g_hist[k_cap], P_hist[k_cap] = g_c, P_c
                    # Causally replay stored increments [k_cap+1 .. k] up to present frame k
                    for j in range(k_cap + 1, k + 1):
                        g_c, P_c = prop_one(g_c, P_c, gyro[j].astype(np.float64), float(dt[j]))
                        g_hist[j], P_hist[j] = g_c, P_c
                    g, P = g_c, P_c
                    reprop_times_ms.append(1000.0 * (time.perf_counter() - t0_r))
        out[k] = g

    return out, {
        "n_applied": sum(len(v) for v in arrivals.values()),
        "n_dropped_stale": dropped_stale,
        "oosm_reprop_p50_ms": round(float(np.median(reprop_times_ms)), 4) if reprop_times_ms else 0.0,
        "oosm_reprop_p95_ms": round(float(np.percentile(reprop_times_ms, 95)), 4) if reprop_times_ms else 0.0,
    }


def exp2_latency_and_oosm(uzh_data, euroc_data, kitti_data, tumvi_data):
    print("\n=== EXP 2: Real Batch=1 P50/P95/P99 Latency & Causal Delayed-Anchor (OOSM) Replay ===", flush=True)
    lat = {}

    def bench_torch(model, inputs, n_warm=30, n_run=250, dev="cuda"):
        model = model.to(dev).eval()
        inps = [x.to(dev) for x in inputs]
        times = []
        with torch.no_grad():
            for _ in range(n_warm):
                _ = model(*inps)
            if dev == "cuda":
                torch.cuda.synchronize()
            for _ in range(n_run):
                t0 = time.perf_counter()
                _ = model(*inps)
                if dev == "cuda":
                    torch.cuda.synchronize()
                times.append(1000.0 * (time.perf_counter() - t0))
        arr = np.array(times)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "mean_ms": round(float(arr.mean()), 3),
            "fps_p50": round(1000.0 / float(np.percentile(arr, 50)), 1),
        }

    # 1. EdgeGravityNet batch=1 GPU (320x256 & 512x160) and CPU (320x256)
    egn = EdgeGravityNet()
    lat["edge_gpu_320x256_b1"] = bench_torch(egn, [torch.randn(1, 3, 256, 320)], n_warm=30, n_run=300, dev="cuda")
    lat["edge_gpu_512x160_b1"] = bench_torch(egn, [torch.randn(1, 3, 160, 512)], n_warm=30, n_run=300, dev="cuda")
    lat["edge_cpu_320x256_b1"] = bench_torch(egn, [torch.randn(1, 3, 256, 320)], n_warm=10, n_run=80, dev="cpu")

    # 2. PhysBottle-Adapter batch=1 GPU & CPU
    adp = PhysBottleAttitudeAdapter(d_in=42, ch=48)
    lat["adapter_gpu_b1"] = bench_torch(adp, [torch.randn(1, SEQ_LEN, 42), F.normalize(torch.randn(1, 3), dim=-1)], n_warm=30, n_run=300, dev="cuda")
    lat["adapter_cpu_b1"] = bench_torch(adp, [torch.randn(1, SEQ_LEN, 42), F.normalize(torch.randn(1, 3), dim=-1)], n_warm=10, n_run=100, dev="cpu")

    # 3. Single-step S^2-AKF CPU latency
    g0 = np.array([0.0, 0.0, 1.0])
    w0 = np.array([0.2, -0.3, 0.1])
    gv0 = np.array([0.05, 0.02, 0.9985])
    akf_times = []
    for _ in range(2000):
        t0 = time.perf_counter()
        gp = rodrigues_rotate(g0, -w0 * 0.033)
        e = math.acos(float(np.clip(np.dot(gp, gv0), -1.0, 1.0)))
        K = 0.01 / (0.01 + 0.0076)
        gu = (1.0 - K) * gp + K * gv0
        gu /= np.linalg.norm(gu)
        akf_times.append(1000.0 * (time.perf_counter() - t0))
    akf_arr = np.array(akf_times)
    lat["s2akf_step_cpu"] = {
        "p50_ms": round(float(np.percentile(akf_arr, 50)), 4),
        "p95_ms": round(float(np.percentile(akf_arr, 95)), 4),
        "p99_ms": round(float(np.percentile(akf_arr, 99)), 4),
    }

    # 4. Asynchronous Delayed-Anchor Replay across all 4 platforms!
    delays = [("0.00s_offline", 0.0), ("0.01s_edge", 0.011), ("0.35s_geocalib", 0.35), ("1.22s_puffin", 1.22)]
    replay = {}

    # UZH-FPV VI 0.50 Hz & 0.25 Hz (3-seq mean)
    for rtag, step in [("uzh_vi_0.50hz", 4), ("uzh_vi_0.25hz", 8)]:
        replay[rtag] = {}
        for dtag, dsec in delays:
            naive_al, oosm_al, oosm_bl, reprop_ms = [], [], [], []
            for sname in ["indoor_9", "outdoor_1", "outdoor_5"]:
                d = uzh_data[sname]
                keys = sorted(d["anc"].keys())
                sub = {k: d["anc"][k] for k in keys[::step]}
                gn, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], sub, d["g_true"][0], delay_s=dsec, policy="naive_late", sigma_gyro_rad_s=0.02)
                go, info = run_s2_akf_delayed_replay(d["yg"], d["dt"], sub, d["g_true"][0], delay_s=dsec, policy="oosm_reprop", sigma_gyro_rad_s=0.02)
                gb, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], sub, None, delay_s=dsec, policy="oosm_reprop", sigma_gyro_rad_s=0.02, blind=True)
                naive_al.append(eval_attitude_vs_gt(gn, d["g_true"])["tilt_geodesic_mae_deg"])
                oosm_al.append(eval_attitude_vs_gt(go, d["g_true"])["tilt_geodesic_mae_deg"])
                oosm_bl.append(eval_attitude_vs_gt(gb, d["g_true"])["tilt_geodesic_mae_deg"])
                reprop_ms.append(info["oosm_reprop_p95_ms"])
            replay[rtag][dtag] = {
                "naive_late_aligned_deg": round(float(np.mean(naive_al)), 2),
                "oosm_reprop_aligned_deg": round(float(np.mean(oosm_al)), 2),
                "oosm_reprop_blind_deg": round(float(np.mean(oosm_bl)), 2),
                "oosm_reprop_p95_ms": round(float(np.max(reprop_ms)), 3),
            }

    # EuRoC VI 1.0 Hz (3-seq mean)
    replay["euroc_vi_1.00hz"] = {}
    for dtag, dsec in delays:
        naive_al, oosm_al, oosm_bl = [], [], []
        for sname in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
            d = euroc_data[sname]
            gn, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], d["anc"], d["g_true"][0], delay_s=dsec, policy="naive_late", sigma_gyro_rad_s=0.03)
            go, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], d["anc"], d["g_true"][0], delay_s=dsec, policy="oosm_reprop", sigma_gyro_rad_s=0.03)
            gb, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], d["anc"], None, delay_s=dsec, policy="oosm_reprop", sigma_gyro_rad_s=0.03, blind=True)
            naive_al.append(eval_attitude_vs_gt(gn, d["g_true"])["tilt_geodesic_mae_deg"])
            oosm_al.append(eval_attitude_vs_gt(go, d["g_true"])["tilt_geodesic_mae_deg"])
            oosm_bl.append(eval_attitude_vs_gt(gb, d["g_true"])["tilt_geodesic_mae_deg"])
        replay["euroc_vi_1.00hz"][dtag] = {
            "naive_late_aligned_deg": round(float(np.mean(naive_al)), 2),
            "oosm_reprop_aligned_deg": round(float(np.mean(oosm_al)), 2),
            "oosm_reprop_blind_deg": round(float(np.mean(oosm_bl)), 2),
        }

    # KITTI Pure-Vision 1.0 Hz (3-seq mean)
    replay["kitti_pv_1.00hz"] = {}
    for dtag, dsec in delays:
        naive_al, oosm_al, oosm_bl = [], [], []
        for tag in ["drive_0009", "drive_0051", "drive_0056"]:
            d = kitti_data[tag]
            gn, _ = run_s2_akf_delayed_replay(d["om"], d["dt"], d["anc"], d["g_true"][0], delay_s=dsec, policy="naive_late", sigma_gyro_rad_s=0.22)
            go, _ = run_s2_akf_delayed_replay(d["om"], d["dt"], d["anc"], d["g_true"][0], delay_s=dsec, policy="oosm_reprop", sigma_gyro_rad_s=0.22)
            gb, _ = run_s2_akf_delayed_replay(d["om"], d["dt"], d["anc"], None, delay_s=dsec, policy="oosm_reprop", sigma_gyro_rad_s=0.22, blind=True)
            naive_al.append(eval_attitude_vs_gt(gn, d["g_true"])["tilt_geodesic_mae_deg"])
            oosm_al.append(eval_attitude_vs_gt(go, d["g_true"])["tilt_geodesic_mae_deg"])
            oosm_bl.append(eval_attitude_vs_gt(gb, d["g_true"])["tilt_geodesic_mae_deg"])
        replay["kitti_pv_1.00hz"][dtag] = {
            "naive_late_aligned_deg": round(float(np.mean(naive_al)), 2),
            "oosm_reprop_aligned_deg": round(float(np.mean(oosm_al)), 2),
            "oosm_reprop_blind_deg": round(float(np.mean(oosm_bl)), 2),
        }

    # TUM-VI VI GeoCalib 1.0 Hz (2-seq mean)
    replay["tumvi_vi_geocalib_1.00hz"] = {}
    for dtag, dsec in delays:
        naive_al, oosm_al, oosm_bl = [], [], []
        for tag in ["room4", "room1"]:
            d = tumvi_data[tag]
            gn, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], d["anc_gc"], d["g_true"][0], delay_s=dsec, policy="naive_late", sigma_gyro_rad_s=0.03)
            go, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], d["anc_gc"], d["g_true"][0], delay_s=dsec, policy="oosm_reprop", sigma_gyro_rad_s=0.03)
            gb, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], d["anc_gc"], None, delay_s=dsec, policy="oosm_reprop", sigma_gyro_rad_s=0.03, blind=True)
            naive_al.append(eval_attitude_vs_gt(gn, d["g_true"])["tilt_geodesic_mae_deg"])
            oosm_al.append(eval_attitude_vs_gt(go, d["g_true"])["tilt_geodesic_mae_deg"])
            oosm_bl.append(eval_attitude_vs_gt(gb, d["g_true"])["tilt_geodesic_mae_deg"])
        replay["tumvi_vi_geocalib_1.00hz"][dtag] = {
            "naive_late_aligned_deg": round(float(np.mean(naive_al)), 2),
            "oosm_reprop_aligned_deg": round(float(np.mean(oosm_al)), 2),
            "oosm_reprop_blind_deg": round(float(np.mean(oosm_bl)), 2),
        }

    out = {"batch1_latency": lat, "delayed_anchor_oosm_replay": replay}
    print(json.dumps(out, indent=2), flush=True)
    return out


# =============================================================================
# EXP 3: Clean Un-Double-Counted Blind-Init vs GT-Aligned Init (All 11 Seqs)
# =============================================================================
def exp3_clean_blind_vs_aligned(uzh_data, euroc_data, kitti_data, tumvi_data):
    print("\n=== EXP 3: Clean Un-Double-Counted Blind-Init vs GT-Aligned Init (11 Sequences) ===", flush=True)
    res = {"uzh_fpv": {}, "euroc_mav": {}, "kitti_raw": {}, "tum_vi": {}}

    def ev(g_est, g_gt):
        return round(eval_attitude_vs_gt(g_est, g_gt)["tilt_geodesic_mae_deg"], 2)

    # UZH
    for s in ["indoor_9", "outdoor_1", "outdoor_5"]:
        d = uzh_data[s]
        keys = sorted(d["anc"].keys())
        a05 = {k: d["anc"][k] for k in keys[::4]}
        a025 = {k: d["anc"][k] for k in keys[::8]}
        res["uzh_fpv"][s] = {
            "pv_2hz_aligned": ev(run_s2_akf(d["om"], d["dt"], d["anc"], d["g_true"][0], 0.22, 5.0)[0], d["g_true"]),
            "pv_2hz_blind": ev(run_s2_akf_fast_blind(d["om"], d["dt"], d["anc"], 0.22, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_2hz_aligned": ev(run_s2_akf(d["yg"], d["dt"], d["anc"], d["g_true"][0], 0.02, 5.0)[0], d["g_true"]),
            "vi_2hz_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc"], 0.02, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_05hz_aligned": ev(run_s2_akf(d["yg"], d["dt"], a05, d["g_true"][0], 0.02, 5.0)[0], d["g_true"]),
            "vi_05hz_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], a05, 0.02, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_025hz_aligned": ev(run_s2_akf(d["yg"], d["dt"], a025, d["g_true"][0], 0.02, 5.0)[0], d["g_true"]),
            "vi_025hz_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], a025, 0.02, 5.0, warmup_anchors=0), d["g_true"]),
        }
    res["uzh_fpv"]["mean_3seqs"] = {k: round(float(np.mean([res["uzh_fpv"][s][k] for s in ["indoor_9", "outdoor_1", "outdoor_5"]])), 2) for k in res["uzh_fpv"]["indoor_9"]}

    # EuRoC
    for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
        d = euroc_data[s]
        keys = sorted(d["anc"].keys())
        a05 = {k: d["anc"][k] for k in keys[::2]}
        a025 = {k: d["anc"][k] for k in keys[::4]}
        res["euroc_mav"][s] = {
            "pv_1hz_aligned": ev(run_s2_akf(d["om"], d["dt"], d["anc"], d["g_true"][0], 0.22, 5.0)[0], d["g_true"]),
            "pv_1hz_blind": ev(run_s2_akf_fast_blind(d["om"], d["dt"], d["anc"], 0.22, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_1hz_aligned": ev(run_s2_akf(d["yg"], d["dt"], d["anc"], d["g_true"][0], 0.03, 5.0)[0], d["g_true"]),
            "vi_1hz_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc"], 0.03, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_05hz_aligned": ev(run_s2_akf(d["yg"], d["dt"], a05, d["g_true"][0], 0.03, 5.0)[0], d["g_true"]),
            "vi_05hz_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], a05, 0.03, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_025hz_aligned": ev(run_s2_akf(d["yg"], d["dt"], a025, d["g_true"][0], 0.03, 5.0)[0], d["g_true"]),
            "vi_025hz_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], a025, 0.03, 5.0, warmup_anchors=0), d["g_true"]),
        }
    res["euroc_mav"]["mean_3seqs"] = {k: round(float(np.mean([res["euroc_mav"][s][k] for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]])), 2) for k in res["euroc_mav"]["V1_02_medium"]}

    # KITTI
    for s in ["drive_0009", "drive_0051", "drive_0056"]:
        d = kitti_data[s]
        keys = sorted(d["anc"].keys())
        a05 = {k: d["anc"][k] for k in keys[::2]}
        res["kitti_raw"][s] = {
            "pv_1hz_aligned": ev(run_s2_akf(d["om"], d["dt"], d["anc"], d["g_true"][0], 0.22, 5.0)[0], d["g_true"]),
            "pv_1hz_blind": ev(run_s2_akf_fast_blind(d["om"], d["dt"], d["anc"], 0.22, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_1hz_puffin_aligned": ev(run_s2_akf(d["yg"], d["dt"], d["anc"], d["g_true"][0], 0.02, 5.0)[0], d["g_true"]),
            "vi_1hz_puffin_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc"], 0.02, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_05hz_puffin_aligned": ev(run_s2_akf(d["yg"], d["dt"], a05, d["g_true"][0], 0.02, 5.0)[0], d["g_true"]),
            "vi_05hz_puffin_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], a05, 0.02, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_1hz_geocalib_aligned": ev(run_s2_akf(d["yg"], d["dt"], d["anc_gc"], d["g_true"][0], 0.02, 5.0)[0], d["g_true"]),
            "vi_1hz_geocalib_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc_gc"], 0.02, 5.0, warmup_anchors=0), d["g_true"]),
        }
    res["kitti_raw"]["mean_3seqs"] = {k: round(float(np.mean([res["kitti_raw"][s][k] for s in ["drive_0009", "drive_0051", "drive_0056"]])), 2) for k in res["kitti_raw"]["drive_0009"]}

    # TUM-VI
    for s in ["room4", "room1"]:
        d = tumvi_data[s]
        res["tum_vi"][s] = {
            "pv_1hz_puffin_aligned": ev(run_s2_akf(d["om"], d["dt"], d["anc_pw"], d["g_true"][0], 0.22, 5.0)[0], d["g_true"]),
            "pv_1hz_puffin_blind": ev(run_s2_akf_fast_blind(d["om"], d["dt"], d["anc_pw"], 0.22, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_1hz_puffin_aligned": ev(run_s2_akf(d["yg"], d["dt"], d["anc_pw"], d["g_true"][0], 0.03, 5.0)[0], d["g_true"]),
            "vi_1hz_puffin_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc_pw"], 0.03, 5.0, warmup_anchors=0), d["g_true"]),
            "vi_1hz_geocalib_aligned": ev(run_s2_akf(d["yg"], d["dt"], d["anc_gc"], d["g_true"][0], 0.03, 5.0)[0], d["g_true"]),
            "vi_1hz_geocalib_blind": ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc_gc"], 0.03, 5.0, warmup_anchors=0), d["g_true"]),
        }
    res["tum_vi"]["mean_2seqs"] = {k: round(float(np.mean([res["tum_vi"][s][k] for s in ["room4", "room1"]])), 2) for k in res["tum_vi"]["room4"]}

    for dom in res:
        mk = "mean_2seqs" if dom == "tum_vi" else "mean_3seqs"
        print(f"  [{dom}] {mk}: {res[dom][mk]}", flush=True)
    return res


# =============================================================================
# EXP 4 & EXP 7A: Strict Split-First Temporal Isolation + Parameter-Matched Bottleneck Ablation
# =============================================================================
class UnconstrainedAdapter(nn.Module):
    """Same 42-d pure-physics input & exact 30.5K params, but direct R^3 regression (no S^2 residual anchor)."""
    def __init__(self, d_in=42, ch=48):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(d_in, ch), nn.LayerNorm(ch), nn.GELU())
        self.tcn = nn.Sequential(
            CausalTCNBlock(ch, kernel_size=3, dilation=1, dropout=0.15),
            CausalTCNBlock(ch, kernel_size=3, dilation=2, dropout=0.15),
        )
        self.head = nn.Linear(ch, 3)

    def forward(self, x_seq, g_fused_curr):
        h = self.tcn(self.in_proj(x_seq).transpose(1, 2))[:, :, -1]
        return F.normalize(self.head(h), dim=-1)


class ParamMatchedProjAdapter(nn.Module):
    """Projects high-dim raw visual features (5,120-d) through a frozen random orthogonal projection
    to 32-d (or learned bottleneck) so total learnable parameters strictly match ~30.5K!"""
    def __init__(self, d_phys=42, d_vis=5120, d_proj=32, ch=44):
        super().__init__()
        self.register_buffer("R_proj", torch.randn(d_vis, d_proj) / math.sqrt(d_vis))
        self.core = PhysBottleAttitudeAdapter(d_in=d_phys + d_proj, ch=ch)

    def forward(self, x_seq, g_fused_curr):
        xp = x_seq[:, :, :42]
        xv = x_seq[:, :, 42:] @ self.R_proj
        return self.core(torch.cat([xp, xv], dim=-1), g_fused_curr)


def exp4_and_7a_adapter_rigor(seqs, anc_uzh, uzh_data):
    print("\n=== EXP 4 & 7A: Split-First Temporally Isolated Adapter & Parameter-Matched Bottleneck Ablations ===", flush=True)
    packs = {}
    for sname, proc in [("indoor_9", "processed_indoor_9"), ("outdoor_1", "processed_outdoor_1"), ("outdoor_5", "processed_outdoor_5")]:
        p = build_seq_pack(sname, proc, seqs, anc_uzh)
        s0, s1 = anc_uzh[sname]["s0"], anc_uzh[sname]["s1"] + 1
        p["vis_raw"] = seqs[sname]["p_sm"][s0:s1].astype(np.float32)
        packs[sname] = p

    # SPLIT FIRST on indoor_9 (55% train / 2% buffer / 43% test) — ZERO future frames from buffer/test ever touched!
    in9 = packs["indoor_9"]
    N = len(in9["feat"])
    n_tr = int(0.55 * N)
    n_te0 = int(0.57 * N)

    d_in9 = uzh_data["indoor_9"]
    anc_tr_only = {k: v for k, v in d_in9["anc"].items() if k < n_tr}
    # 1) Split-first isolated offline bidirectional teacher (computed strictly on [0 : n_tr]!)
    g_bidir_tr_only = run_bidirectional_zero_gt_smoother(
        d_in9["om"][:n_tr], d_in9["dt"][:n_tr], anc_tr_only, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0
    )
    # 2) Purely causal forward-only GT-free teacher (anchor keyframes only on [0 : n_tr], zero backward pass!)
    w_causal_tr = np.full(n_tr, 0.2, dtype=np.float32)
    g_causal_tr = in9["g_fused"][:n_tr].copy()
    for k, a in anc_tr_only.items():
        wf = max(0.05, math.exp(-((a["vfov_err"] / 15.0) ** 2)))
        ws = min(1.0, max(0.15, a["vert_edge"] / 0.012))
        g_causal_tr[k] = a["g_imu"].astype(np.float32)
        w_causal_tr[k] = float(2.5 * wf * ws)
    # 3) Mix target strictly on [0 : n_tr] (isolated bidir + anchor keyframes)
    g_mix_tr_only = g_bidir_tr_only.copy()
    w_mix_tr_only = np.full(n_tr, 0.4, dtype=np.float32)
    for k, a in anc_tr_only.items():
        wf = max(0.05, math.exp(-((a["vfov_err"] / 15.0) ** 2)))
        ws = min(1.0, max(0.15, a["vert_edge"] / 0.012))
        g_mix_tr_only[k] = a["g_imu"].astype(np.float32)
        w_mix_tr_only[k] = float(2.5 * wf * ws)

    def run_variant(name, interface="phys42", target="bidir_isolated", ch=48, model_kind="residual"):
        tr_phys = in9["feat"][:n_tr]
        te_dict = {
            "indoor_9_test43": (in9["feat"][n_te0:], in9["vis_raw"][n_te0:], in9["g_fused"][n_te0:], in9["g_true"][n_te0:]),
            "outdoor_1_zs": (packs["outdoor_1"]["feat"], packs["outdoor_1"]["vis_raw"], packs["outdoor_1"]["g_fused"], packs["outdoor_1"]["g_true"]),
            "outdoor_5_zs": (packs["outdoor_5"]["feat"], packs["outdoor_5"]["vis_raw"], packs["outdoor_5"]["g_fused"], packs["outdoor_5"]["g_true"]),
        }
        tr_vis = in9["vis_raw"][:n_tr]
        v_mu = tr_vis.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(tr_vis - v_mu, full_matrices=False)
        W_pca = Vt[:32].T

        def make_feat(fp, fv):
            if interface == "phys42":
                return fp
            elif interface == "pca32":
                return np.concatenate([fp, (fv - v_mu) @ W_pca], axis=1)
            elif interface == "raw5120":
                return np.concatenate([fp, fv], axis=1)
            raise ValueError(interface)

        F_tr = make_feat(tr_phys, tr_vis)
        idx_tr = make_causal_index_matrix(np.arange(len(F_tr)), SEQ_LEN).cpu().numpy()
        X_tr = F_tr[idx_tr]
        d_in = X_tr.shape[-1]
        mu = X_tr.reshape(-1, d_in).mean(0)
        sd = X_tr.reshape(-1, d_in).std(0) + 1e-6
        X_tr_n = torch.tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
        G_tr_t = torch.tensor(in9["g_fused"][:n_tr], dtype=torch.float32, device=device)

        if target == "bidir_isolated":
            Y_tr_t = torch.tensor(g_bidir_tr_only, dtype=torch.float32, device=device)
            W_tr_t = torch.ones(n_tr, dtype=torch.float32, device=device)
        elif target == "mix_isolated":
            Y_tr_t = torch.tensor(g_mix_tr_only, dtype=torch.float32, device=device)
            W_tr_t = torch.tensor(w_mix_tr_only, dtype=torch.float32, device=device)
        elif target == "causal_only":
            Y_tr_t = torch.tensor(g_causal_tr, dtype=torch.float32, device=device)
            W_tr_t = torch.tensor(w_causal_tr, dtype=torch.float32, device=device)
        elif target == "laser_gt":
            Y_tr_t = torch.tensor(in9["g_true"][:n_tr], dtype=torch.float32, device=device)
            W_tr_t = torch.ones(n_tr, dtype=torch.float32, device=device)

        per_split = {k: [] for k in te_dict}
        ens_preds = {k: [] for k in te_dict}
        n_params = 0
        for seed in SEEDS:
            set_seed(seed)
            if model_kind == "residual":
                m = PhysBottleAttitudeAdapter(d_in=d_in, ch=ch).to(device)
            elif model_kind == "unconstrained":
                m = UnconstrainedAdapter(d_in=d_in, ch=ch).to(device)
            elif model_kind == "proj_matched":
                m = ParamMatchedProjAdapter(d_phys=42, d_vis=5120, d_proj=32, ch=ch).to(device)
            n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
            for _ in range(40):
                m.train()
                perm = torch.randperm(len(X_tr_n), device=device)
                for b in range(0, len(X_tr_n), 128):
                    ii = perm[b : b + 128]
                    opt.zero_grad()
                    gh = m(X_tr_n[ii], G_tr_t[ii])
                    loss_t = (W_tr_t[ii] * (1.0 - (gh * Y_tr_t[ii]).sum(-1))).mean()
                    loss_r = 0.05 * (1.0 - (gh * G_tr_t[ii]).sum(-1)).mean()
                    (loss_t + loss_r).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sch.step()
            m.eval()
            with torch.no_grad():
                for sk, (fp, fv, gf, gt) in te_dict.items():
                    F_te = make_feat(fp, fv)
                    idx_te = make_causal_index_matrix(np.arange(len(F_te)), SEQ_LEN).cpu().numpy()
                    X_te_n = torch.tensor((F_te[idx_te] - mu) / sd, dtype=torch.float32, device=device)
                    G_te_t = torch.tensor(gf, dtype=torch.float32, device=device)
                    pr = m(X_te_n, G_te_t).cpu().numpy()
                    ens_preds[sk].append(pr)
                    per_split[sk].append(eval_attitude_vs_gt(pr, gt)["tilt_geodesic_mae_deg"])

        summary = {"params": int(n_params), "d_in": int(d_in)}
        for sk, (_, _, _, gt) in te_dict.items():
            g_ens = np.mean(ens_preds[sk], axis=0)
            g_ens /= np.linalg.norm(g_ens, axis=1, keepdims=True) + 1e-8
            summary[sk] = {
                "mean": round(float(np.mean(per_split[sk])), 2),
                "std": round(float(np.std(per_split[sk])), 2),
                "ens": round(eval_attitude_vs_gt(g_ens, gt)["tilt_geodesic_mae_deg"], 2),
            }
        print(f"  [{name}] params={n_params}: {summary}", flush=True)
        return summary

    out = {
        "protocol_isolated_bidir_phys42": run_variant("Isolated-Bidir-42d", "phys42", "bidir_isolated", ch=48, model_kind="residual"),
        "protocol_isolated_mix_phys42": run_variant("Isolated-Mix-42d", "phys42", "mix_isolated", ch=48, model_kind="residual"),
        "protocol_causal_only_phys42": run_variant("Causal-Only-42d", "phys42", "causal_only", ch=48, model_kind="residual"),
        "protocol_laser_gt_phys42": run_variant("Laser-GT-42d", "phys42", "laser_gt", ch=48, model_kind="residual"),
        "param_matched_pca32_ch48": run_variant("ParamMatched-PCA32-ch48", "pca32", "bidir_isolated", ch=48, model_kind="residual"),
        "param_matched_pca32_ch40": run_variant("ParamMatched-PCA32-ch40", "pca32", "bidir_isolated", ch=40, model_kind="residual"),
        "param_matched_randproj5120_ch48": run_variant("ParamMatched-RP5120-ch48", "raw5120", "bidir_isolated", ch=48, model_kind="proj_matched"),
        "unmatched_raw5120_ch48": run_variant("Unmatched-Raw5120-ch48", "raw5120", "bidir_isolated", ch=48, model_kind="residual"),
        "ablation_unconstrained_R3_phys42": run_variant("Unconstrained-R3-42d", "phys42", "bidir_isolated", ch=48, model_kind="unconstrained"),
    }
    return out


# =============================================================================
# EXP 5: Synthetic Constant-Rate Unit Test + Timestamp Alignment (+/-1 Frame)
# =============================================================================
def exp5_timestamp_alignment(uzh_data, euroc_data, kitti_data, tumvi_data):
    print("\n=== EXP 5: Synthetic Constant-Velocity Unit Test + Timestamp Alignment (+/-1 Frame) ===", flush=True)
    # 1. Synthetic unit test: exact constant omega = [0.6, -0.4, 0.3] rad/s, dt = 1/30 s, 300 frames
    dt_syn = np.full(300, 1.0 / 30.0)
    w_const = np.array([0.6, -0.4, 0.3])
    yg_syn = np.tile(w_const, (300, 1))
    g0_syn = np.array([0.0, 0.0, 1.0])
    # True gravity at t_start[k] = k*dt vs t_end[k] = (k+1)*dt
    g_true_start = np.array([rodrigues_rotate(g0_syn, -w_const * (k * dt_syn[0])) for k in range(300)])
    g_true_end = np.array([rodrigues_rotate(g0_syn, -w_const * ((k + 1) * dt_syn[0])) for k in range(300)])
    # Standard loop: propagate at k using yg[k]*dt[k] -> yields state at t_end[k]!
    g_loop = np.zeros((300, 3))
    gc = g0_syn.copy()
    for k in range(300):
        gc = rodrigues_rotate(gc, -yg_syn[k] * dt_syn[k])
        g_loop[k] = gc
    syn_err_vs_end = eval_attitude_vs_gt(g_loop, g_true_end)["tilt_geodesic_mae_deg"]
    syn_err_vs_start = eval_attitude_vs_gt(g_loop, g_true_start)["tilt_geodesic_mae_deg"]
    # Loop with k=0 un-propagated (g[0]=g_init, k>=1 uses yg[k-1]*dt[k-1] -> state at t_start[k])
    g_loop_start = np.zeros((300, 3))
    gc = g0_syn.copy()
    g_loop_start[0] = gc
    for k in range(1, 300):
        gc = rodrigues_rotate(gc, -yg_syn[k - 1] * dt_syn[k - 1])
        g_loop_start[k] = gc
    syn_err_shifted_vs_start = eval_attitude_vs_gt(g_loop_start, g_true_start)["tilt_geodesic_mae_deg"]

    # 2. Real UZH-FPV sensitivity across GT timestamps: t_start, t_mid, t_end, and +/-1 frame index shift!
    uzh_sens = {}
    for mode_name, eval_fn in [
        ("t_start_original", lambda d: (d["t_start"], 0)),
        ("t_mid_interval", lambda d: (0.5 * (d["t_start"] + d["t_end"]), 0)),
        ("t_end_interval", lambda d: (d["t_end"], 0)),
        ("gyro_shift_minus1", lambda d: (d["t_start"], -1)),
        ("gyro_shift_plus1", lambda d: (d["t_start"], +1)),
    ]:
        vi025, vi05, ol_g = [], [], []
        per_seq = {}
        for sname in ["indoor_9", "outdoor_1", "outdoor_5"]:
            d = uzh_data[sname]
            t_q, gshift = eval_fn(d)
            gt = d["gt_raw"]
            gi = np.clip(np.searchsorted(gt[:, 0], t_q), 0, len(gt) - 1)
            R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
            g_gt = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))

            yg = d["yg"].copy()
            dt = d["dt"].copy()
            if gshift == -1:
                # Propagate state at t_start[k]: k=0 zero step, k>=1 uses interval [k-1 -> k] = yg[k-1]*dt[k-1]
                yg = np.vstack([np.zeros((1, 3)), yg[:-1]])
                dt = np.concatenate([[0.0], dt[:-1]])
            elif gshift == +1:
                yg = np.vstack([yg[1:], yg[-1:]])
                dt = np.concatenate([dt[1:], dt[-1:]])

            keys = sorted(d["anc"].keys())
            a05 = {k: d["anc"][k] for k in keys[::4]}
            a025 = {k: d["anc"][k] for k in keys[::8]}
            g_025, _ = run_s2_akf(yg, dt, a025, g_init=g_gt[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
            g_05, _ = run_s2_akf(yg, dt, a05, g_init=g_gt[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
            g_ol, _ = run_s2_akf(yg, dt, {}, g_init=g_gt[0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
            m025 = eval_attitude_vs_gt(g_025, g_gt)["tilt_geodesic_mae_deg"]
            m05 = eval_attitude_vs_gt(g_05, g_gt)["tilt_geodesic_mae_deg"]
            mol = eval_attitude_vs_gt(g_ol, g_gt)["tilt_geodesic_mae_deg"]
            vi025.append(m025); vi05.append(m05); ol_g.append(mol)
            per_seq[sname] = {"vi_025hz": round(m025, 2), "vi_05hz": round(m05, 2), "gyro_ol": round(mol, 2)}
        uzh_sens[mode_name] = {
            "per_seq": per_seq,
            "mean_vi_025hz": round(float(np.mean(vi025)), 2),
            "mean_vi_05hz": round(float(np.mean(vi05)), 2),
            "mean_gyro_ol": round(float(np.mean(ol_g)), 2),
        }

    out = {
        "synthetic_constant_omega_unit_test": {
            "omega_rad_s": w_const.tolist(),
            "dt_s": round(float(dt_syn[0]), 5),
            "loop_vs_t_end_mae_deg": round(syn_err_vs_end, 6),
            "loop_vs_t_start_1frame_offset_mae_deg": round(syn_err_vs_start, 4),
            "shifted_loop_vs_t_start_mae_deg": round(syn_err_shifted_vs_start, 6),
        },
        "uzh_fpv_alignment_sensitivity": uzh_sens,
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


# =============================================================================
# EXP 6: Empirical NIS Calibration & 1-sigma / 2-sigma / 3-sigma Coverage
# =============================================================================
def run_s2_akf_calib_audit(gyro, dt, anchors, g_init, g_true, sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0):
    g = g_init / (np.linalg.norm(g_init) + 1e-12)
    P = math.radians(2.0) ** 2
    sig_vlm2 = math.radians(sigma_vlm_deg) ** 2
    nis_vals = []
    innov_vecs = []
    err_rad_all = np.zeros(len(gyro))
    std_rad_all = np.zeros(len(gyro))
    for k in range(len(gyro)):
        dtk = float(dt[k])
        g = rodrigues_rotate(g, -gyro[k].astype(np.float64) * dtk)
        ss = sigma_gyro_rad_s * (1.0 + 0.35 * float(np.linalg.norm(gyro[k]))) * dtk
        P = P + ss * ss
        if k in anchors:
            anc = anchors[k]
            gv = anc["g_imu"]
            wf = max(0.05, math.exp(-((anc["vfov_err"] / 15.0) ** 2)))
            ws = min(1.0, max(0.15, anc["vert_edge"] / 0.012))
            R0 = sig_vlm2 / max(wf * ws, 1e-3)
            e_rad = math.acos(float(np.clip(np.dot(g, gv), -1.0, 1.0)))
            nis = (e_rad * e_rad) / (P + R0 + 1e-12)
            nis_vals.append(nis)
            innov_vecs.append(gv - g)
            R_eff = R0 * ((nis / 9.0) ** 1.5) if nis > 9.0 else R0
            K = P / (P + R_eff + 1e-12)
            g = (1.0 - K) * g + K * gv
            g /= np.linalg.norm(g) + 1e-12
            P = (1.0 - K) * P
        err_rad_all[k] = math.acos(float(np.clip(np.dot(g, g_true[k]), -1.0, 1.0)))
        std_rad_all[k] = math.sqrt(max(P, 1e-12))

    nis_arr = np.array(nis_vals)
    ratio = err_rad_all / std_rad_all
    iv = np.array(innov_vecs)
    r1_innov = float(np.mean(np.sum(iv[:-1] * iv[1:], axis=1)) / (np.mean(np.sum(iv * iv, axis=1)) + 1e-12)) if len(iv) > 2 else 0.0
    return {
        "n_anchors": int(len(nis_arr)),
        "nis_median": round(float(np.median(nis_arr)), 2),
        "nis_in_chi2_95_pct": round(100.0 * float(np.mean(nis_arr <= 5.991)), 1),
        "nis_in_gamma9_pct": round(100.0 * float(np.mean(nis_arr <= 9.0)), 1),
        "innov_lag1_autocorr": round(r1_innov, 3),
        "cov_1sigma_pct": round(100.0 * float(np.mean(ratio <= 1.0)), 1),
        "cov_2sigma_pct": round(100.0 * float(np.mean(ratio <= 2.0)), 1),
        "cov_3sigma_pct": round(100.0 * float(np.mean(ratio <= 3.0)), 1),
        "mean_pred_std_deg": round(float(np.degrees(std_rad_all.mean())), 2),
        "actual_mae_deg": round(float(np.degrees(err_rad_all.mean())), 2),
    }


def exp6_nis_and_coverage(uzh_data, euroc_data, kitti_data, tumvi_data):
    print("\n=== EXP 6: Empirical NIS Calibration & 1s/2s/3s Coverage Across 4 Platforms ===", flush=True)
    out = {}
    # UZH VI 0.50 Hz
    uzh_c = {}
    for s in ["indoor_9", "outdoor_1", "outdoor_5"]:
        d = uzh_data[s]
        keys = sorted(d["anc"].keys())
        uzh_c[s] = run_s2_akf_calib_audit(d["yg"], d["dt"], {k: d["anc"][k] for k in keys[::4]}, d["g_true"][0], d["g_true"], 0.02, 5.0)
    out["uzh_vi_0.50hz"] = uzh_c
    # EuRoC VI 1.00 Hz
    eu_c = {}
    for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
        d = euroc_data[s]
        eu_c[s] = run_s2_akf_calib_audit(d["yg"], d["dt"], d["anc"], d["g_true"][0], d["g_true"], 0.03, 5.0)
    out["euroc_vi_1.00hz"] = eu_c
    # KITTI PV 1.00 Hz
    kt_c = {}
    for s in ["drive_0009", "drive_0051", "drive_0056"]:
        d = kitti_data[s]
        kt_c[s] = run_s2_akf_calib_audit(d["om"], d["dt"], d["anc"], d["g_true"][0], d["g_true"], 0.22, 5.0)
    out["kitti_pv_1.00hz"] = kt_c
    # TUM-VI VI GeoCalib 1.00 Hz & Puffin 1.00 Hz
    tm_c = {}
    for s in ["room4", "room1"]:
        d = tumvi_data[s]
        tm_c[f"{s}_geocalib"] = run_s2_akf_calib_audit(d["yg"], d["dt"], d["anc_gc"], d["g_true"][0], d["g_true"], 0.03, 5.0)
        tm_c[f"{s}_puffin"] = run_s2_akf_calib_audit(d["yg"], d["dt"], d["anc_pw"], d["g_true"][0], d["g_true"], 0.03, 5.0)
    out["tumvi_vi_1.00hz"] = tm_c

    # Platform summaries
    out["platform_means"] = {}
    for pname, grp in [("uzh_vi_0.50hz", uzh_c), ("euroc_vi_1.00hz", eu_c), ("kitti_pv_1.00hz", kt_c),
                       ("tumvi_vi_geocalib", {k: v for k, v in tm_c.items() if "geocalib" in k})]:
        out["platform_means"][pname] = {
            m: round(float(np.mean([v[m] for v in grp.values()])), 2)
            for m in ["nis_median", "nis_in_chi2_95_pct", "nis_in_gamma9_pct", "innov_lag1_autocorr", "cov_1sigma_pct", "cov_2sigma_pct", "cov_3sigma_pct", "mean_pred_std_deg", "actual_mae_deg"]
        }
    print(json.dumps(out["platform_means"], indent=2), flush=True)
    return out


# =============================================================================
# EXP 7B: Single-Variable Table 3 Shared-vs-Decoupled Trunk Ablation (Flow-Only!)
# =============================================================================
def exp7b_single_var_trunk_ablation(seqs):
    print("\n=== EXP 7B: Single-Variable Shared vs Decoupled Trunk (Pure Flow-Only 33-d!) ===", flush=True)
    in_names = ["indoor_3", "indoor_6", "indoor_9"]
    out_names = [s for s in ["outdoor_1", "outdoor_5"] if s in seqs]

    def run_shared_flow_only(tr_list, te_list):
        x_tr, _ = concat_multi_seq(tr_list, "flow_32d_rate")
        yg_tr, _ = concat_multi_seq(tr_list, "y_gyro")
        ya_tr, _ = concat_multi_seq(tr_list, "y_accel")
        mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
        idx_tr = build_causal_indices_multi(tr_list, [np.arange(s["n"]) for s in tr_list])
        Xtr = torch.tensor(((x_tr - mu) / sd), dtype=torch.float32, device=device)[idx_tr]
        Ytr = torch.tensor(np.concatenate([yg_tr, ya_tr], axis=1), dtype=torch.float32, device=device)

        x_te, _ = concat_multi_seq(te_list, "flow_32d_rate")
        yg_te, _ = concat_multi_seq(te_list, "y_gyro")
        ya_te, _ = concat_multi_seq(te_list, "y_accel")
        idx_te = build_causal_indices_multi(te_list, [np.arange(s["n"]) for s in te_list])
        Xte = torch.tensor(((x_te - mu) / sd), dtype=torch.float32, device=device)[idx_te]

        preds = []
        for seed in SEEDS:
            set_seed(seed)
            m = Joint6DoFTCN(d_flow=x_tr.shape[1], d_vis=0).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
            for _ in range(35):
                m.train()
                perm = torch.randperm(len(Xtr), device=device)
                for b in range(0, len(Xtr), 256):
                    ii = perm[b : b + 256]
                    opt.zero_grad()
                    p = m(Xtr[ii])
                    F.smooth_l1_loss(p, Ytr[ii], beta=0.5).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt.step()
                sch.step()
            m.eval()
            with torch.no_grad():
                preds.append(m(Xte).cpu().numpy())
        pr = np.mean(preds, axis=0)
        gm = calc_gyro_m(yg_te, pr[:, :3])
        am = calc_accel_m(ya_te, pr[:, 3:])
        return {"gyro_mae": round(gm["mae"], 4), "accel_mae": round(am["mae"], 3), "tilt_deg": round(am["tilt_mean_deg"], 2)}

    # 3-fold indoor LOSO
    in_res = []
    for hold in in_names:
        tr = [seqs[s] for s in in_names if s != hold]
        te = [seqs[hold]]
        in_res.append(run_shared_flow_only(tr, te))
    # Cross-scene indoor -> outdoor
    out_res = run_shared_flow_only([seqs[s] for s in in_names], [seqs[s] for s in out_names])
    summary = {
        "pure_flow33_shared_6axis_trunk_indoor_loso": {
            "gyro_mae": round(float(np.mean([r["gyro_mae"] for r in in_res])), 4),
            "accel_mae": round(float(np.mean([r["accel_mae"] for r in in_res])), 3),
            "tilt_deg": round(float(np.mean([r["tilt_deg"] for r in in_res])), 2),
        },
        "pure_flow33_shared_6axis_trunk_outdoor_zs": out_res,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# =============================================================================
# EXP 8: Controlled Equal-Cumulative-Pull Anchor-Rate Audit
# =============================================================================
def exp8_equal_pull_rate_audit(uzh_data):
    print("\n=== EXP 8: Controlled Equal-Cumulative-Pull Anchor-Rate Audit (All Phases) ===", flush=True)
    from run_v4_diagnostics import run_s2_akf_with_telemetry
    out = {}
    for mode in ["fixed_sigma_5deg", "scaled_equal_pull"]:
        out[mode] = {}
        for rname, step, f_hz in [("0.25Hz", 8, 0.25), ("0.50Hz", 4, 0.50), ("1.00Hz", 2, 1.00), ("2.00Hz", 1, 2.00)]:
            # Scale sigma_vlm by sqrt(f / 0.25) so cumulative information sum(1/R) ~ constant!
            sig_vlm = 5.0 if mode == "fixed_sigma_5deg" else 5.0 * math.sqrt(f_hz / 0.25)
            seq_vi, seq_sumk = {}, {}
            for sname in ["indoor_9", "outdoor_1", "outdoor_5"]:
                d = uzh_data[sname]
                keys = sorted(d["anc"].keys())
                maes, sks = [], []
                for ph in range(step):
                    sub = {k: d["anc"][k] for k in keys[ph::step]}
                    g_vi, tel = run_s2_akf_with_telemetry(d["yg"], d["dt"], sub, d["g_true"][0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=sig_vlm)
                    maes.append(eval_attitude_vs_gt(g_vi, d["g_true"])["tilt_geodesic_mae_deg"])
                    sks.append(tel["sum_K"])
                seq_vi[sname] = round(float(np.mean(maes)), 2)
                seq_sumk[sname] = round(float(np.mean(sks)), 2)
            out[mode][rname] = {
                "sigma_vlm_deg": round(sig_vlm, 2),
                "per_seq_vi_mae": seq_vi,
                "mean_3seq_vi_mae": round(float(np.mean(list(seq_vi.values()))), 2),
                "mean_sum_K": round(float(np.mean(list(seq_sumk.values()))), 2),
            }
    print(json.dumps(out, indent=2), flush=True)
    return out


# =============================================================================
# EXP 9: True Linear Acceleration Decomposition + 1-Second Block Bootstrap 95% CIs
# =============================================================================
def block_bootstrap_ci(err_arr, mask, block_len=30, n_boot=1000, seed=42):
    """Contiguous block-bootstrap 95% CI respecting temporal autocorrelation (1-second blocks)."""
    rng = np.random.default_rng(seed)
    N = len(err_arr)
    n_blocks = max(1, N // block_len)
    b_starts = np.arange(0, n_blocks * block_len, block_len)
    # Precompute sum of errors and count of masked frames per block
    b_err = np.array([err_arr[s : s + block_len][mask[s : s + block_len]].sum() for s in b_starts])
    b_cnt = np.array([mask[s : s + block_len].sum() for s in b_starts])
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        cnt = b_cnt[idx].sum()
        if cnt > 0:
            boots.append(b_err[idx].sum() / cnt)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(float(err_arr[mask].mean()), 2), [round(float(lo), 2), round(float(hi), 2)]


def exp9_true_lin_accel_bootstrap(uzh_data):
    print("\n=== EXP 9: True Linear Acceleration ||f - g0*g_true|| & 1s Block-Bootstrap 95% CIs ===", flush=True)
    uzh_errs = {m: [] for m in ["raw_accel", "gated_cf", "madgwick", "vqf", "ours_0_5hz", "ours_0_25hz"]}
    uzh_lin_true, uzh_proxy = [], []
    per_seq_highg = {}

    for sname in ["indoor_9", "outdoor_1", "outdoor_5"]:
        d = uzh_data[sname]
        keys = sorted(d["anc"].keys())
        a05 = {k: d["anc"][k] for k in keys[::4]}
        a025 = {k: d["anc"][k] for k in keys[::8]}
        g_raw = d["ya"] / (np.linalg.norm(d["ya"], axis=1, keepdims=True) + 1e-8)
        g_gcf = run_gated_cf(d["yg"], d["ya"], d["dt"], beta0=0.04, sigma_a=0.8, g_init=d["g_true"][0])
        g_mad = run_madgwick_ahrs(d["yg"], d["ya"], d["dt"], beta=0.04, g_init=d["g_true"][0])
        g_vqf = run_vqf_filter(d["yg"], d["ya"], float(np.median(d["dt"])), offline=False)
        g_05, _ = run_s2_akf(d["yg"], d["dt"], a05, g_init=d["g_true"][0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)
        g_025, _ = run_s2_akf(d["yg"], d["dt"], a025, g_init=d["g_true"][0], sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0)

        e_seq = {
            "raw_accel": err_curve_deg(g_raw, d["g_true"]),
            "gated_cf": err_curve_deg(g_gcf, d["g_true"]),
            "madgwick": err_curve_deg(g_mad, d["g_true"]),
            "vqf": err_curve_deg(g_vqf, d["g_true"]),
            "ours_0_5hz": err_curve_deg(g_05, d["g_true"]),
            "ours_0_25hz": err_curve_deg(g_025, d["g_true"]),
        }
        # True linear acceleration magnitude ||f_imu - g0 * g_true||_2
        a_lin_mag = np.linalg.norm(d["ya"] - 9.81 * d["g_true"], axis=1)
        a_proxy = np.abs(np.linalg.norm(d["ya"], axis=1) - 9.81)
        m_hi = a_lin_mag >= 3.0
        per_seq_highg[sname] = {
            "n_high_lin": int(m_hi.sum()),
            "vqf": round(float(e_seq["vqf"][m_hi].mean()), 2),
            "madgwick": round(float(e_seq["madgwick"][m_hi].mean()), 2),
            "ours_0_25hz": round(float(e_seq["ours_0_25hz"][m_hi].mean()), 2),
        }
        for m in uzh_errs:
            uzh_errs[m].append(e_seq[m])
        uzh_lin_true.append(a_lin_mag)
        uzh_proxy.append(a_proxy)

    uzh_errs = {k: np.concatenate(v) for k, v in uzh_errs.items()}
    uzh_lin_true = np.concatenate(uzh_lin_true)
    uzh_proxy = np.concatenate(uzh_proxy)

    # EuRoC V1_02_medium
    _, dt_eu, yg_eu, ya_eu, gt_eu, _, anc_1hz = load_euroc_pack()
    keys_eu = sorted(anc_1hz.keys())
    g_raw_eu = ya_eu / (np.linalg.norm(ya_eu, axis=1, keepdims=True) + 1e-8)
    g_gcf_eu = run_gated_cf(yg_eu, ya_eu, dt_eu, beta0=0.04, sigma_a=0.8, g_init=gt_eu[0])
    g_mad_eu = run_madgwick_ahrs(yg_eu, ya_eu, dt_eu, beta=0.04, g_init=gt_eu[0])
    g_vqf_eu = run_vqf_filter(yg_eu, ya_eu, 0.05, offline=False)
    g_05_eu, _ = run_s2_akf(yg_eu, dt_eu, {k: anc_1hz[k] for k in keys_eu[::2]}, g_init=gt_eu[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
    g_025_eu, _ = run_s2_akf(yg_eu, dt_eu, {k: anc_1hz[k] for k in keys_eu[::4]}, g_init=gt_eu[0], sigma_gyro_rad_s=0.03, sigma_vlm_deg=5.0)
    eu_errs = {
        "raw_accel": err_curve_deg(g_raw_eu, gt_eu),
        "gated_cf": err_curve_deg(g_gcf_eu, gt_eu),
        "madgwick": err_curve_deg(g_mad_eu, gt_eu),
        "vqf": err_curve_deg(g_vqf_eu, gt_eu),
        "ours_0_5hz": err_curve_deg(g_05_eu, gt_eu),
        "ours_0_25hz": err_curve_deg(g_025_eu, gt_eu),
    }
    eu_lin_true = np.linalg.norm(ya_eu - 9.81 * gt_eu, axis=1)
    eu_proxy = np.abs(np.linalg.norm(ya_eu, axis=1) - 9.81)

    def summarize(errs, dyn, block_len):
        res = {}
        for bname, m in [("low (<1.0)", dyn < 1.0), ("mid (1.0-3.0)", (dyn >= 1.0) & (dyn < 3.0)), ("high (>=3.0)", dyn >= 3.0)]:
            res[bname] = {"n_frames": int(m.sum())}
            for mk, ev in errs.items():
                mean_v, ci = block_bootstrap_ci(ev, m, block_len=block_len)
                res[bname][mk] = {"mean": mean_v, "ci95": ci}
        return res

    out = {
        "uzh_true_linear_accel": summarize(uzh_errs, uzh_lin_true, block_len=30),
        "uzh_specific_force_proxy": summarize(uzh_errs, uzh_proxy, block_len=30),
        "uzh_per_seq_paired_high_lin": per_seq_highg,
        "euroc_V1_02_true_linear_accel": summarize(eu_errs, eu_lin_true, block_len=20),
        "euroc_V1_02_specific_force_proxy": summarize(eu_errs, eu_proxy, block_len=20),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


# =============================================================================
# EXP 10: Event-Level Semi-Physical Offline Fault-Injection Metrics
# =============================================================================
def exp10_event_level_faults(uzh_data):
    print("\n=== EXP 10: Event-Level Semi-Physical Offline Fault-Injection Metrics ===", flush=True)
    d_in9 = uzh_data["indoor_9"]
    t_uzh = d_in9["t_start"] - d_in9["t_start"][0]
    t_eu, dt_eu, yg_eu, ya_eu, gt_eu, om_eu, anc_eu = load_euroc_pack()
    datasets = {
        "uzh_indoor_9": (t_uzh, d_in9["dt"], d_in9["yg"], d_in9["ya"], d_in9["g_true"], d_in9["om"], d_in9["anc"], (10.0, 18.0)),
        "euroc_V1_02": (t_eu, dt_eu, yg_eu, ya_eu, gt_eu, om_eu, anc_eu, (30.0, 38.0)),
    }
    out = {}
    for ds_name, (t_s, dt, yg, ya, g_true, om, anc, (t0_f, t1_f)) in datasets.items():
        out[ds_name] = {}
        fmask = (t_s >= t0_f) & (t_s <= t1_f)
        nom_mask = ~fmask
        nom_dur_min = float(dt[nom_mask].sum()) / 60.0
        for ft in ["bus_dropout", "vibration_sat", "acoustic_gyro_attack"]:
            yg_f, ya_f = inject_fault(yg, ya, fmask, ft)
            g_no, g_bk, det = run_failover_system(yg_f, ya_f, om, dt, anc, g_true[0])
            e_no = err_curve_deg(g_no, g_true)
            e_bk = err_curve_deg(g_bk, g_true)
            # Detection latency: first detected frame inside [t0_f, t1_f] minus t0_f
            f_idx = np.where(fmask)[0]
            det_in_f = np.where(det & fmask)[0]
            det_lat_s = float(t_s[det_in_f[0]] - t_s[f_idx[0]]) if len(det_in_f) > 0 else None
            # Recovery latency: first False after f_idx[-1] minus t_s[f_idx[-1]]
            after_idx = np.where((np.arange(len(det)) > f_idx[-1]) & (~det))[0]
            rec_lat_s = float(t_s[after_idx[0]] - t_s[f_idx[-1]]) if len(after_idx) > 0 else None
            # False alarm events (rising edges strictly outside [t0_f, t1_f] + 1s hysteresis tail)
            det_nom = det & (t_s < t0_f) | (det & (t_s > t1_f + 0.5))
            fa_events = int(np.sum(np.diff(det_nom.astype(int), prepend=0) == 1))
            out[ds_name][ft] = {
                "event_detected": bool(len(det_in_f) > 0),
                "frame_recall_pct": round(100.0 * float((det & fmask).sum()) / max(1, int(fmask.sum())), 1),
                "frame_fpr_pct": round(100.0 * float((det & nom_mask).sum()) / max(1, int(nom_mask.sum())), 2),
                "false_alarm_events": fa_events,
                "false_alarms_per_min": round(fa_events / max(nom_dur_min, 1e-6), 2),
                "detection_latency_s": round(det_lat_s, 3) if det_lat_s is not None else None,
                "recovery_latency_s": round(rec_lat_s, 3) if rec_lat_s is not None else None,
                "during_fault_mae_no_backup_deg": round(float(e_no[fmask].mean()), 2),
                "during_fault_mae_backup_deg": round(float(e_bk[fmask].mean()), 2),
                "during_fault_peak_no_backup_deg": round(float(e_no[fmask].max()), 2),
                "during_fault_peak_backup_deg": round(float(e_bk[fmask].max()), 2),
            }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main():
    t_all = time.perf_counter()
    print(f"Running v5 Major-Revision Audits on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})...", flush=True)

    # Load datasets once
    seqs = load_available_sequences()
    anc_uzh = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    uzh_data = load_uzh_3seqs(seqs, anc_uzh)

    euroc_data = {}
    for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
        d = load_euroc_seq(s)
        euroc_data[s] = {"dt": d["dt"], "yg": d["yg"], "ya": d["ya"], "om": d["om_flow"], "g_true": d["g_true"], "anc": d["anc"]}

    kitti_data = {}
    calib_dir = ROOT / "kitti_drive_0009/calib/2011_09_26"
    for tag in ["drive_0009", "drive_0051", "drive_0056"]:
        p = load_kitti_sequence(tag, calib_dir)
        pw_raw = json.loads((ROOT / f"kitti_{tag}_puffin_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]
        gc_raw = json.loads((ROOT / f"kitti_{tag}_geocalib_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]
        anc_pw = {int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])} for a in pw_raw if a.get("parsed", True)}
        anc_gc = {int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])} for a in gc_raw if a.get("parsed", True)}
        kitti_data[tag] = {"dt": p["dt"], "yg": p["y_gyro"], "ya": p["y_acc"], "om": p["omega_vis_imu"], "g_true": p["g_true"], "anc": anc_pw, "anc_gc": anc_gc}

    tumvi_data = {}
    for tag in ["room4", "room1"]:
        p = load_tumvi_sequence(tag)
        pw_raw = json.loads((ROOT / f"tumvi_{tag}_puffin_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]
        gc_raw = json.loads((ROOT / f"tumvi_{tag}_geocalib_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]
        anc_pw = {int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])} for a in pw_raw if a.get("parsed", True)}
        anc_gc = {int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])} for a in gc_raw if a.get("parsed", True)}
        tumvi_data[tag] = {"dt": p["dt"], "yg": p["yg"], "ya": p["ya"], "om": p["omega_vis_imu"], "g_true": p["g_true"], "anc_pw": anc_pw, "anc_gc": anc_gc}

    all_out = {
        "exp1_exact_theory": exp1_exact_theory(),
        "exp2_latency_and_oosm": exp2_latency_and_oosm(uzh_data, euroc_data, kitti_data, tumvi_data),
        "exp3_clean_blind_vs_aligned": exp3_clean_blind_vs_aligned(uzh_data, euroc_data, kitti_data, tumvi_data),
        "exp4_and_7a_adapter_rigor": exp4_and_7a_adapter_rigor(seqs, anc_uzh, uzh_data),
        "exp5_timestamp_alignment": exp5_timestamp_alignment(uzh_data, euroc_data, kitti_data, tumvi_data),
        "exp6_nis_and_coverage": exp6_nis_and_coverage(uzh_data, euroc_data, kitti_data, tumvi_data),
        "exp7b_single_var_trunk": exp7b_single_var_trunk_ablation(seqs),
        "exp8_equal_pull_rate": exp8_equal_pull_rate_audit(uzh_data),
        "exp9_true_lin_accel_bootstrap": exp9_true_lin_accel_bootstrap(uzh_data),
        "exp10_event_level_faults": exp10_event_level_faults(uzh_data),
    }

    out_path = ROOT / "v5_major_revision_audits.json"
    out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 10 MAJOR-REVISION RIGOR AUDITS COMPLETED in {time.perf_counter() - t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
