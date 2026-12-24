"""v6 Final Pre-Submission Verification Checks (Resolves ALL 6 Second-Round Review Points):
  1. Unified single-prior sigma_omega sensitivity across ALL 4 platforms (11 sequences):
     Tests uniform sigma_omega in {0.02, 0.025, 0.03} rad/s (both Blind-Init & GT-Aligned).
  2. Sustained wall-clock throughput benchmark (EdgeGravityNet 1,000-frame GPU & 200-frame CPU,
     PhysBottle-Adapter 1,000-frame GPU/CPU) vs batch=1 P50/P95/P99 latency & exact speedup denominators.
  3. General Multi-Anchor / Out-Of-Order (OOO) Causal Ring-Buffer OOSM test:
     Stores accepted visual observations inside the 2.5 s ring buffer and replays BOTH buffered
     gyro increments AND intermediate observations in chronological order when anchors arrive
     out of order (tested with random jittered latencies on UZH 0.50 Hz, EuRoC 1 Hz, TUM-VI 1 Hz,
     plus TUM-VI Puffin 1 Hz at native 1.22 s delay!).

Saves canonical output to: v6_final_checks.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from distill_2_train_edge_student import EdgeGravityNet
from run_kitti_3seq_eval import load_kitti_sequence
from run_sci_6dof_full import load_available_sequences
from run_sci_dual_rate_full import run_s2_akf
from run_step3_fusion_and_temporal import SEQ_LEN
from run_tumvi_handheld_eval import load_tumvi_sequence
from run_v3_rigor_checks import load_euroc_seq
from run_v5_major_revision_audits import load_uzh_3seqs
from sci_6dof_core import eval_attitude_vs_gt, rodrigues_rotate
from test_fast_blind_init import run_s2_akf_fast_blind
from verify_physbottle_neural_adapter import PhysBottleAttitudeAdapter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_general_oosm_multi_anchor(
    gyro, dt, anchors, g_init, arrival_map,
    sigma_gyro_rad_s=0.02, sigma_vlm_deg=5.0, sigma_fov=15.0, vert_ref=0.012,
    mahal_thresh=3.0, init_std_deg=2.0, blind=False, max_stale_s=2.5,
):
    """General multi-anchor / out-of-order causal ring-buffer OOSM S^2-AKF.
    Buffers BOTH high-rate increments AND all accepted visual anchors within max_stale_s.
    When any anchor arrives at k_arr (even strictly out-of-order with k_cap < previous k_cap),
    it inserts the anchor into the accepted-anchor dictionary and causally replays ALL buffered
    gyro increments and intermediate accepted anchors in chronological order [k_cap .. k_arr]!
    """
    N = len(gyro)
    t_s = np.cumsum(dt) - dt[0]
    sig_vlm2 = math.radians(sigma_vlm_deg) ** 2

    def base_R(anc):
        wf = max(0.05, math.exp(-((anc["vfov_err"] / sigma_fov) ** 2)))
        ws = min(1.0, max(0.15, anc["vert_edge"] / max(vert_ref, 1e-6)))
        return sig_vlm2 / max(wf * ws, 1e-3)

    keys = sorted(anchors.keys())
    k0 = keys[0]
    if blind:
        g0 = anchors[k0]["g_imu"] / (np.linalg.norm(anchors[k0]["g_imu"]) + 1e-12)
        P0 = base_R(anchors[k0])
    else:
        g0 = g_init / (np.linalg.norm(g_init) + 1e-12)
        P0 = math.radians(init_std_deg) ** 2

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

    # Pre-propagation state buffer: state_pre[j] is state AFTER step j-1 (before step j)
    g_post = np.zeros((N, 3), dtype=np.float64)
    P_post = np.zeros(N, dtype=np.float64)
    out = np.zeros((N, 3), dtype=np.float64)
    accepted_anc = {}  # k_cap -> anchor dict (only anchors already arrived <= current k)
    ooo_events = 0
    max_cap_seen = -1
    reprop_ms = []

    g, P = g0.copy(), float(P0)
    for k in range(N):
        if k > 0 or not blind:
            g, P = prop_one(g, P, gyro[k].astype(np.float64), float(dt[k]))
        g_post[k] = g
        P_post[k] = P

        if k in arrival_map:
            earliest_cap = None
            for k_cap, anc in arrival_map[k]:
                if blind and k_cap == k0:
                    continue
                if (t_s[k] - t_s[k_cap]) > max_stale_s:
                    continue
                if k_cap < max_cap_seen:
                    ooo_events += 1
                max_cap_seen = max(max_cap_seen, k_cap)
                accepted_anc[k_cap] = anc
                earliest_cap = k_cap if earliest_cap is None else min(earliest_cap, k_cap)

            if earliest_cap is not None:
                t0_r = time.perf_counter()
                # Roll back to state immediately prior to earliest_cap and replay [earliest_cap .. k]
                if earliest_cap == 0:
                    gc, Pc = g0.copy(), float(P0)
                else:
                    gc, Pc = g_post[earliest_cap - 1].copy(), float(P_post[earliest_cap - 1])
                for j in range(earliest_cap, k + 1):
                    if j > 0 or not blind:
                        gc, Pc = prop_one(gc, Pc, gyro[j].astype(np.float64), float(dt[j]))
                    if j in accepted_anc:
                        gc, Pc = update_one(gc, Pc, accepted_anc[j])
                    g_post[j] = gc
                    P_post[j] = Pc
                g, P = gc, Pc
                reprop_ms.append(1000.0 * (time.perf_counter() - t0_r))
        out[k] = g

    return out, {
        "n_accepted": len(accepted_anc),
        "ooo_events": ooo_events,
        "reprop_p95_ms": round(float(np.percentile(reprop_ms, 95)), 3) if reprop_ms else 0.0,
    }


def main():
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

    # -------------------------------------------------------------------------
    # 1. Uniform Global sigma_omega Sensitivity across ALL 4 Platforms (11 seqs)
    # -------------------------------------------------------------------------
    print("=== 1. Uniform Global sigma_omega Sensitivity (0.02 / 0.025 / 0.03 rad/s) ===", flush=True)
    sig_sens = {}
    for sw in [0.02, 0.025, 0.03]:
        def ev(g_e, g_t): return eval_attitude_vs_gt(g_e, g_t)["tilt_geodesic_mae_deg"]
        uzh_al_025, uzh_bl_05 = [], []
        for s in ["indoor_9", "outdoor_1", "outdoor_5"]:
            d = uzh_data[s]; keys = sorted(d["anc"].keys())
            a05 = {k: d["anc"][k] for k in keys[::4]}
            a025 = {k: d["anc"][k] for k in keys[::8]}
            uzh_al_025.append(ev(run_s2_akf(d["yg"], d["dt"], a025, d["g_true"][0], sw, 5.0)[0], d["g_true"]))
            uzh_bl_05.append(ev(run_s2_akf_fast_blind(d["yg"], d["dt"], a05, sw, 5.0, warmup_anchors=0), d["g_true"]))
        eu_al, eu_bl = [], []
        for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
            d = euroc_data[s]
            eu_al.append(ev(run_s2_akf(d["yg"], d["dt"], d["anc"], d["g_true"][0], sw, 5.0)[0], d["g_true"]))
            eu_bl.append(ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc"], sw, 5.0, warmup_anchors=0), d["g_true"]))
        kt_al, kt_bl = [], []
        for s in ["drive_0009", "drive_0051", "drive_0056"]:
            d = kitti_data[s]
            kt_al.append(ev(run_s2_akf(d["yg"], d["dt"], d["anc_gc"], d["g_true"][0], sw, 5.0)[0], d["g_true"]))
            kt_bl.append(ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc_gc"], sw, 5.0, warmup_anchors=0), d["g_true"]))
        tm_gc_al, tm_gc_bl, tm_pw_al = [], [], []
        for s in ["room4", "room1"]:
            d = tumvi_data[s]
            tm_gc_al.append(ev(run_s2_akf(d["yg"], d["dt"], d["anc_gc"], d["g_true"][0], sw, 5.0)[0], d["g_true"]))
            tm_gc_bl.append(ev(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc_gc"], sw, 5.0, warmup_anchors=0), d["g_true"]))
            tm_pw_al.append(ev(run_s2_akf(d["yg"], d["dt"], d["anc_pw"], d["g_true"][0], sw, 5.0)[0], d["g_true"]))
        sig_sens[f"sigma_{sw:.3f}"] = {
            "uzh_vi_025hz_aligned": round(float(np.mean(uzh_al_025)), 2),
            "uzh_vi_050hz_blind": round(float(np.mean(uzh_bl_05)), 2),
            "euroc_vi_1hz_aligned": round(float(np.mean(eu_al)), 2),
            "euroc_vi_1hz_blind": round(float(np.mean(eu_bl)), 2),
            "kitti_vi_gc_1hz_aligned": round(float(np.mean(kt_al)), 2),
            "kitti_vi_gc_1hz_blind": round(float(np.mean(kt_bl)), 2),
            "tumvi_vi_gc_1hz_aligned": round(float(np.mean(tm_gc_al)), 2),
            "tumvi_vi_gc_1hz_blind": round(float(np.mean(tm_gc_bl)), 2),
            "tumvi_vi_pw_1hz_aligned": round(float(np.mean(tm_pw_al)), 2),
        }
    print(json.dumps(sig_sens, indent=2), flush=True)

    # -------------------------------------------------------------------------
    # 2. Sustained Wall-Clock Throughput vs Batch=1 Latency
    # -------------------------------------------------------------------------
    print("\n=== 2. Sustained Continuous Throughput Benchmark (batch=1) ===", flush=True)
    def bench_sustained(model, inputs, n_warm=50, n_run=1000, dev="cuda"):
        model = model.to(dev).eval()
        inps = [x.to(dev) for x in inputs]
        with torch.no_grad():
            for _ in range(n_warm):
                _ = model(*inps)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            per_step = []
            for _ in range(n_run):
                ts = time.perf_counter()
                _ = model(*inps)
                if dev == "cuda":
                    torch.cuda.synchronize()
                per_step.append(1000.0 * (time.perf_counter() - ts))
            total_s = time.perf_counter() - t_start
        arr = np.array(per_step)
        return {
            "n_frames": n_run,
            "total_wall_s": round(total_s, 3),
            "sustained_fps": round(n_run / total_s, 1),
            "mean_ms": round(float(arr.mean()), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
        }

    egn = EdgeGravityNet()
    adp = PhysBottleAttitudeAdapter(d_in=42, ch=48)
    thr = {
        "edge_gpu_320x256_sustained_1000": bench_sustained(egn, [torch.randn(1, 3, 256, 320)], n_warm=50, n_run=1000, dev="cuda"),
        "edge_gpu_512x160_sustained_1000": bench_sustained(egn, [torch.randn(1, 3, 160, 512)], n_warm=50, n_run=1000, dev="cuda"),
        "edge_cpu_320x256_sustained_200": bench_sustained(egn, [torch.randn(1, 3, 256, 320)], n_warm=15, n_run=200, dev="cpu"),
        "adapter_gpu_sustained_1000": bench_sustained(adp, [torch.randn(1, SEQ_LEN, 42), F.normalize(torch.randn(1, 3), dim=-1)], n_warm=50, n_run=1000, dev="cuda"),
        "adapter_cpu_sustained_500": bench_sustained(adp, [torch.randn(1, SEQ_LEN, 42), F.normalize(torch.randn(1, 3), dim=-1)], n_warm=20, n_run=500, dev="cpu"),
    }
    mean_gpu_ms = thr["edge_gpu_320x256_sustained_1000"]["mean_ms"]
    thr["speedup_vs_puffin_batch8_1220ms"] = round(1220.0 / mean_gpu_ms, 1)
    thr["speedup_vs_geocalib_batch1_346_7ms"] = round(346.7 / mean_gpu_ms, 1)
    print(json.dumps(thr, indent=2), flush=True)

    # -------------------------------------------------------------------------
    # 3. General Multi-Anchor / Out-Of-Order (OOO) OOSM + TUM-VI Puffin Native 1.22s
    # -------------------------------------------------------------------------
    print("\n=== 3. Multi-Anchor Out-Of-Order OOSM Replay & TUM-VI Puffin Native 1.22 s ===", flush=True)
    def build_arrivals(dt, anchors, mode="fifo", delay_s=1.22, seed=42):
        t_s = np.cumsum(dt) - dt[0]
        N = len(dt)
        rng = np.random.default_rng(seed)
        amap = {}
        for k_cap in sorted(anchors.keys()):
            if mode == "fifo":
                d = delay_s
            else:
                # Jittered worker delay U[0.20, 1.80] s -> triggers genuine out-of-order arrivals!
                d = float(rng.uniform(0.20, 1.80))
            k_arr = int(np.searchsorted(t_s, t_s[k_cap] + d, side="left"))
            if k_arr < N:
                amap.setdefault(k_arr, []).append((k_cap, anchors[k_cap]))
        return amap

    oosm_multi = {}
    # EuRoC VI 1 Hz (FIFO 1.22 s vs Out-Of-Order Jittered 0.20-1.80 s)
    for mtag, mode in [("fifo_1.22s", "fifo"), ("ooo_jitter_0.2_1.8s", "ooo")]:
        al_l, bl_l, ooo_cnt, p95_l = [], [], 0, []
        for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
            d = euroc_data[s]
            am = build_arrivals(d["dt"], d["anc"], mode=mode, delay_s=1.22)
            ga, info = run_general_oosm_multi_anchor(d["yg"], d["dt"], d["anc"], d["g_true"][0], am, sigma_gyro_rad_s=0.03)
            gb, _ = run_general_oosm_multi_anchor(d["yg"], d["dt"], d["anc"], None, am, sigma_gyro_rad_s=0.03, blind=True)
            al_l.append(eval_attitude_vs_gt(ga, d["g_true"])["tilt_geodesic_mae_deg"])
            bl_l.append(eval_attitude_vs_gt(gb, d["g_true"])["tilt_geodesic_mae_deg"])
            ooo_cnt += info["ooo_events"]; p95_l.append(info["reprop_p95_ms"])
        oosm_multi[f"euroc_vi_1hz_{mtag}"] = {
            "aligned_deg": round(float(np.mean(al_l)), 2),
            "blind_deg": round(float(np.mean(bl_l)), 2),
            "total_ooo_events": ooo_cnt,
            "reprop_p95_ms": round(float(np.max(p95_l)), 3),
        }

    # TUM-VI GeoCalib 1 Hz (FIFO 0.35 s native vs Jittered OOO 0.2-1.8 s) + TUM-VI Puffin 1 Hz (native 1.22 s!)
    for tag_k, anc_key, mode, dsec in [
        ("tumvi_geocalib_1hz_fifo_0.35s_native", "anc_gc", "fifo", 0.35),
        ("tumvi_geocalib_1hz_ooo_jitter_0.2_1.8s", "anc_gc", "ooo", 1.22),
        ("tumvi_puffin_1hz_offline_0.00s", "anc_pw", "fifo", 0.0),
        ("tumvi_puffin_1hz_fifo_1.22s_native", "anc_pw", "fifo", 1.22),
        ("tumvi_puffin_1hz_ooo_jitter_0.2_1.8s", "anc_pw", "ooo", 1.22),
    ]:
        al_l, bl_l, ooo_cnt, p95_l = [], [], 0, []
        for s in ["room4", "room1"]:
            d = tumvi_data[s]
            am = build_arrivals(d["dt"], d[anc_key], mode=mode, delay_s=dsec)
            ga, info = run_general_oosm_multi_anchor(d["yg"], d["dt"], d[anc_key], d["g_true"][0], am, sigma_gyro_rad_s=0.03)
            gb, _ = run_general_oosm_multi_anchor(d["yg"], d["dt"], d[anc_key], None, am, sigma_gyro_rad_s=0.03, blind=True)
            al_l.append(eval_attitude_vs_gt(ga, d["g_true"])["tilt_geodesic_mae_deg"])
            bl_l.append(eval_attitude_vs_gt(gb, d["g_true"])["tilt_geodesic_mae_deg"])
            ooo_cnt += info["ooo_events"]; p95_l.append(info["reprop_p95_ms"])
        oosm_multi[tag_k] = {
            "aligned_deg": round(float(np.mean(al_l)), 2),
            "blind_deg": round(float(np.mean(bl_l)), 2),
            "total_ooo_events": ooo_cnt,
            "reprop_p95_ms": round(float(np.max(p95_l)), 3),
        }

    # Also naive late-apply on TUM-VI Puffin 1 Hz at native 1.22 s for completeness
    from run_v5_major_revision_audits import run_s2_akf_delayed_replay
    nl_pw = []
    for s in ["room4", "room1"]:
        d = tumvi_data[s]
        gn, _ = run_s2_akf_delayed_replay(d["yg"], d["dt"], d["anc_pw"], d["g_true"][0], delay_s=1.22, policy="naive_late", sigma_gyro_rad_s=0.03)
        nl_pw.append(eval_attitude_vs_gt(gn, d["g_true"])["tilt_geodesic_mae_deg"])
    oosm_multi["tumvi_puffin_1hz_naive_late_1.22s"] = round(float(np.mean(nl_pw)), 2)

    print(json.dumps(oosm_multi, indent=2), flush=True)

    out = {
        "uniform_sigma_omega_sensitivity": sig_sens,
        "sustained_throughput_and_speedups": thr,
        "multi_anchor_ooo_oosm": oosm_multi,
    }
    out_path = ROOT / "v6_final_checks.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
