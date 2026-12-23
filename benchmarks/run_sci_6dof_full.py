"""SCI-Grade 6-DoF Physics-Decoupled Virtual IMU Benchmark & Downstream Attitude/Outage Evaluation.

Automatically discovers all prepared UZH-FPV sequences (indoor + outdoor) and runs:
1. Multi-sequence Indoor Leave-One-Sequence-Out (LOSO) cross-validation.
2. Cross-Scene Zero-Shot Generalization: Train on all Indoor -> Test on Outdoor sequence(s)
   (and reverse / all-sequence LOSO if multiple outdoor sequences exist).
3. Ablations comparing:
   - Constant baseline
   - Pure 32-d Spatial Optical Flow (MLP & TCN)
   - Pure Puffin-Base (spatial_delta for gyro, spatial_pair for accel)
   - Coupled Joint 6-DoF TCN (Flow + Puffin)
   - Decoupled 6-DoF (Euclidean SmoothL1 loss)
   - Proposed `PhysDualStream-6DoF` (Decoupled Flow Gyro + Flow/Puffin Physics Direction+Magnitude Loss)
4. Downstream S^2 Complementary Attitude Tracking (Full-flight + 5s & 10s IMU Blackout Recovery).
5. Publication-ready figures (`fig6_sci_multiseq_6dof_ablation.png`, `fig7_sci_downstream_attitude_outage.png`).
"""
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from run_step3_fusion_and_temporal import (
    SEQ_LEN,
    SingleMLP,
    TemporalTCN,
    TwoBranchFusionMLP,
    make_causal_index_matrix,
    set_seed,
)
from sci_6dof_core import (
    Joint6DoFTCN,
    PhysAccelMLP,
    PhysAccelTCN,
    PhysicsAccelLoss,
    eval_attitude_vs_gt,
    eval_imu_outage_windows,
    gravity_to_roll_pitch_deg,
    run_complementary_attitude_filter,
)

ROOT = Path(__file__).parent
device = torch.device("cuda")
SEEDS = [20261216, 42, 123]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Candidate sequence registry: (short_name, domain, npz_file, imu_csv_rel, puffin_g, puffin_s, timeshift_s)
SEQ_CANDIDATES = [
    (
        "indoor_3", "indoor",
        "canonical_split_indoor_forward_3.npz", "processed/imu.csv",
        "puffin_base_frame_features.npy", "puffin_base_spatial_frame_features.npy",
        0.016684572091862235,
    ),
    (
        "indoor_6", "indoor",
        "canonical_seq2_indoor_forward_6.npz", "processed_seq6/imu.csv",
        "seq6_puffin_base_frame_features.npy", "seq6_puffin_base_spatial_frame_features.npy",
        0.016684572091862235,
    ),
    (
        "indoor_9", "indoor",
        "canonical_indoor_forward_9.npz", "processed_indoor_9/imu.csv",
        "indoor_9_puffin_base_frame_features.npy", "indoor_9_puffin_base_spatial_frame_features.npy",
        0.016684572091862235,
    ),
    (
        "outdoor_1", "outdoor",
        "canonical_outdoor_forward_1.npz", "processed_outdoor_1/imu.csv",
        "outdoor_1_puffin_base_frame_features.npy", "outdoor_1_puffin_base_spatial_frame_features.npy",
        None,  # read from npz timeshift_cam_imu_s
    ),
    (
        "outdoor_3", "outdoor",
        "canonical_outdoor_forward_3.npz", "processed_outdoor_3/imu.csv",
        "outdoor_3_puffin_base_frame_features.npy", "outdoor_3_puffin_base_spatial_frame_features.npy",
        None,
    ),
    (
        "outdoor_5", "outdoor",
        "canonical_outdoor_forward_5.npz", "processed_outdoor_5/imu.csv",
        "outdoor_5_puffin_base_frame_features.npy", "outdoor_5_puffin_base_spatial_frame_features.npy",
        None,
    ),
]


def aggregate_6axis(imu_csv: Path, t_start: np.ndarray, t_end: np.ndarray, shift_s: float):
    with imu_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    imu_t = np.array([float(r["timestamp_s"]) for r in rows], dtype=np.float64) + shift_s
    gyro = np.array([[float(r[k]) for k in ("gyro_x", "gyro_y", "gyro_z")] for r in rows], dtype=np.float32)
    accel = np.array([[float(r[k]) for k in ("accel_x", "accel_y", "accel_z")] for r in rows], dtype=np.float32)
    n = len(t_start)
    yg = np.zeros((n, 3), dtype=np.float32)
    ya = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        l, r = np.searchsorted(imu_t, [t_start[i], t_end[i]])
        if r > l:
            yg[i] = gyro[l:r].mean(axis=0)
            ya[i] = accel[l:r].mean(axis=0)
    return yg, ya


def load_available_sequences():
    loaded = {}
    for name, domain, npz_f, imu_f, pg_f, ps_f, default_shift in SEQ_CANDIDATES:
        p_npz = ROOT / npz_f
        p_ps = ROOT / ps_f
        if not (p_npz.exists() and p_ps.exists()):
            continue
        d = np.load(p_npz)
        t0, t1 = d["t_start_s"], d["t_end_s"]
        dt = d["dt_s"].astype(np.float32)
        n = len(t0)
        if default_shift is not None:
            shift_s = default_shift
        elif "applied_shift_s" in d:
            shift_s = float(d["applied_shift_s"])
        elif "timeshift_cam_imu_s" in d:
            shift_s = -float(d["timeshift_cam_imu_s"])
        else:
            shift_s = 0.016684572091862235

        if "y_accel_cal" in d and "y_cal" in d:
            yg = d["y_cal"].astype(np.float32)
            ya = d["y_accel_cal"].astype(np.float32)
        else:
            yg, ya = aggregate_6axis(ROOT / imu_f, t0, t1, shift_s)

        ps = np.load(p_ps).astype(np.float32)
        f32r = np.concatenate([d["flow_32d_grid2x2_rate"], dt[:, None]], axis=1).astype(np.float32)
        psd = (ps[1 : n + 1] - ps[:n]).astype(np.float32)
        psm = (0.5 * (ps[:n] + ps[1 : n + 1])).astype(np.float32)
        psp = np.concatenate([psd, psm], axis=1).astype(np.float32)

        loaded[name] = {
            "name": name,
            "domain": domain,
            "n": n,
            "shift_s": shift_s,
            "t_start": t0,
            "dt": dt,
            "y_gyro": yg,
            "y_accel": ya,
            "flow_32d_rate": f32r,
            "p_sd": psd,
            "p_sm": psm,
            "p_sp": psp,
        }
        print(
            f"[Loaded] {name:10s} ({domain:7s}): n={n:4d}, shift={shift_s*1000:+.2f}ms, "
            f"|gyro|={np.linalg.norm(yg,axis=1).mean():.3f} rad/s, |accel|={np.linalg.norm(ya,axis=1).mean():.2f} m/s^2",
            flush=True,
        )
    return loaded


def calc_gyro_m(yt, yp):
    diff = yp - yt
    ae = np.abs(diff)
    return {
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((diff ** 2).mean())),
        "axis_mae": [float(v) for v in ae.mean(axis=0)],
    }


def calc_accel_m(yt, yp):
    diff = yp - yt
    ae = np.abs(diff)
    nt = np.linalg.norm(yt, axis=1, keepdims=True) + 1e-8
    np_ = np.linalg.norm(yp, axis=1, keepdims=True) + 1e-8
    cos = np.clip(np.sum((yt / nt) * (yp / np_), axis=1), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    return {
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((diff ** 2).mean())),
        "axis_mae": [float(v) for v in ae.mean(axis=0)],
        "tilt_mean_deg": float(ang.mean()),
        "tilt_median_deg": float(np.median(ang)),
        "tilt_p90_deg": float(np.percentile(ang, 90)),
    }


def wrap_tcn(d_flow, d_vis):
    m = TemporalTCN(d_flow=d_flow, d_vis=d_vis)
    if d_flow > 0 and d_vis > 0:
        return m
    class W(nn.Module):
        def __init__(self, inner, is_f):
            super().__init__()
            self.inner = inner
            self.is_f = is_f
        def forward(self, x):
            return self.inner(x_flow=x) if self.is_f else self.inner(x_vis=x)
    return W(m, d_flow > 0)


def concat_multi_seq(seq_list, key):
    """Concatenate sequence feature arrays along axis 0, returning array and sequence-local offset ranges."""
    arrs = [s[key] for s in seq_list]
    offsets = []
    cur = 0
    for a in arrs:
        offsets.append((cur, cur + len(a)))
        cur += len(a)
    return np.concatenate(arrs, axis=0), offsets


def build_causal_indices_multi(seq_list, idx_lists, seq_len=SEQ_LEN):
    """Build (total_samples, seq_len) causal index matrix respecting per-sequence start clamping."""
    mats = []
    cur = 0
    for s, idxs in zip(seq_list, idx_lists):
        if len(idxs) > 0:
            offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)[None, :]
            local_mat = np.clip(idxs[:, None].astype(np.int64) + offsets, 0, s["n"] - 1)
            mats.append(local_mat + cur)
        cur += s["n"]
    return torch.from_numpy(np.concatenate(mats, axis=0)).to(device)


def build_flat_indices_multi(seq_list, idx_lists):
    parts = []
    cur = 0
    for s, idxs in zip(seq_list, idx_lists):
        if len(idxs) > 0:
            parts.append(idxs.astype(np.int64) + cur)
        cur += s["n"]
    return torch.from_numpy(np.concatenate(parts, axis=0)).to(device)


def train_standard_head(build_fn, gpu_srcs, tr_idx, va_idx, te_idx, y_tr, y_va, y_te, seeds=SEEDS, batch_size=256, lr=7e-4):
    ymean = y_tr.mean(axis=0)
    ystd = y_tr.std(axis=0)
    ystd[ystd < 1e-5] = 1.0
    yt_tr = torch.from_numpy(((y_tr - ymean) / ystd).astype(np.float32)).to(device)
    ystd_t = torch.from_numpy(ystd).to(device)
    ymean_t = torch.from_numpy(ymean).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    n_tr = len(tr_idx)

    preds = []
    for seed in seeds:
        set_seed(seed)
        net = build_fn().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.03)
        loss_fn = nn.SmoothL1Loss()
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        best_v, best_st, pat = float("inf"), None, 0
        for _ in range(160):
            net.train()
            perm = torch.randperm(n_tr, generator=g, device=device)
            for s0 in range(0, n_tr, batch_size):
                bp = perm[s0 : s0 + batch_size]
                bi = tr_idx[bp]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_fn(net(*[s[bi] for s in gpu_srcs]), yt_tr[bp])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pv = torch.cat([net(*[s[va_idx[i:i+256]] for s in gpu_srcs]).float() for i in range(0, len(va_idx), 256)])
                pv = pv * ystd_t + ymean_t
                vmae = float((y_va_t - pv).abs().mean().item())
            if vmae < best_v:
                best_v, pat = vmae, 0
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                pat += 1
                if pat >= 18:
                    break
        net.load_state_dict(best_st)
        net.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pt = torch.cat([net(*[s[te_idx[i:i+256]] for s in gpu_srcs]).float() for i in range(0, len(te_idx), 256)])
            preds.append((pt * ystd_t + ymean_t).cpu().numpy())
    return preds


def train_physics_accel_head(build_fn, gpu_srcs, tr_idx, va_idx, te_idx, ya_tr, ya_va, ya_te, seeds=SEEDS, batch_size=128, lr=7e-4):
    """Train PhysAccelMLP / PhysAccelTCN with explicit PhysicsAccelLoss (S^2 cosine + mag + vec).
    Early-stopping criterion on val: combined normalized tilt_deg + 0.5*vec_mae (purely on val!).
    """
    ya_tr_t = torch.from_numpy(ya_tr).to(device)
    ya_va_t = torch.from_numpy(ya_va).to(device)
    va_norm = torch.linalg.norm(ya_va_t, dim=-1, keepdim=True).clamp_min(1e-6)
    va_dir = ya_va_t / va_norm
    n_tr = len(tr_idx)

    preds = []
    for seed in seeds:
        set_seed(seed)
        net = build_fn().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.03)
        loss_fn = PhysicsAccelLoss(w_dir=4.0, w_mag=0.25, w_vec=0.5)
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        best_v, best_st, pat = float("inf"), None, 0
        for _ in range(160):
            net.train()
            perm = torch.randperm(n_tr, generator=g, device=device)
            for s0 in range(0, n_tr, batch_size):
                bp = perm[s0 : s0 + batch_size]
                bi = tr_idx[bp]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_hat, m_hat = net(*[s[bi] for s in gpu_srcs])
                    loss = loss_fn(d_hat.float(), m_hat.float(), ya_tr_t[bp])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ds, ms = [], []
                for i in range(0, len(va_idx), 256):
                    dh, mh = net(*[s[va_idx[i:i+256]] for s in gpu_srcs])
                    ds.append(dh.float()); ms.append(mh.float())
                d_all = torch.cat(ds, dim=0)
                m_all = torch.cat(ms, dim=0)
                a_all = d_all * m_all.unsqueeze(-1)
                cos = (d_all * va_dir).sum(dim=-1).clamp(-1.0, 1.0)
                ang_deg = torch.rad2deg(torch.acos(cos)).mean().item()
                vec_mae = (a_all - ya_va_t).abs().mean().item()
                score = ang_deg + 2.0 * vec_mae
            if score < best_v:
                best_v, pat = score, 0
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                pat += 1
                if pat >= 18:
                    break
        net.load_state_dict(best_st)
        net.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ds, ms = [], []
            for i in range(0, len(te_idx), 256):
                dh, mh = net(*[s[te_idx[i:i+256]] for s in gpu_srcs])
                ds.append(dh.float()); ms.append(mh.float())
            a_te = (torch.cat(ds, dim=0) * torch.cat(ms, dim=0).unsqueeze(-1)).cpu().numpy()
        preds.append(a_te)
    return preds


def run_fold(fold_name: str, train_seqs: list, test_seq: dict):
    """Train on 80% of each train_seq, validate on last 20% (with 30-frame purge), test zero-shot on test_seq."""
    gap = 30
    all_seqs = train_seqs + [test_seq]
    tr_lists, va_lists, te_lists = [], [], []
    for s in train_seqs:
        cut = int(0.80 * s["n"])
        tr_lists.append(np.arange(0, cut - gap))
        va_lists.append(np.arange(cut + gap, s["n"]))
        te_lists.append(np.array([], dtype=np.int64))
    tr_lists.append(np.array([], dtype=np.int64))
    va_lists.append(np.array([], dtype=np.int64))
    te_lists.append(np.arange(0, test_seq["n"]))

    tr_1d = build_flat_indices_multi(all_seqs, tr_lists)
    va_1d = build_flat_indices_multi(all_seqs, va_lists)
    te_1d = build_flat_indices_multi(all_seqs, te_lists)
    tr_2d = build_causal_indices_multi(all_seqs, tr_lists, SEQ_LEN)
    va_2d = build_causal_indices_multi(all_seqs, va_lists, SEQ_LEN)
    te_2d = build_causal_indices_multi(all_seqs, te_lists, SEQ_LEN)

    def prep_gpu(key):
        cat, _ = concat_multi_seq(all_seqs, key)
        tr_np = tr_1d.cpu().numpy()
        mean = cat[tr_np].mean(axis=0)
        std = cat[tr_np].std(axis=0)
        std[std < 1e-5] = 1.0
        return torch.from_numpy(((cat - mean) / std).astype(np.float32)).to(device)

    g_f32 = prep_gpu("flow_32d_rate")
    g_psd = prep_gpu("p_sd")
    g_psm = prep_gpu("p_sm")
    g_psp = prep_gpu("p_sp")

    yg_cat, _ = concat_multi_seq(all_seqs, "y_gyro")
    ya_cat, _ = concat_multi_seq(all_seqs, "y_accel")
    tr_np, va_np, te_np = tr_1d.cpu().numpy(), va_1d.cpu().numpy(), te_1d.cpu().numpy()
    yg_tr, yg_va, yg_te = yg_cat[tr_np], yg_cat[va_np], yg_cat[te_np]
    ya_tr, ya_va, ya_te = ya_cat[tr_np], ya_cat[va_np], ya_cat[te_np]
    init_mag = float(np.linalg.norm(ya_tr, axis=1).mean())

    print(
        f"\n================ FOLD: {fold_name} (tr={len(yg_tr)}, va={len(yg_va)}, te={len(yg_te)} [{test_seq['name']}]) ================",
        flush=True,
    )

    # 1. Constant baseline
    pg_const = np.tile(yg_tr.mean(0), (len(yg_te), 1))
    pa_const = np.tile(ya_tr.mean(0), (len(ya_te), 1))

    # 2. Pure Flow32 MLP (Gyro & Accel)
    pg_f32_mlp = np.mean(train_standard_head(lambda: SingleMLP(g_f32.shape[1], 128, 64, 0.1), [g_f32], tr_1d, va_1d, te_1d, yg_tr, yg_va, yg_te), axis=0)
    pa_f32_mlp = np.mean(train_standard_head(lambda: SingleMLP(g_f32.shape[1], 128, 64, 0.1), [g_f32], tr_1d, va_1d, te_1d, ya_tr, ya_va, ya_te), axis=0)

    # 3. Pure Flow32 TCN (Gyro & Accel Euclidean + Accel Physics Loss)
    pg_f32_tcn = np.mean(train_standard_head(lambda: wrap_tcn(g_f32.shape[1], 0), [g_f32], tr_2d, va_2d, te_2d, yg_tr, yg_va, yg_te, batch_size=128), axis=0)
    pa_f32_tcn_euc = np.mean(train_standard_head(lambda: wrap_tcn(g_f32.shape[1], 0), [g_f32], tr_2d, va_2d, te_2d, ya_tr, ya_va, ya_te, batch_size=128), axis=0)
    pa_f32_tcn_phys = np.mean(train_physics_accel_head(lambda: PhysAccelTCN(g_f32.shape[1], 0, init_mag=init_mag), [g_f32], tr_2d, va_2d, te_2d, ya_tr, ya_va, ya_te, batch_size=128), axis=0)

    # 4. Pure Puffin-Base (spatial_delta for Gyro, spatial_pair for Accel Euclidean + Physics Loss)
    pg_puf = np.mean(train_standard_head(lambda: SingleMLP(g_psd.shape[1], 256, 64, 0.25), [g_psd], tr_1d, va_1d, te_1d, yg_tr, yg_va, yg_te), axis=0)
    pa_puf_euc = np.mean(train_standard_head(lambda: SingleMLP(g_psp.shape[1], 256, 64, 0.25), [g_psp], tr_1d, va_1d, te_1d, ya_tr, ya_va, ya_te), axis=0)
    pa_puf_phys = np.mean(train_physics_accel_head(lambda: PhysAccelMLP(0, g_psp.shape[1], init_mag=init_mag), [g_psp], tr_1d, va_1d, te_1d, ya_tr, ya_va, ya_te, batch_size=256), axis=0)

    # 5. Coupled Joint 6-DoF TCN (shared trunk predicts all 6 axes)
    y6_tr = np.concatenate([yg_tr, ya_tr], axis=1)
    y6_va = np.concatenate([yg_va, ya_va], axis=1)
    y6_te = np.concatenate([yg_te, ya_te], axis=1)
    p6_joint = np.mean(train_standard_head(lambda: Joint6DoFTCN(g_f32.shape[1], g_psm.shape[1]), [g_f32, g_psm], tr_2d, va_2d, te_2d, y6_tr, y6_va, y6_te, batch_size=128), axis=0)
    pg_joint, pa_joint = p6_joint[:, :3], p6_joint[:, 3:]

    # 6. Decoupled Fusion Accel TCN: Euclidean Loss vs Proposed Physics Loss
    pa_fus_tcn_euc = np.mean(train_standard_head(lambda: wrap_tcn(g_f32.shape[1], g_psm.shape[1]), [g_f32, g_psm], tr_2d, va_2d, te_2d, ya_tr, ya_va, ya_te, batch_size=128), axis=0)
    pa_fus_mlp_phys = np.mean(train_physics_accel_head(lambda: PhysAccelMLP(g_f32.shape[1], g_psm.shape[1], init_mag=init_mag), [g_f32, g_psm], tr_1d, va_1d, te_1d, ya_tr, ya_va, ya_te, batch_size=256), axis=0)
    pa_fus_tcn_phys = np.mean(train_physics_accel_head(lambda: PhysAccelTCN(g_f32.shape[1], g_psm.shape[1], init_mag=init_mag), [g_f32, g_psm], tr_2d, va_2d, te_2d, ya_tr, ya_va, ya_te, batch_size=128), axis=0)

    systems = {
        "train_mean": (pg_const, pa_const),
        "flow32r_mlp_euc": (pg_f32_mlp, pa_f32_mlp),
        "flow32r_tcn_euc": (pg_f32_tcn, pa_f32_tcn_euc),
        "flow32r_tcn_phys": (pg_f32_tcn, pa_f32_tcn_phys),
        "puffin_only_euc": (pg_puf, pa_puf_euc),
        "puffin_only_phys": (pg_puf, pa_puf_phys),
        "joint_6dof_tcn": (pg_joint, pa_joint),
        "decoupled_euc_tcn": (pg_f32_mlp, pa_fus_tcn_euc),
        "phys_dual_stream_mlp": (pg_f32_mlp, pa_fus_mlp_phys),
        "phys_dual_stream_tcn": (pg_f32_mlp, pa_fus_tcn_phys),
    }

    # Reference ground-truth attitude trajectory via S^2 complementary filter on REAL IMU
    dt = test_seq["dt"]
    t_start = test_seq["t_start"]
    g_gt_traj = run_complementary_attitude_filter(yg_te, ya_te, dt, beta=0.04)

    # Also evaluate "no IMU hold" (frozen attitude during blackout) & "flow gyro open-loop (beta=0)"
    g_zero_hold_5 = eval_imu_outage_windows(yg_te, ya_te, np.zeros_like(yg_te), np.zeros_like(ya_te), dt, t_start, g_gt_traj, outage_sec=5.0, beta_virtual=0.0)
    g_zero_hold_10 = eval_imu_outage_windows(yg_te, ya_te, np.zeros_like(yg_te), np.zeros_like(ya_te), dt, t_start, g_gt_traj, outage_sec=10.0, beta_virtual=0.0)
    g_flow_dr_full = eval_attitude_vs_gt(run_complementary_attitude_filter(pg_f32_mlp, pa_f32_mlp, dt, beta=0.0, g_init=g_gt_traj[0]), g_gt_traj)
    g_flow_dr_5 = eval_imu_outage_windows(yg_te, ya_te, pg_f32_mlp, pa_f32_mlp, dt, t_start, g_gt_traj, outage_sec=5.0, beta_virtual=0.0)
    g_flow_dr_10 = eval_imu_outage_windows(yg_te, ya_te, pg_f32_mlp, pa_f32_mlp, dt, t_start, g_gt_traj, outage_sec=10.0, beta_virtual=0.0)

    out_models = {}
    print(f"{'System':24s} | {'Gyro':>6s} | {'AccMAE':>6s} | {'Tilt°':>6s} | {'FullAtt°':>8s} | {'Out5s°':>7s} | {'Out10s°':>7s}", flush=True)
    print("-" * 82, flush=True)
    for sname, (pg, pa) in systems.items():
        gm = calc_gyro_m(yg_te, pg)
        am = calc_accel_m(ya_te, pa)
        g_est_full = run_complementary_attitude_filter(pg, pa, dt, beta=0.04, g_init=g_gt_traj[0])
        att_full = eval_attitude_vs_gt(g_est_full, g_gt_traj)
        out5 = eval_imu_outage_windows(yg_te, ya_te, pg, pa, dt, t_start, g_gt_traj, outage_sec=5.0, beta_virtual=0.04)
        out10 = eval_imu_outage_windows(yg_te, ya_te, pg, pa, dt, t_start, g_gt_traj, outage_sec=10.0, beta_virtual=0.04)
        out_models[sname] = {
            "gyro": gm,
            "accel": am,
            "attitude_full_flight": att_full,
            "outage_5s": out5,
            "outage_10s": out10,
        }
        print(
            f"{sname:24s} | {gm['mae']:6.4f} | {am['mae']:6.3f} | {am['tilt_mean_deg']:6.2f} | "
            f"{att_full['tilt_geodesic_mae_deg']:8.2f} | {out5['end_tilt_mae_deg']:7.2f} | {out10['end_tilt_mae_deg']:7.2f}",
            flush=True,
        )
    print(
        f"{'no_imu_hold (ref)':24s} | {'---':>6s} | {'---':>6s} | {'---':>6s} | {'---':>8s} | "
        f"{g_zero_hold_5['end_tilt_mae_deg']:7.2f} | {g_zero_hold_10['end_tilt_mae_deg']:7.2f}",
        flush=True,
    )
    print(
        f"{'flow_gyro_only (beta=0)':24s} | {out_models['flow32r_mlp_euc']['gyro']['mae']:6.4f} | {'---':>6s} | {'---':>6s} | "
        f"{g_flow_dr_full['tilt_geodesic_mae_deg']:8.2f} | {g_flow_dr_5['end_tilt_mae_deg']:7.2f} | {g_flow_dr_10['end_tilt_mae_deg']:7.2f}",
        flush=True,
    )

    # Return trajectory snapshot for plotting on the primary held-out fold
    trajs = {
        "t_rel": (t_start - t_start[0]).astype(np.float32),
        "g_gt": g_gt_traj.astype(np.float32),
        "g_flow_dr": run_complementary_attitude_filter(pg_f32_mlp, pa_f32_mlp, dt, beta=0.0, g_init=g_gt_traj[0]).astype(np.float32),
        "g_flow_6dof": run_complementary_attitude_filter(pg_f32_tcn, pa_f32_tcn_euc, dt, beta=0.04, g_init=g_gt_traj[0]).astype(np.float32),
        "g_puffin_6dof": run_complementary_attitude_filter(pg_puf, pa_puf_phys, dt, beta=0.04, g_init=g_gt_traj[0]).astype(np.float32),
        "g_phys_dual": run_complementary_attitude_filter(pg_f32_mlp, pa_fus_tcn_phys, dt, beta=0.04, g_init=g_gt_traj[0]).astype(np.float32),
    }

    return {
        "fold": fold_name,
        "train_seqs": [s["name"] for s in train_seqs],
        "test_seq": test_seq["name"],
        "test_domain": test_seq["domain"],
        "n_train": int(len(yg_tr)),
        "n_val": int(len(yg_va)),
        "n_test": int(len(yg_te)),
        "models": out_models,
        "reference_ablations": {
            "no_imu_hold_5s": g_zero_hold_5,
            "no_imu_hold_10s": g_zero_hold_10,
            "flow_gyro_open_loop_full": g_flow_dr_full,
            "flow_gyro_open_loop_5s": g_flow_dr_5,
            "flow_gyro_open_loop_10s": g_flow_dr_10,
        },
    }, trajs


def plot_sci_figures(fold_reports, saved_trajs):
    # ---------------- Fig 6: Multi-Sequence 6-DoF Ablation ----------------
    sys_keys = [
        ("flow32r_mlp_euc", "32维光流\nMLP"),
        ("flow32r_tcn_euc", "32维光流\nTCN(欧氏)"),
        ("flow32r_tcn_phys", "32维光流\nTCN(物理损失)"),
        ("puffin_only_phys", "纯Puffin\n(物理损失)"),
        ("joint_6dof_tcn", "耦合6轴\nTCN"),
        ("decoupled_euc_tcn", "解耦双流\n(欧氏损失)"),
        ("phys_dual_stream_tcn", "本文解耦双流\n(物理损失)"),
    ]
    indoor_folds = [r for r in fold_reports if r["test_domain"] == "indoor"]
    outdoor_folds = [r for r in fold_reports if r["test_domain"] == "outdoor"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3), dpi=160)
    xp = np.arange(len(sys_keys))

    def agg(folds, path):
        out = []
        for k, _ in sys_keys:
            vals = []
            for f in folds:
                cur = f["models"][k]
                for p in path:
                    cur = cur[p]
                vals.append(cur)
            out.append(float(np.mean(vals)))
        return out

    w = 0.36 if outdoor_folds else 0.55
    for ax, title, ylabel, path in [
        (axes[0], "陀螺仪角速度 MAE (越低越好)", "Gyro MAE (rad/s)", ["gyro", "mae"]),
        (axes[1], "加速度计比力 MAE (越低越好)", "Accel MAE (m/s^2)", ["accel", "mae"]),
        (axes[2], "重力/比力方向倾角误差 (越低越好)", "Gravity Tilt Error (deg)", ["accel", "tilt_mean_deg"]),
    ]:
        v_in = agg(indoor_folds, path)
        if outdoor_folds:
            v_out = agg(outdoor_folds, path)
            b1 = ax.bar(xp - w / 2, v_in, w, label=f"室内LOSO均值 ({len(indoor_folds)}折)", color="#2563eb")
            b2 = ax.bar(xp + w / 2, v_out, w, label=f"跨场景室外 ({len(outdoor_folds)}序列)", color="#10b981")
            for b in list(b1) + list(b2):
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h * 1.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
            ax.legend(fontsize=8)
        else:
            b1 = ax.bar(xp, v_in, w, label=f"室内LOSO均值 ({len(indoor_folds)}折)", color="#2563eb")
            for b in b1:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h * 1.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(xp)
        ax.set_xticklabels([l for _, l in sys_keys], rotation=24, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(ROOT / "fig6_sci_multiseq_6dof_ablation.png")
    plt.close(fig)

    # ---------------- Fig 7: Downstream Attitude Tracking & IMU Outage Recovery ----------------
    fig = plt.figure(figsize=(15.5, 8.2), dpi=160)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])

    # Pick first outdoor fold if available, else indoor_6 fold for time-series display
    show_key = next((k for k in saved_trajs if "outdoor" in k), list(saved_trajs.keys())[0])
    tr = saved_trajs[show_key]
    t = tr["t_rel"]
    r_gt, p_gt = gravity_to_roll_pitch_deg(tr["g_gt"])
    r_dr, p_dr = gravity_to_roll_pitch_deg(tr["g_flow_dr"])
    r_fl, p_fl = gravity_to_roll_pitch_deg(tr["g_flow_6dof"])
    r_du, p_du = gravity_to_roll_pitch_deg(tr["g_phys_dual"])

    ax_r = fig.add_subplot(gs[0, 0])
    ax_r.plot(t, r_gt, color="#111827", lw=1.7, label="真实 IMU 姿态")
    ax_r.plot(t, r_dr, color="#ef4444", lw=1.1, ls=":", alpha=0.85, label="纯光流陀螺仪积分 (无重力校正)")
    ax_r.plot(t, r_fl, color="#f59e0b", lw=1.2, ls="--", alpha=0.9, label="纯光流 6轴滤波")
    ax_r.plot(t, r_du, color="#10b981", lw=1.5, alpha=0.95, label="本文解耦双流 6轴 (物理损失)")
    ax_r.set_title(f"全航程无 IMU 视觉姿态追踪 - Roll ({show_key})")
    ax_r.set_xlabel("飞行时间 (s)")
    ax_r.set_ylabel("横滚角 Roll (度)")
    ax_r.legend(fontsize=7.5, loc="best")
    ax_r.grid(alpha=0.3)

    ax_p = fig.add_subplot(gs[0, 1])
    ax_p.plot(t, p_gt, color="#111827", lw=1.7, label="真实 IMU 姿态")
    ax_p.plot(t, p_dr, color="#ef4444", lw=1.1, ls=":", alpha=0.85, label="纯光流陀螺仪积分 (无重力校正)")
    ax_p.plot(t, p_fl, color="#f59e0b", lw=1.2, ls="--", alpha=0.9, label="纯光流 6轴滤波")
    ax_p.plot(t, p_du, color="#10b981", lw=1.5, alpha=0.95, label="本文解耦双流 6轴 (物理损失)")
    ax_p.set_title(f"全航程无 IMU 视觉姿态追踪 - Pitch ({show_key})")
    ax_p.set_xlabel("飞行时间 (s)")
    ax_p.set_ylabel("俯仰角 Pitch (度)")
    ax_p.grid(alpha=0.3)

    # Bottom-left: Full-flight attitude error across all folds
    ax_bl = fig.add_subplot(gs[1, 0])
    att_methods = [
        ("flow_dr", "光流陀螺仪\n开环积分", "#ef4444"),
        ("flow32r_tcn_euc", "纯光流6轴\n(欧氏)", "#f59e0b"),
        ("puffin_only_phys", "纯Puffin6轴\n(物理损失)", "#8b5cf6"),
        ("joint_6dof_tcn", "耦合6轴\nTCN", "#64748b"),
        ("decoupled_euc_tcn", "解耦双流\n(欧氏)", "#06b6d4"),
        ("phys_dual_stream_tcn", "本文解耦双流\n(物理损失)", "#10b981"),
    ]
    xp_a = np.arange(len(att_methods))
    full_vals = []
    for mk, _, _ in att_methods:
        if mk == "flow_dr":
            full_vals.append(float(np.mean([f["reference_ablations"]["flow_gyro_open_loop_full"]["tilt_geodesic_mae_deg"] for f in fold_reports])))
        else:
            full_vals.append(float(np.mean([f["models"][mk]["attitude_full_flight"]["tilt_geodesic_mae_deg"] for f in fold_reports])))
    bars = ax_bl.bar(xp_a, full_vals, color=[c for _, _, c in att_methods], alpha=0.9)
    for b, v in zip(bars, full_vals):
        ax_bl.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.2f}°", ha="center", va="bottom", fontsize=8)
    ax_bl.set_xticks(xp_a)
    ax_bl.set_xticklabels([l for _, l, _ in att_methods], fontsize=8)
    ax_bl.set_ylabel("全航程姿态倾角 MAE (度)")
    ax_bl.set_title(f"全航程纯视觉姿态估计平均误差 (全部 {len(fold_reports)} 折均值)")
    ax_bl.grid(axis="y", alpha=0.3)

    # Bottom-right: 5s and 10s IMU Outage Recovery comparison
    ax_br = fig.add_subplot(gs[1, 1])
    out_methods = [
        ("no_imu_hold", "IMU断连\n无视觉补偿"),
        ("flow_dr", "光流陀螺仪\n开环积分"),
        ("flow32r_tcn_euc", "纯光流6轴\n(欧氏)"),
        ("puffin_only_phys", "纯Puffin6轴\n(物理损失)"),
        ("joint_6dof_tcn", "耦合6轴\nTCN"),
        ("phys_dual_stream_tcn", "本文解耦双流\n(物理损失)"),
    ]
    xp_o = np.arange(len(out_methods))
    v5, v10 = [], []
    for mk, _ in out_methods:
        if mk == "no_imu_hold":
            v5.append(float(np.mean([f["reference_ablations"]["no_imu_hold_5s"]["end_tilt_mae_deg"] for f in fold_reports])))
            v10.append(float(np.mean([f["reference_ablations"]["no_imu_hold_10s"]["end_tilt_mae_deg"] for f in fold_reports])))
        elif mk == "flow_dr":
            v5.append(float(np.mean([f["reference_ablations"]["flow_gyro_open_loop_5s"]["end_tilt_mae_deg"] for f in fold_reports])))
            v10.append(float(np.mean([f["reference_ablations"]["flow_gyro_open_loop_10s"]["end_tilt_mae_deg"] for f in fold_reports])))
        else:
            v5.append(float(np.mean([f["models"][mk]["outage_5s"]["end_tilt_mae_deg"] for f in fold_reports])))
            v10.append(float(np.mean([f["models"][mk]["outage_10s"]["end_tilt_mae_deg"] for f in fold_reports])))
    wo = 0.36
    b5 = ax_br.bar(xp_o - wo / 2, v5, wo, label="5秒 IMU 突发断连末态误差", color="#3b82f6")
    b10 = ax_br.bar(xp_o + wo / 2, v10, wo, label="10秒 IMU 突发断连末态误差", color="#f97316")
    for b in list(b5) + list(b10):
        h = b.get_height()
        ax_br.text(b.get_x() + b.get_width() / 2, h + 0.2, f"{h:.1f}°", ha="center", va="bottom", fontsize=7.5)
    ax_br.set_xticks(xp_o)
    ax_br.set_xticklabels([l for _, l in out_methods], fontsize=8)
    ax_br.set_ylabel("断连结束时姿态误差 (度)")
    ax_br.set_title("突发 IMU 断连容错恢复对比 (5秒 / 10秒黑障)")
    ax_br.legend(fontsize=8)
    ax_br.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(ROOT / "fig7_sci_downstream_attitude_outage.png")
    plt.close(fig)


def main():
    t0 = time.time()
    seqs = load_available_sequences()
    indoor_names = [k for k, v in seqs.items() if v["domain"] == "indoor"]
    outdoor_names = [k for k, v in seqs.items() if v["domain"] == "outdoor"]
    assert len(indoor_names) >= 2, f"Need >=2 indoor sequences, found {indoor_names}"

    fold_reports = []
    saved_trajs = {}

    # 1. Indoor LOSO folds (Leave-One-Sequence-Out across all indoor sequences)
    for holdout in indoor_names:
        train_list = [seqs[k] for k in indoor_names if k != holdout]
        rep, trajs = run_fold(f"Indoor_LOSO_test_{holdout}", train_list, seqs[holdout])
        fold_reports.append(rep)
        saved_trajs[f"Indoor_LOSO_test_{holdout}"] = trajs

    # 2. Cross-Scene Zero-Shot: Train on ALL Indoor -> Zero-Shot Test on EACH Outdoor sequence
    all_indoor = [seqs[k] for k in indoor_names]
    for out_name in outdoor_names:
        rep, trajs = run_fold(f"CrossScene_Indoor_to_{out_name}", all_indoor, seqs[out_name])
        fold_reports.append(rep)
        saved_trajs[f"CrossScene_Indoor_to_{out_name}"] = trajs

    # Summary averages
    def summarize_group(folds):
        if not folds:
            return {}
        out = {}
        for mname in folds[0]["models"].keys():
            out[mname] = {
                "gyro_mae": float(np.mean([f["models"][mname]["gyro"]["mae"] for f in folds])),
                "accel_mae": float(np.mean([f["models"][mname]["accel"]["mae"] for f in folds])),
                "accel_tilt_deg": float(np.mean([f["models"][mname]["accel"]["tilt_mean_deg"] for f in folds])),
                "att_full_mae_deg": float(np.mean([f["models"][mname]["attitude_full_flight"]["tilt_geodesic_mae_deg"] for f in folds])),
                "att_full_roll_rmse": float(np.mean([f["models"][mname]["attitude_full_flight"]["roll_rmse_deg"] for f in folds])),
                "att_full_pitch_rmse": float(np.mean([f["models"][mname]["attitude_full_flight"]["pitch_rmse_deg"] for f in folds])),
                "outage_5s_end_deg": float(np.mean([f["models"][mname]["outage_5s"]["end_tilt_mae_deg"] for f in folds])),
                "outage_10s_end_deg": float(np.mean([f["models"][mname]["outage_10s"]["end_tilt_mae_deg"] for f in folds])),
            }
        out["_ref_no_imu_hold_5s"] = float(np.mean([f["reference_ablations"]["no_imu_hold_5s"]["end_tilt_mae_deg"] for f in folds]))
        out["_ref_no_imu_hold_10s"] = float(np.mean([f["reference_ablations"]["no_imu_hold_10s"]["end_tilt_mae_deg"] for f in folds]))
        out["_ref_flow_dr_full_deg"] = float(np.mean([f["reference_ablations"]["flow_gyro_open_loop_full"]["tilt_geodesic_mae_deg"] for f in folds]))
        out["_ref_flow_dr_5s_deg"] = float(np.mean([f["reference_ablations"]["flow_gyro_open_loop_5s"]["end_tilt_mae_deg"] for f in folds]))
        out["_ref_flow_dr_10s_deg"] = float(np.mean([f["reference_ablations"]["flow_gyro_open_loop_10s"]["end_tilt_mae_deg"] for f in folds]))
        return out

    indoor_folds = [r for r in fold_reports if r["test_domain"] == "indoor"]
    outdoor_folds = [r for r in fold_reports if r["test_domain"] == "outdoor"]
    summary = {
        "indoor_loso_mean": summarize_group(indoor_folds),
        "outdoor_cross_scene_mean": summarize_group(outdoor_folds),
        "all_folds_mean": summarize_group(fold_reports),
    }

    full_out = {
        "sequences_loaded": {k: {"domain": v["domain"], "n": v["n"], "shift_s": v["shift_s"]} for k, v in seqs.items()},
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summary,
        "folds": fold_reports,
    }
    out_json = ROOT / "sci_6dof_full_results.json"
    out_json.write_text(json.dumps(full_out, indent=2), encoding="utf-8")

    plot_sci_figures(fold_reports, saved_trajs)
    print(f"\n=== SCI 6-DoF FULL BENCHMARK DONE in {full_out['elapsed_sec']}s ===", flush=True)
    for gname, gsum in summary.items():
        if not gsum:
            continue
        print(f"\n--- {gname} ---", flush=True)
        for mk, mv in gsum.items():
            if mk.startswith("_"):
                print(f"  {mk:28s}: {mv:.2f} deg", flush=True)
            else:
                print(
                    f"  {mk:24s} | gyro={mv['gyro_mae']:.4f} | acc={mv['accel_mae']:.3f} | tilt={mv['accel_tilt_deg']:.2f}° "
                    f"| fullAtt={mv['att_full_mae_deg']:.2f}° (R={mv['att_full_roll_rmse']:.2f}°, P={mv['att_full_pitch_rmse']:.2f}°) "
                    f"| out5s={mv['outage_5s_end_deg']:.2f}° | out10s={mv['outage_10s_end_deg']:.2f}°",
                    flush=True,
                )


if __name__ == "__main__":
    main()
