"""Verify the simplified, single-purpose PhysBottle-Adapter placed AFTER Puffin-World's
explicit 2-DoF physical bottleneck + S2-AKF.

Clean physical separation of concerns:
  - 3-axis Angular Velocity (gyro) & 3-axis Instantaneous Specific Force (accel):
      handled directly by appearance-invariant Pure Optical Flow TCN (flow32r_tcn).
  - 2-DoF True 6-DoF Gravity / Attitude Refinement ONLY:
      handled by PhysBottle-Adapter (~30.5K params, ~2 ms) taking strictly appearance-invariant
      42-d physical inputs [flow_32d_rate (33d), g_fused (3d), dg_dt (3d), omega_hat (3d)]
      and outputting only the bounded S^2 manifold residual:
          g_ref = normalize(g_fused + 0.35 * tanh(head_gres(h))).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from run_sci_6dof_full import SEEDS, load_available_sequences
from run_sci_dual_rate_full import run_s2_akf
from run_step3_fusion_and_temporal import CausalTCNBlock, SEQ_LEN, make_causal_index_matrix, set_seed
from sci_6dof_core import eval_attitude_vs_gt

ROOT = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PhysBottleAttitudeAdapter(nn.Module):
    """Lightweight (~30.5K params, ~2.0 ms) S^2 Manifold Residual Refiner after Puffin's bottleneck.

    Inputs (strictly appearance-invariant 42-d physical features):
      - 33-d zoned optical flow rate
      - 3-d explicit unit gravity g_fused from Dual-Rate Puffin + Flow S^2-AKF
      - 3-d temporal gravity derivative dg_fused / dt
      - 3-d high-rate Flow-TCN angular velocity omega_hat
    Output:
      - g_ref (3-d): refined unit true 6-DoF gravity on S^2
    """
    def __init__(self, d_in: int = 42, ch: int = 48):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(d_in, ch),
            nn.LayerNorm(ch),
            nn.GELU(),
        )
        self.tcn = nn.Sequential(
            CausalTCNBlock(ch, kernel_size=3, dilation=1, dropout=0.15),
            CausalTCNBlock(ch, kernel_size=3, dilation=2, dropout=0.15),
        )
        self.head_gres = nn.Linear(ch, 3)
        # Zero residual init -> starts identically from S^2-AKF physical baseline g_fused
        nn.init.zeros_(self.head_gres.weight)
        nn.init.zeros_(self.head_gres.bias)

    def forward(self, x_seq, g_fused_curr):
        h = self.in_proj(x_seq).transpose(1, 2)  # [B, ch, T]
        h = self.tcn(h)[:, :, -1]                # [B, ch]
        g_ref = F.normalize(g_fused_curr + 0.35 * torch.tanh(self.head_gres(h)), dim=-1)
        return g_ref


def build_seq_pack(seq_name, proc_dir, seqs, anc_data):
    seq = seqs[seq_name]
    s0, s1_inc = anc_data[seq_name]["s0"], anc_data[seq_name]["s1"]
    s1 = s1_inc + 1
    gt = np.loadtxt(ROOT / proc_dir / "groundtruth.txt")
    t_cam = seq["t_start"][s0:s1]
    gi = np.clip(np.searchsorted(gt[:, 0], t_cam), 0, len(gt) - 1)
    R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
    g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))

    cc = np.load(ROOT / f"cached_flow_tcn_{seq_name}.npz")
    g_hat = cc["g_hat"].astype(np.float64)
    dt = seq["dt"][s0:s1].astype(np.float64)
    flow = seq["flow_32d_rate"][s0:s1].astype(np.float64)

    anc_2hz = {
        int(a["rel_idx"]): {
            "g_imu": np.array(a["g_imu"], dtype=np.float64),
            "vfov_err": float(a["vfov_abs_diff_deg"]),
            "vert_edge": float(a["cues"]["vert_edge_density"]),
        }
        for a in anc_data[seq_name]["anchors"] if a["parsed"]
    }
    g_fused_vis, _ = run_s2_akf(g_hat, dt, anc_2hz, g_init=g_true[0], sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
    dg_dt = np.zeros_like(g_fused_vis)
    dg_dt[1:] = (g_fused_vis[1:] - g_fused_vis[:-1]) / np.maximum(dt[1:, None], 1e-3)
    feat = np.concatenate([flow, g_fused_vis, dg_dt, g_hat], axis=1).astype(np.float32)
    return {
        "name": seq_name,
        "feat": feat,
        "g_fused": g_fused_vis.astype(np.float32),
        "g_true": g_true.astype(np.float32),
    }


def slice_pack(pack, start, end):
    return {
        "name": f"{pack['name']}[{start}:{end}]",
        "feat": pack["feat"][start:end],
        "g_fused": pack["g_fused"][start:end],
        "g_true": pack["g_true"][start:end],
    }


def train_and_eval(train_packs, test_pack):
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

    preds_g = []
    n_params = 0
    for seed in SEEDS:
        set_seed(seed)
        m = PhysBottleAttitudeAdapter(d_in=d_in, ch=48).to(device)
        n_params = sum(p.numel() for p in m.parameters())
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
        for _ in range(40):
            m.train()
            perm = torch.randperm(len(X_tr_n), device=device)
            for b in range(0, len(X_tr_n), 128):
                ii = perm[b : b + 128]
                opt.zero_grad()
                gh = m(X_tr_n[ii], G_tr_t[ii])
                # Geodesic cosine loss on S^2 + gentle anchor proximity regularization
                loss_gt = (1.0 - (gh * Yg_tr_t[ii]).sum(-1)).mean()
                loss_reg = 0.05 * (1.0 - (gh * G_tr_t[ii]).sum(-1)).mean()
                loss = loss_gt + loss_reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            preds_g.append(m(X_te_n, G_te_t).cpu().numpy())

    g_adapt = np.mean(preds_g, axis=0)
    g_adapt /= np.linalg.norm(g_adapt, axis=1, keepdims=True) + 1e-8

    m_before = eval_attitude_vs_gt(test_pack["g_fused"], test_pack["g_true"])
    m_after = eval_attitude_vs_gt(g_adapt, test_pack["g_true"])
    return {
        "adapter_params": n_params,
        "d_in": d_in,
        "true6dof_before_adapter_deg": m_before["tilt_geodesic_mae_deg"],
        "true6dof_after_adapter_deg": m_after["tilt_geodesic_mae_deg"],
        "p90_before_deg": m_before["tilt_geodesic_p90_deg"],
        "p90_after_deg": m_after["tilt_geodesic_p90_deg"],
        "delta_pct": 100.0 * (m_after["tilt_geodesic_mae_deg"] - m_before["tilt_geodesic_mae_deg"]) / m_before["tilt_geodesic_mae_deg"],
    }


def benchmark_latency(d_in: int = 42):
    m = PhysBottleAttitudeAdapter(d_in=d_in, ch=48).to(device).eval()
    x = torch.randn(1, SEQ_LEN, d_in, device=device)
    g = F.normalize(torch.randn(1, 3, device=device), dim=-1)
    with torch.no_grad():
        for _ in range(30):
            _ = m(x, g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_runs = 200
        for _ in range(n_runs):
            _ = m(x, g)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / n_runs
    return round(ms, 3)


def main():
    anc_data = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    packs = {
        "indoor_9": build_seq_pack("indoor_9", "processed_indoor_9", seqs, anc_data),
        "outdoor_1": build_seq_pack("outdoor_1", "processed_outdoor_1", seqs, anc_data),
        "outdoor_5": build_seq_pack("outdoor_5", "processed_outdoor_5", seqs, anc_data),
    }

    results = {}
    # 1. Indoor chronological split (first 55% train, skip 2% gap, last 43% test)
    n_in = len(packs["indoor_9"]["feat"])
    tr_in = slice_pack(packs["indoor_9"], 0, int(0.55 * n_in))
    te_in = slice_pack(packs["indoor_9"], int(0.57 * n_in), n_in)
    results["indoor_9_chrono_split"] = train_and_eval([tr_in], te_in)

    # 2. Cross-domain zero-shot: train ONLY on indoor_9 -> test on outdoor_1 & outdoor_5
    for te in ["outdoor_1", "outdoor_5"]:
        results[f"cross_indoor9_to_{te}"] = train_and_eval([packs["indoor_9"]], packs[te])

    # 3. Reverse check (dirty outdoor anchors -> clean indoor_9) for full scientific honesty
    results["cross_outdoor_to_indoor9"] = train_and_eval([packs["outdoor_1"], packs["outdoor_5"]], packs["indoor_9"])

    results["adapter_gpu_ms"] = benchmark_latency(packs["indoor_9"]["feat"].shape[-1])

    for k, v in results.items():
        if isinstance(v, dict):
            print(f"[{k}] params={v['adapter_params']} | True 6-DoF MAE: "
                  f"{v['true6dof_before_adapter_deg']:.2f} -> {v['true6dof_after_adapter_deg']:.2f} deg "
                  f"({v['delta_pct']:+.1f}%) | P90: {v['p90_before_deg']:.2f} -> {v['p90_after_deg']:.2f} deg",
                  flush=True)
    print(f"GPU latency: {results['adapter_gpu_ms']:.3f} ms/frame", flush=True)

    (ROOT / "physbottle_neural_adapter_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved updated physbottle_neural_adapter_results.json", flush=True)


if __name__ == "__main__":
    main()
