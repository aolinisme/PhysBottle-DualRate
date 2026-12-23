"""Step 3: Controlled comparison of Optical Flow, Puffin-Base visual features, and their fusion
using compact MLP heads and multi-frame causal GRU / TCN models.

All models share the exact frozen canonical split (`canonical_split_indoor_forward_3.npz`):
  n_total = 2550, n_train = 1500, n_val = 450, n_test = 480, purge = 30.
For temporal models (window L=12 < purge=30), val and test windows never cross train/val boundaries,
so all models are evaluated on the EXACT same 450 val and 480 test samples.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).parent
device = torch.device("cuda")
SEEDS = [20261216, 42, 123, 777, 2025]
SEQ_LEN = 12  # ~0.43s causal history, strictly < purge=30


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def calc_metrics(actual: np.ndarray, pred: np.ndarray):
    diff = pred - actual
    abs_err = np.abs(diff)
    sample_mae = abs_err.mean(axis=1)
    vec_err = np.linalg.norm(diff, axis=1)
    return {
        "mae_rad_s": float(abs_err.mean()),
        "rmse_rad_s": float(np.sqrt((diff ** 2).mean())),
        "axis_mae_rad_s": [float(v) for v in abs_err.mean(axis=0)],
        "axis_bias_rad_s": [float(v) for v in diff.mean(axis=0)],
        "median_sample_mae_rad_s": float(np.median(sample_mae)),
        "p90_sample_mae_rad_s": float(np.percentile(sample_mae, 90)),
        "vec_err_mean_rad_s": float(vec_err.mean()),
        "vec_err_p90_rad_s": float(np.percentile(vec_err, 90)),
        "frac_mae_lt_0_1": float((sample_mae < 0.1).mean()),
        "frac_mae_lt_0_2": float((sample_mae < 0.2).mean()),
    }


def eval_ridge(X, y, train_idx, val_idx, test_idx, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)):
    sc = StandardScaler().fit(X[train_idx])
    xt, xv, xe = sc.transform(X[train_idx]), sc.transform(X[val_idx]), sc.transform(X[test_idx])
    best = None
    for a in alphas:
        m = Ridge(alpha=a, solver="lsqr").fit(xt, y[train_idx])
        pv = m.predict(xv)
        vmae = float(np.abs(y[val_idx] - pv).mean())
        if best is None or vmae < best[0]:
            best = (vmae, a, m)
    vmae, best_a, m = best
    ptest = m.predict(xe).astype(np.float32)
    return {
        "type": "ridge",
        "selected_alpha": float(best_a),
        "val_mae_mean": float(vmae),
        "val_mae_std": 0.0,
        "test": calc_metrics(y[test_idx], ptest),
        "test_mae_mean": float(np.abs(y[test_idx] - ptest).mean()),
        "test_mae_std": 0.0,
    }, ptest


def standardize_split(arr: np.ndarray, train_idx: np.ndarray):
    mean = arr[train_idx].mean(axis=0)
    std = arr[train_idx].std(axis=0)
    std[std < 1e-5] = 1.0
    return ((arr - mean) / std).astype(np.float32)


def make_causal_windows(arr: np.ndarray, indices: np.ndarray, seq_len: int) -> np.ndarray:
    """For each target index t, extract causal sequence [t-seq_len+1, ..., t], clamping at 0."""
    n_s = len(indices)
    out = np.empty((n_s, seq_len, arr.shape[1]), dtype=np.float32)
    for k, t in enumerate(indices):
        lo = t - seq_len + 1
        if lo >= 0:
            out[k] = arr[lo : t + 1]
        else:
            pad = np.repeat(arr[0:1], -lo, axis=0)
            out[k] = np.concatenate([pad, arr[0 : t + 1]], axis=0)
    return out


# ---------------- Models ----------------
class SingleMLP(nn.Module):
    def __init__(self, d_in: int, h1: int = 256, h2: int = 64, drop1: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h1),
            nn.GELU(),
            nn.Dropout(drop1),
            nn.Linear(h1, h2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h2, 3),
        )

    def forward(self, x):
        return self.net(x)


class TwoBranchFusionMLP(nn.Module):
    """Balanced fusion so compact optical flow isn't overwhelmed by high-dim visual features."""
    def __init__(self, d_flow: int, d_vis: int, flow_h: int = 64, vis_h: int = 192):
        super().__init__()
        self.flow_enc = nn.Sequential(
            nn.Linear(d_flow, flow_h),
            nn.LayerNorm(flow_h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(flow_h, 64),
            nn.GELU(),
        )
        self.vis_enc = nn.Sequential(
            nn.Linear(d_vis, vis_h),
            nn.LayerNorm(vis_h),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(vis_h, 64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 3),
        )
        self.flow_skip = nn.Linear(d_flow, 3)

    def forward(self, x_flow, x_vis):
        hf = self.flow_enc(x_flow)
        hv = self.vis_enc(x_vis)
        return self.head(torch.cat([hf, hv], dim=-1)) + 0.5 * self.flow_skip(x_flow)


class TemporalGRU(nn.Module):
    def __init__(self, d_flow: int, d_vis: int = 0, hidden: int = 128, num_layers: int = 2):
        super().__init__()
        self.has_flow = d_flow > 0
        self.has_vis = d_vis > 0
        in_dim = 0
        if self.has_flow:
            self.flow_proj = nn.Sequential(
                nn.Linear(d_flow, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.1),
            )
            in_dim += 64
        if self.has_vis:
            self.vis_proj = nn.Sequential(
                nn.Linear(d_vis, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(192, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            in_dim += 64
        self.gru = nn.GRU(
            in_dim,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 3),
        )
        self.flow_skip = nn.Linear(d_flow, 3) if self.has_flow else None

    def forward(self, x_flow=None, x_vis=None):
        parts = []
        if self.has_flow:
            parts.append(self.flow_proj(x_flow))
        if self.has_vis:
            parts.append(self.vis_proj(x_vis))
        seq = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        out, _ = self.gru(seq)
        pred = self.head(out[:, -1])
        if self.flow_skip is not None:
            pred = pred + 0.3 * self.flow_skip(x_flow[:, -1])
        return pred


class CausalTCNBlock(nn.Module):
    def __init__(self, ch: int, kernel_size: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(ch, ch, kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, T)
        h = nn.functional.pad(x, (self.pad, 0))
        h = self.drop(self.act(self.norm1(self.conv1(h))))
        h = nn.functional.pad(h, (self.pad, 0))
        h = self.drop(self.act(self.norm2(self.conv2(h))))
        return x + h


class TemporalTCN(nn.Module):
    def __init__(self, d_flow: int, d_vis: int = 0, ch: int = 128):
        super().__init__()
        self.has_flow = d_flow > 0
        self.has_vis = d_vis > 0
        in_dim = 0
        if self.has_flow:
            self.flow_proj = nn.Sequential(
                nn.Linear(d_flow, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.1),
            )
            in_dim += 64
        if self.has_vis:
            self.vis_proj = nn.Sequential(
                nn.Linear(d_vis, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(192, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            in_dim += 64
        self.in_conv = nn.Conv1d(in_dim, ch, kernel_size=1)
        self.blocks = nn.Sequential(
            CausalTCNBlock(ch, kernel_size=3, dilation=1, dropout=0.2),
            CausalTCNBlock(ch, kernel_size=3, dilation=2, dropout=0.2),
            CausalTCNBlock(ch, kernel_size=3, dilation=4, dropout=0.2),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(ch),
            nn.Linear(ch, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 3),
        )
        self.flow_skip = nn.Linear(d_flow, 3) if self.has_flow else None

    def forward(self, x_flow=None, x_vis=None):
        parts = []
        if self.has_flow:
            parts.append(self.flow_proj(x_flow))
        if self.has_vis:
            parts.append(self.vis_proj(x_vis))
        seq = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        h = self.in_conv(seq.transpose(1, 2))
        h = self.blocks(h)
        pred = self.head(h[:, :, -1])
        if self.flow_skip is not None:
            pred = pred + 0.3 * self.flow_skip(x_flow[:, -1])
        return pred


def make_causal_index_matrix(indices: np.ndarray, seq_len: int) -> torch.Tensor:
    """Return (len(indices), seq_len) int64 tensor of causal frame indices clamped at 0."""
    offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)[None, :]
    mat = np.clip(indices[:, None].astype(np.int64) + offsets, 0, None)
    return torch.from_numpy(mat).to(device)


def train_eval_torch(
    build_fn,
    gpu_sources,
    tr_idx_t,
    va_idx_t,
    te_idx_t,
    y_train,
    y_val,
    y_test,
    seeds=SEEDS,
    lr=5e-4,
    wd=0.03,
    batch_size=128,
    max_epochs=250,
    patience_lim=24,
):
    """GPU-resident training using index tensors (either 1D for MLP or 2D (N, L) for GRU/TCN)."""
    ymean = y_train.mean(axis=0)
    ystd = y_train.std(axis=0)
    ystd[ystd < 1e-5] = 1.0
    yt_train = torch.from_numpy(((y_train - ymean) / ystd).astype(np.float32)).to(device)
    ystd_t = torch.from_numpy(ystd).to(device)
    ymean_t = torch.from_numpy(ymean).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    n_tr = len(tr_idx_t)
    runs = []
    preds_all = []
    use_amp = True

    for seed in seeds:
        set_seed(seed)
        net = build_fn().to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        loss_fn = nn.SmoothL1Loss()
        g = torch.Generator(device=device)
        g.manual_seed(seed)

        best_val = float("inf")
        best_state = None
        best_ep = 0
        pat = 0

        for ep in range(1, max_epochs + 1):
            net.train()
            perm = torch.randperm(n_tr, generator=g, device=device)
            for s0 in range(0, n_tr, batch_size):
                b_pos = perm[s0 : s0 + batch_size]
                b_idx = tr_idx_t[b_pos]
                xs = [src[b_idx] for src in gpu_sources]
                yb = yt_train[b_pos]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pred = net(*xs)
                    loss = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

            net.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pv_list = []
                for s0 in range(0, len(va_idx_t), 256):
                    b_idx = va_idx_t[s0 : s0 + 256]
                    pv_list.append(net(*[src[b_idx] for src in gpu_sources]).float())
                pv = torch.cat(pv_list, dim=0) * ystd_t + ymean_t
                vmae = float((y_val_t - pv).abs().mean().item())
            if vmae < best_val:
                best_val = vmae
                best_ep = ep
                pat = 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                pat += 1
                if pat >= patience_lim:
                    break

        net.load_state_dict(best_state)
        net.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pt_list = []
            for s0 in range(0, len(te_idx_t), 256):
                b_idx = te_idx_t[s0 : s0 + 256]
                pt_list.append(net(*[src[b_idx] for src in gpu_sources]).float())
            ptest = (torch.cat(pt_list, dim=0) * ystd_t + ymean_t).cpu().numpy()
        preds_all.append(ptest)
        runs.append(
            {
                "seed": seed,
                "best_epoch": best_ep,
                "val_mae": best_val,
                "test": calc_metrics(y_test, ptest),
            }
        )

    ens_pred = np.mean(preds_all, axis=0).astype(np.float32)
    val_maes = [r["val_mae"] for r in runs]
    test_maes = [r["test"]["mae_rad_s"] for r in runs]
    test_rmses = [r["test"]["rmse_rad_s"] for r in runs]
    test_vecs = [r["test"]["vec_err_mean_rad_s"] for r in runs]
    axis_maes = np.array([r["test"]["axis_mae_rad_s"] for r in runs])
    return {
        "n_seeds": len(seeds),
        "val_mae_mean": float(np.mean(val_maes)),
        "val_mae_std": float(np.std(val_maes)),
        "test_mae_mean": float(np.mean(test_maes)),
        "test_mae_std": float(np.std(test_maes)),
        "test_rmse_mean": float(np.mean(test_rmses)),
        "test_vec_err_mean": float(np.mean(test_vecs)),
        "test_axis_mae_mean": [float(v) for v in axis_maes.mean(axis=0)],
        "ensemble_5seed_test": calc_metrics(y_test, ens_pred),
        "runs": runs,
    }, ens_pred, preds_all[0]


def main():
    t0 = time.time()
    data = np.load(ROOT / "canonical_split_indoor_forward_3.npz")
    train_idx = data["train_idx"]
    val_idx = data["val_idx"]
    test_idx = data["test_idx"]
    y = data["y_cal"].astype(np.float32)
    n = len(y)
    dt = data["dt_s"][:, None].astype(np.float32)

    # Flow variants (append dt as an explicit signal for rate variants)
    flow_8d = data["flow_8d"].astype(np.float32)
    flow_8d_rate = np.concatenate([data["flow_8d_rate"], dt], axis=1).astype(np.float32)  # 9-d
    flow_32d_rate = np.concatenate([data["flow_32d_grid2x2_rate"], dt], axis=1).astype(np.float32)  # 33-d

    # Puffin-Base visual features
    pg = np.load(ROOT / "puffin_base_frame_features.npy").astype(np.float32)
    ps = np.load(ROOT / "puffin_base_spatial_frame_features.npy").astype(np.float32)
    p_g_delta = pg[1 : n + 1] - pg[:n]
    p_g_pair = np.concatenate([p_g_delta, 0.5 * (pg[1 : n + 1] + pg[:n])], axis=1)
    p_s_delta = ps[1 : n + 1] - ps[:n]
    p_s_delta_rate = p_s_delta / np.clip(dt, 1e-3, None)

    # Standardize once on train_idx and place compactly on GPU
    g_flow8 = torch.from_numpy(standardize_split(flow_8d, train_idx)).to(device)
    g_flow8r = torch.from_numpy(standardize_split(flow_8d_rate, train_idx)).to(device)
    g_flow32r = torch.from_numpy(standardize_split(flow_32d_rate, train_idx)).to(device)
    g_pgd = torch.from_numpy(standardize_split(p_g_delta, train_idx)).to(device)
    g_pgp = torch.from_numpy(standardize_split(p_g_pair, train_idx)).to(device)
    g_psd = torch.from_numpy(standardize_split(p_s_delta, train_idx)).to(device)
    g_psdr = torch.from_numpy(standardize_split(p_s_delta_rate, train_idx)).to(device)

    tr_1d = torch.from_numpy(train_idx.astype(np.int64)).to(device)
    va_1d = torch.from_numpy(val_idx.astype(np.int64)).to(device)
    te_1d = torch.from_numpy(test_idx.astype(np.int64)).to(device)
    tr_2d = make_causal_index_matrix(train_idx, SEQ_LEN)
    va_2d = make_causal_index_matrix(val_idx, SEQ_LEN)
    te_2d = make_causal_index_matrix(test_idx, SEQ_LEN)

    results = {}
    preds_store = {"y_test": y[test_idx], "test_idx": test_idx}

    def record(name, res, pred_ens, pred_s0=None):
        results[name] = res
        preds_store[f"pred_{name}"] = pred_ens
        if pred_s0 is not None:
            preds_store[f"pred_seed0_{name}"] = pred_s0
        ens_m = res.get("ensemble_5seed_test", res.get("test"))
        ax = [round(v, 4) for v in ens_m["axis_mae_rad_s"]]
        print(
            f"{name:40s} | val={res['val_mae_mean']:.4f}±{res['val_mae_std']:.4f} "
            f"| test_5m={res['test_mae_mean']:.4f}±{res['test_mae_std']:.4f} "
            f"| ens={ens_m['mae_rad_s']:.4f} rmse={ens_m['rmse_rad_s']:.4f} ax={ax}",
            flush=True,
        )

    # ---- 1. Baselines (Ridge & Single-modal MLP) ----
    for name, X in [
        ("ridge_flow_8d", flow_8d),
        ("ridge_flow_8d_rate", flow_8d_rate),
        ("ridge_flow_32d_rate", flow_32d_rate),
    ]:
        r, p = eval_ridge(X, y, train_idx, val_idx, test_idx)
        record(name, r, p)

    for name, Xg in [
        ("mlp_flow_8d_rate", g_flow8r),
        ("mlp_flow_32d_rate", g_flow32r),
        ("mlp_puffin_spatial_delta", g_psd),
        ("mlp_puffin_spatial_delta_rate", g_psdr),
        ("mlp_puffin_global_delta", g_pgd),
        ("mlp_puffin_global_pair", g_pgp),
    ]:
        d_in = Xg.shape[1]
        h1 = 128 if d_in < 100 else 256
        drop1 = 0.1 if d_in < 100 else 0.25
        r, pe, p0 = train_eval_torch(
            lambda d=d_in, h=h1, dr=drop1: SingleMLP(d, h1=h, drop1=dr),
            [Xg], tr_1d, va_1d, te_1d,
            y[train_idx], y[val_idx], y[test_idx],
            lr=7e-4, batch_size=256, max_epochs=180, patience_lim=20,
        )
        record(name, r, pe, p0)

    # ---- 2. Single-step Fusion MLPs (Naive Concat vs Two-Branch Balanced) ----
    g_concat = torch.cat([g_flow8, g_psd], dim=1)
    r, pe, p0 = train_eval_torch(
        lambda d=g_concat.shape[1]: SingleMLP(d, h1=256, drop1=0.25),
        [g_concat], tr_1d, va_1d, te_1d,
        y[train_idx], y[val_idx], y[test_idx],
        lr=7e-4, batch_size=256, max_epochs=180, patience_lim=20,
    )
    record("mlp_concat_flow8_puffin_spatial", r, pe, p0)

    fusion_specs = [
        ("fusion_mlp_flow8_puffin_spatial", g_flow8, g_psd),
        ("fusion_mlp_flow8r_puffin_spatial", g_flow8r, g_psd),
        ("fusion_mlp_flow8r_puffin_global_delta", g_flow8r, g_pgd),
        ("fusion_mlp_flow8r_puffin_global_pair", g_flow8r, g_pgp),
        ("fusion_mlp_flow32r_puffin_spatial", g_flow32r, g_psd),
        ("fusion_mlp_flow32r_puffin_global_pair", g_flow32r, g_pgp),
    ]
    for name, xf, xv in fusion_specs:
        r, pe, p0 = train_eval_torch(
            lambda df=xf.shape[1], dv=xv.shape[1]: TwoBranchFusionMLP(df, dv),
            [xf, xv], tr_1d, va_1d, te_1d,
            y[train_idx], y[val_idx], y[test_idx],
            lr=7e-4, batch_size=256, max_epochs=180, patience_lim=20,
        )
        record(name, r, pe, p0)

    # ---- 3. Multi-frame Causal Temporal Models (GRU & TCN, L=12) ----
    temporal_specs = [
        ("flow8r", g_flow8r, None),
        ("flow32r", g_flow32r, None),
        ("puffin_spatial", None, g_psd),
        ("puffin_global_pair", None, g_pgp),
        ("flow8r_puffin_spatial", g_flow8r, g_psd),
        ("flow32r_puffin_spatial", g_flow32r, g_psd),
    ]

    for tag, fa, va in temporal_specs:
        srcs = [x for x in (fa, va) if x is not None]
        df = fa.shape[1] if fa is not None else 0
        dv = va.shape[1] if va is not None else 0

        def make_model(cls, df_=df, dv_=dv):
            m = cls(d_flow=df_, d_vis=dv_)
            if df_ > 0 and dv_ > 0:
                return m
            class Wrap(nn.Module):
                def __init__(self, inner, is_flow):
                    super().__init__()
                    self.inner = inner
                    self.is_flow = is_flow
                def forward(self, x):
                    return self.inner(x_flow=x) if self.is_flow else self.inner(x_vis=x)
            return Wrap(m, df_ > 0)

        for arch_name, cls in [("gru", TemporalGRU), ("tcn", TemporalTCN)]:
            r, pe, p0 = train_eval_torch(
                lambda c=cls, df_=df, dv_=dv: make_model(c, df_, dv_),
                srcs, tr_2d, va_2d, te_2d,
                y[train_idx], y[val_idx], y[test_idx],
                lr=8e-4, wd=0.03, batch_size=128, max_epochs=150, patience_lim=18,
            )
            record(f"{arch_name}_{tag}", r, pe, p0)

    out_json = ROOT / "step3_fusion_temporal_results.json"
    meta = {
        "sequence": "indoor_forward_3_snapdragon_with_gt",
        "visual_weights": "puffin_base_visual_encoder.pt (Puffin-Base fine-tuned C-RADIOv3-H)",
        "alignment": "calibrated (+16.685 ms)",
        "units": "rad/s",
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "purge_frames": int(data["purge_frames"]),
        "temporal_seq_len": SEQ_LEN,
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 1),
        "results": results,
    }
    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.savez_compressed(ROOT / "step3_predictions.npz", **preds_store)
    print(f"Step 3 done in {meta['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
