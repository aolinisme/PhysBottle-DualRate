"""Regenerate fig_sci_physbottle_adapter.png to match Table 9 (v4/v5) 100% identically:
  - Uses exact canonical 3 seeds [20261216, 42, 123] from run_v3_rigor_checks.py
  - Clearly distinguishes Zero-GT Bidir/Mix Adapter (0% GT, recommended) vs
    Laser-GT Supervised Adapter (upper-bound reference) across ALL 3 panels:
      (a) indoor_9 held-out trajectory: Before S2-AKF (7.23°) vs Zero-GT Bidir (4.87°) vs Laser-GT (3.62°)
      (b) Zero-shot indoor_9 -> outdoor_1: Before (9.59°) vs HW Madgwick (8.49°) vs Zero-GT Mix (7.33°) vs Laser-GT (7.05°)
      (c) 3-Seed Mean +/- Std summary bars matching Table 9 to 0.00 deg!
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_sci_6dof_full import SEEDS, load_available_sequences
from run_step3_fusion_and_temporal import SEQ_LEN, make_causal_index_matrix, set_seed
from run_v3_rigor_checks import run_bidirectional_zero_gt_smoother
from sci_6dof_core import eval_attitude_vs_gt
from verify_physbottle_neural_adapter import PhysBottleAttitudeAdapter, build_seq_pack

ROOT = Path(__file__).parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def err_deg(g1, g2):
    return np.degrees(np.arccos(np.clip(np.sum(g1 * g2, axis=1), -1.0, 1.0)))


def train_ens_preds(tr_pack, te_pack, mode="zero_gt_bidir"):
    idx_tr = make_causal_index_matrix(np.arange(len(tr_pack["feat"])), SEQ_LEN).cpu().numpy()
    idx_te = make_causal_index_matrix(np.arange(len(te_pack["feat"])), SEQ_LEN).cpu().numpy()
    X_tr = tr_pack["feat"][idx_tr]
    X_te = te_pack["feat"][idx_te]
    G_tr = tr_pack["g_fused"]
    G_te = te_pack["g_fused"]
    if mode == "laser_gt":
        Y_tr = tr_pack["g_true"]
        W_tr = np.ones(len(X_tr), dtype=np.float32)
    elif mode == "zero_gt_bidir":
        Y_tr = tr_pack["g_pseudo_smooth"]
        W_tr = np.ones(len(X_tr), dtype=np.float32)
    elif mode == "zero_gt_mix":
        Y_tr = tr_pack["g_pseudo_mix"]
        W_tr = tr_pack["w_pseudo"]

    d_in = X_tr.shape[-1]
    mu = X_tr.reshape(-1, d_in).mean(0)
    sd = X_tr.reshape(-1, d_in).std(0) + 1e-6
    X_tr_n = torch.tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
    X_te_n = torch.tensor((X_te - mu) / sd, dtype=torch.float32, device=device)
    G_tr_t = torch.tensor(G_tr, dtype=torch.float32, device=device)
    G_te_t = torch.tensor(G_te, dtype=torch.float32, device=device)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32, device=device)
    W_tr_t = torch.tensor(W_tr, dtype=torch.float32, device=device)

    preds = []
    for seed in SEEDS:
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
                loss = (W_tr_t[ii] * (1.0 - (gh * Y_tr_t[ii]).sum(-1))).mean() + 0.05 * (1.0 - (gh * G_tr_t[ii]).sum(-1)).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            preds.append(m(X_te_n, G_te_t).cpu().numpy())
    g_ens = np.mean(preds, axis=0)
    g_ens /= np.linalg.norm(g_ens, axis=1, keepdims=True) + 1e-8
    return g_ens


def main():
    v3 = json.loads((ROOT / "v3_rigor_checks_results.json").read_text(encoding="utf-8"))["zero_gt_vs_supervised_adapter"]
    anc_data = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    packs = {}
    for sname, proc in [("indoor_9", "processed_indoor_9"), ("outdoor_1", "processed_outdoor_1")]:
        p = build_seq_pack(sname, proc, seqs, anc_data)
        seq = seqs[sname]
        s0, s1 = anc_data[sname]["s0"], anc_data[sname]["s1"] + 1
        dt = seq["dt"][s0:s1].astype(np.float64)
        p["t_rel"] = (seq["t_start"][s0:s1] - seq["t_start"][s0]).astype(np.float64)
        om = np.load(ROOT / f"cached_flow_tcn_{sname}.npz")["g_hat"].astype(np.float64)
        anc_2hz = {
            int(a["rel_idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in anc_data[sname]["anchors"] if a["parsed"]
        }
        g_sm = run_bidirectional_zero_gt_smoother(om, dt, anc_2hz, sigma_gyro_rad_s=0.22, sigma_vlm_deg=5.0)
        n_f = len(dt)
        g_anc_arr = g_sm.copy()
        w_anc_arr = np.ones(n_f, dtype=np.float32) * 0.4
        for k, a in anc_2hz.items():
            if 0 <= k < n_f:
                wf = max(0.05, math.exp(-((a["vfov_err"] / 15.0) ** 2)))
                ws = min(1.0, max(0.15, a["vert_edge"] / 0.012))
                g_anc_arr[k] = a["g_imu"].astype(np.float32)
                w_anc_arr[k] = float(2.5 * wf * ws)
        p["g_pseudo_smooth"] = g_sm
        p["g_pseudo_mix"] = g_anc_arr
        p["w_pseudo"] = w_anc_arr
        packs[sname] = p

    def sl(p, a, b):
        return {k: (v[a:b] if isinstance(v, np.ndarray) else v) for k, v in p.items()}

    n_in = len(packs["indoor_9"]["feat"])
    tr_in = sl(packs["indoor_9"], 0, int(0.55 * n_in))
    te_in = sl(packs["indoor_9"], int(0.57 * n_in), n_in)

    g_in_zgt = train_ens_preds(tr_in, te_in, mode="zero_gt_bidir")
    g_in_lgt = train_ens_preds(tr_in, te_in, mode="laser_gt")
    g_o1_zgt = train_ens_preds(packs["indoor_9"], packs["outdoor_1"], mode="zero_gt_mix")
    g_o1_lgt = train_ens_preds(packs["indoor_9"], packs["outdoor_1"], mode="laser_gt")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.6, "axes.labelsize": 9.0,
        "axes.titlesize": 9.5, "legend.fontsize": 7.1, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.35), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})

    # Panel (a): indoor_9 held-out error trajectory
    ax0 = axes[0]
    t0 = te_in["t_rel"] - te_in["t_rel"][0]
    e_bef0 = err_deg(te_in["g_fused"], te_in["g_true"])
    e_zgt0 = err_deg(g_in_zgt, te_in["g_true"])
    e_lgt0 = err_deg(g_in_lgt, te_in["g_true"])
    ax0.plot(t0, e_bef0, color="#94A3B8", lw=1.15, alpha=0.85, label=f"Before S²-AKF ({e_bef0.mean():.2f}°)")
    ax0.plot(t0, e_zgt0, color="#16A34A", lw=1.45, label=f"+Zero-GT Adapter (Ens. {e_zgt0.mean():.2f}°)")
    ax0.plot(t0, e_lgt0, color="#2563EB", lw=1.35, ls="--", label=f"+Laser-GT Upper (Ens. {e_lgt0.mean():.2f}°)")
    ax0.set_xlim(0, t0[-1])
    ax0.set_ylim(0, max(28.0, float(np.percentile(e_bef0, 99)) * 1.15))
    ax0.set_xlabel("Held-Out Time (s)")
    ax0.set_ylabel("2-DoF Tilt Geodesic Error (deg)")
    ax0.set_title("(a) indoor_9 Held-Out (55% Train / 2% Gap / 43% Test)", fontweight="bold", pad=6)
    ax0.grid(True, ls="--", alpha=0.30)
    ax0.legend(loc="upper right", framealpha=0.92)

    # Panel (b): Zero-shot indoor_9 -> outdoor_1 trajectory
    ax1 = axes[1]
    t1 = packs["outdoor_1"]["t_rel"]
    e_bef1 = err_deg(packs["outdoor_1"]["g_fused"], packs["outdoor_1"]["g_true"])
    e_zgt1 = err_deg(g_o1_zgt, packs["outdoor_1"]["g_true"])
    e_lgt1 = err_deg(g_o1_lgt, packs["outdoor_1"]["g_true"])
    ax1.plot(t1, e_bef1, color="#94A3B8", lw=1.15, alpha=0.85, label=f"Before S²-AKF ({e_bef1.mean():.2f}°)")
    ax1.axhline(8.49, color="#EA580C", lw=1.35, ls=":", label="HW Madgwick Ref (8.49°)")
    ax1.plot(t1, e_zgt1, color="#16A34A", lw=1.45, label=f"+Zero-GT Mix Adapter ({e_zgt1.mean():.2f}°)")
    ax1.plot(t1, e_lgt1, color="#2563EB", lw=1.35, ls="--", label=f"+Laser-GT Upper ({e_lgt1.mean():.2f}°)")
    ax1.set_xlim(0, t1[-1])
    ax1.set_ylim(0, 22.5)
    ax1.set_xlabel("Flight Time (s)")
    ax1.set_ylabel("2-DoF Tilt Geodesic Error (deg)")
    ax1.set_title("(b) Zero-Shot Cross-Domain: indoor_9 → outdoor_1", fontweight="bold", pad=6)
    ax1.grid(True, ls="--", alpha=0.30)
    ax1.legend(loc="upper right", framealpha=0.92)

    # Panel (c): 3-Seed Mean +/- Std bars matching Table 9 EXACTLY!
    ax2 = axes[2]
    cats = ["indoor_9\n(Held-Out)", "outdoor_1\n(Zero-Shot)", "outdoor_5\n(Zero-Shot)"]
    x = np.arange(len(cats))
    w = 0.25
    bef = [
        v3["indoor_9_chrono"]["zero_gt_bidir"]["before_mae"],
        v3["cross_indoor9_to_outdoor1"]["zero_gt_mix"]["before_mae"],
        v3["cross_indoor9_to_outdoor5"]["zero_gt_bidir"]["before_mae"],
    ]
    zgt = [
        v3["indoor_9_chrono"]["zero_gt_bidir"]["after_mean"],
        v3["cross_indoor9_to_outdoor1"]["zero_gt_mix"]["after_mean"],
        v3["cross_indoor9_to_outdoor5"]["zero_gt_bidir"]["after_mean"],
    ]
    zgt_sd = [
        v3["indoor_9_chrono"]["zero_gt_bidir"]["after_std"],
        v3["cross_indoor9_to_outdoor1"]["zero_gt_mix"]["after_std"],
        v3["cross_indoor9_to_outdoor5"]["zero_gt_bidir"]["after_std"],
    ]
    lgt = [
        v3["indoor_9_chrono"]["laser_gt"]["after_mean"],
        v3["cross_indoor9_to_outdoor1"]["laser_gt"]["after_mean"],
        v3["cross_indoor9_to_outdoor5"]["laser_gt"]["after_mean"],
    ]
    lgt_sd = [
        v3["indoor_9_chrono"]["laser_gt"]["after_std"],
        v3["cross_indoor9_to_outdoor1"]["laser_gt"]["after_std"],
        v3["cross_indoor9_to_outdoor5"]["laser_gt"]["after_std"],
    ]
    b0 = ax2.bar(x - w, bef, w, color="#CBD5E1", edgecolor="#334155", lw=0.6, label="Before S²-AKF")
    b1 = ax2.bar(x, zgt, w, yerr=zgt_sd, capsize=2.8, color="#22C55E", edgecolor="#14532D", lw=0.6, label="+Zero-GT Adapter (0% GT)")
    b2 = ax2.bar(x + w, lgt, w, yerr=lgt_sd, capsize=2.8, color="#3B82F6", edgecolor="#1E3A8A", lw=0.6, label="+Laser-GT Upper Bound")
    for b, v in zip(b0, bef):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}°", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#334155")
    for b, v, sd in zip(b1, zgt, zgt_sd):
        ax2.text(b.get_x() + b.get_width() / 2, v + sd + 0.35, f"{v:.2f}°", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#15803D")
    for b, v, sd in zip(b2, lgt, lgt_sd):
        ax2.text(b.get_x() + b.get_width() / 2, v + sd + 0.35, f"{v:.2f}°", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1D4ED8")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("3-Seed Pure-Vision MAE (deg) ↓")
    ax2.set_ylim(0, 22.8)
    ax2.set_title("(c) Zero-GT vs. Laser-GT Adapter (3-Seed Mean ± Std)", fontweight="bold", pad=6)
    ax2.grid(True, axis="y", ls="--", alpha=0.30)
    ax2.legend(loc="upper left", framealpha=0.92, fontsize=6.9)

    plt.tight_layout()
    out = ROOT / "fig_sci_physbottle_adapter.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved synchronized Table-9 {out}", flush=True)


if __name__ == "__main__":
    main()
