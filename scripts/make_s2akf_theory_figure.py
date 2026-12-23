"""Generate a crisp, publication-grade 300-DPI 2-panel theoretical verification figure
(fig_s2akf_theory_propositions.png) illustrating Propositions 2 & 3 of S^2-AKF:
  (a) Proposition 2: Exact Chordal vs Geodesic SLERP discrepancy & cubic bound O(e^3)
  (b) Proposition 3: Redescending NIS M-Estimator Influence Function psi(e) = K(e)*e
      compared against Linear KF (unbounded) and Huber (saturated) filters.
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.0, "axes.labelsize": 9.5,
        "axes.titlesize": 10.0, "legend.fontsize": 8.0, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), dpi=300)

    # --- Panel (a): Proposition 2 (Chordal vs Geodesic SLERP discrepancy) ---
    e_deg = np.linspace(0.0, 40.0, 401)
    e_rad = np.radians(e_deg)
    k_list = [(0.15, "#2563EB", "-"), (0.2113, "#DC2626", "-"), (0.35, "#0891B2", "--"), (0.50, "#16A34A", ":")]
    # Note: |K(1-K)(1-2K)| achieves exact global maximum at K = (3 - sqrt(3))/6 = 0.211325!
    for K, col, ls in k_list:
        theta_c = np.arctan2(K * np.sin(e_rad), (1.0 - K) + K * np.cos(e_rad))
        diff_deg = np.degrees(np.abs(theta_c - K * e_rad))
        lbl = f"K = {K:.2f} (max-coeff worst case)" if abs(K - 0.2113) < 1e-3 else (f"K = {K:.2f} (exact symmetry, 0°)" if K == 0.5 else f"K = {K:.2f}")
        ax1.plot(e_deg, diff_deg, color=col, ls=ls, lw=1.8 if abs(K - 0.2113) < 1e-3 else 1.4, label=lbl)

    # Cubic envelope (1/6) * (sqrt(3)/18) * e^3 = (sqrt(3)/108) * e^3
    cubic_env_deg = np.degrees((math.sqrt(3.0) / 108.0) * (e_rad ** 3))
    ax1.plot(e_deg, cubic_env_deg, color="#1E293B", ls="-.", lw=1.4, label=r"Leading Cubic Term $\frac{\sqrt{3}}{108} e^3$")

    ax1.axvline(15.0, color="#64748B", ls=":", lw=1.1)
    ax1.scatter([15.0], [0.0162], color="#DC2626", s=38, zorder=5)
    ax1.annotate("Operating regime ($e \\leq 15°$):\nmax gap = 0.016°\n(empirical 3-seq diff = 0.01°)",
                 xy=(15.0, 0.0162), xytext=(17.5, 0.14),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
                 fontsize=8.0, bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FCA5A5"))
    ax1.axvspan(0, 15.0, color="#DCFCE7", alpha=0.28)
    ax1.set_xlim(0, 40)
    ax1.set_ylim(-0.01, 0.36)
    ax1.set_xlabel("Spherical Innovation Angle $e_k$ (deg)")
    ax1.set_ylabel(r"Chordal vs. Exact SLERP Gap $|\theta_c - K_k e_k|$ (deg)")
    ax1.set_title("(a) Prop. 2: Cubic Equivalence of Closed-Form Chordal Update", fontweight="bold", pad=7)
    ax1.grid(True, ls="--", alpha=0.32)
    ax1.legend(loc="upper left", framealpha=0.92)

    # --- Panel (b): Proposition 3 (Redescending NIS Influence Function psi(e)) ---
    e_deg2 = np.linspace(0.0, 90.0, 451)
    e_rad2 = np.radians(e_deg2)
    P_ex = math.radians(1.0) ** 2
    R0 = math.radians(5.0) ** 2
    gamma = 3.0
    e_thresh_deg = math.degrees(gamma * math.sqrt(P_ex + R0))

    # 1. Standard Linear KF (no outlier gate): K = P / (P + R0)
    K_lin = P_ex / (P_ex + R0)
    psi_lin = np.degrees(K_lin * e_rad2)

    # 2. Huber-style M-estimator (R_eff ~ NIS^0.5 => K*e saturates)
    nis = (e_rad2 ** 2) / (P_ex + R0)
    R_hub = np.where(nis > gamma ** 2, R0 * np.sqrt(nis / (gamma ** 2)), R0)
    psi_hub = np.degrees((P_ex / (P_ex + R_hub)) * e_rad2)

    # 3. Proposed S^2-AKF NIS power-1.5 inflation (Redescending: psi(e) ~ e^-2 -> 0!)
    R_ours = np.where(nis > gamma ** 2, R0 * ((nis / (gamma ** 2)) ** 1.5), R0)
    psi_ours = np.degrees((P_ex / (P_ex + R_ours)) * e_rad2)

    ax2.plot(e_deg2, psi_lin, color="#94A3B8", ls="--", lw=1.6, label="Standard Linear KF (Unbounded Outlier Pull)")
    ax2.plot(e_deg2, psi_hub, color="#D97706", ls="-.", lw=1.6, label="Huber-Type Gate (Bounded Saturation)")
    ax2.plot(e_deg2, psi_ours, color="#DC2626", ls="-", lw=2.2, label=r"Proposed $S^2$-AKF (NIS$^{1.5}$, Redescending $\psi \to 0$)")

    ax2.axvline(e_thresh_deg, color="#2563EB", ls=":", lw=1.2)
    ax2.text(e_thresh_deg + 1.8, 2.05, f"NIS gate onset\n($\\gamma=3\\sigma \\approx {e_thresh_deg:.1f}°$)", color="#1D4ED8", fontsize=8.0)
    ax2.scatter([90.0], [psi_ours[-1]], color="#DC2626", s=38, zorder=5)
    ax2.annotate(f"90° VLM Hallucination:\nstate shift = {psi_ours[-1]:.3f}°\n(99.5% rejected)",
                 xy=(90.0, psi_ours[-1]), xytext=(52.0, 1.35),
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
                 fontsize=8.0, bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FCA5A5"))
    ax2.set_xlim(0, 92)
    ax2.set_ylim(-0.08, 3.6)
    ax2.set_xlabel("VLM Outlier Innovation Angle $e_k$ (deg)")
    ax2.set_ylabel(r"Single-Step State Update $\psi(e_k) = K_k e_k$ (deg)")
    ax2.set_title("(b) Prop. 3: Redescending M-Estimator Rejection of VLM Outliers", fontweight="bold", pad=7)
    ax2.grid(True, ls="--", alpha=0.32)
    ax2.legend(loc="upper left", framealpha=0.92)

    plt.tight_layout()
    out_png = ROOT / "fig_s2akf_theory_propositions.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
