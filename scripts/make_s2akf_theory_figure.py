"""Regenerated publication-grade 300-DPI 2-panel theoretical verification figure (v5 Major Revision):
  (a) Proposition 2 (Corrected Sign & Exact Bound):
      theta_c(K, e) - K*e = (1/6)*K*(1-K)*(2K-1)*e^3 + O(e^5).
      Global worst-case over all K in [0,1] and e <= 15 deg is 0.01655 deg at K* = 0.2120 / 0.7880 (< 0.0166 deg).
  (b) Proposition 3(b) (Redescending NIS^1.5 Rejection):
      Explicitly plots BOTH the SLERP linear proxy psi_slerp(e) = K(e)*e (0.0177 deg at 90 deg)
      AND the exact normalized chordal update angle theta_c(K(e), e) (0.0113 deg at 90 deg, 99.51% attenuation).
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
        "axes.titlesize": 10.0, "legend.fontsize": 7.8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), dpi=300)

    # --- Panel (a): Proposition 2 (Signed & Exact Chordal vs Geodesic SLERP discrepancy) ---
    e_deg = np.linspace(0.0, 40.0, 401)
    e_rad = np.radians(e_deg)
    k_list = [
        (0.2120, "#DC2626", "-", "K = 0.212 (exact worst case, neg. sign)"),
        (0.7880, "#2563EB", "--", "K = 0.788 (symmetric worst case, pos. sign)"),
        (0.3500, "#0891B2", "-.", "K = 0.350"),
        (0.5000, "#16A34A", ":", "K = 0.500 (exact symmetry, 0°)"),
    ]
    for K, col, ls, lbl in k_list:
        theta_c = np.arctan2(K * np.sin(e_rad), (1.0 - K) + K * np.cos(e_rad))
        diff_deg = np.degrees(np.abs(theta_c - K * e_rad))
        ax1.plot(e_deg, diff_deg, color=col, ls=ls, lw=1.9 if abs(K - 0.212) < 1e-3 else 1.45, label=lbl)

    # Leading cubic envelope |(1/6)*K*(1-K)*(2K-1)*e^3| <= (sqrt(3)/108)*e^3
    cubic_env_deg = np.degrees((math.sqrt(3.0) / 108.0) * (e_rad ** 3))
    ax1.plot(e_deg, cubic_env_deg, color="#1E293B", ls="-.", lw=1.25, alpha=0.85,
             label=r"Cubic Envelope $\frac{\sqrt{3}}{108} e^3$ (signed: $\frac{K(1-K)(2K-1)}{6}e^3$)")

    exact_15 = 0.016545
    ax1.axvline(15.0, color="#64748B", ls=":", lw=1.1)
    ax1.scatter([15.0], [exact_15], color="#DC2626", s=40, zorder=5)
    ax1.annotate(
        "Normal regime ($e \\leq 15°$):\nexact max $|\\theta_c - K_k e_k| = 0.01655°$\n(strict bound $< 0.0166°$ over all $K \\in [0,1]$)",
        xy=(15.0, exact_15), xytext=(16.5, 0.145),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FCA5A5"),
    )
    ax1.axvspan(0, 15.0, color="#DCFCE7", alpha=0.28)
    ax1.set_xlim(0, 40)
    ax1.set_ylim(-0.01, 0.36)
    ax1.set_xlabel("Spherical Innovation Angle $e_k$ (deg)")
    ax1.set_ylabel(r"Chordal vs. Exact SLERP Gap $|\theta_c - K_k e_k|$ (deg)")
    ax1.set_title("(a) Prop. 2: Third-Order Chordal-vs.-SLERP Bound", fontweight="bold", pad=7)
    ax1.grid(True, ls="--", alpha=0.32)
    ax1.legend(loc="upper left", framealpha=0.92)

    # --- Panel (b): Proposition 3(b) (SLERP proxy vs Exact Chordal Shift) ---
    e_deg2 = np.linspace(0.0, 90.0, 451)
    e_rad2 = np.radians(e_deg2)
    P_ex = math.radians(1.0) ** 2
    R0 = math.radians(5.0) ** 2
    gamma = 3.0
    e_thresh_deg = math.degrees(gamma * math.sqrt(P_ex + R0))

    K_lin = P_ex / (P_ex + R0)
    psi_lin = np.degrees(K_lin * e_rad2)
    nis = (e_rad2 ** 2) / (P_ex + R0)
    R_hub = np.where(nis > gamma ** 2, R0 * np.sqrt(nis / (gamma ** 2)), R0)
    psi_hub = np.degrees((P_ex / (P_ex + R_hub)) * e_rad2)

    R_ours = np.where(nis > gamma ** 2, R0 * ((nis / (gamma ** 2)) ** 1.5), R0)
    K_ours = P_ex / (P_ex + R_ours)
    psi_slerp = np.degrees(K_ours * e_rad2)
    theta_chord = np.degrees(np.arctan2(K_ours * np.sin(e_rad2), (1.0 - K_ours) + K_ours * np.cos(e_rad2)))

    ax2.plot(e_deg2, psi_lin, color="#94A3B8", ls="--", lw=1.55, label="Linear KF (Unbounded Pull, 3.46° at 90°)")
    ax2.plot(e_deg2, psi_hub, color="#D97706", ls="-.", lw=1.55, label="Huber-Type Gate (Bounded Saturation)")
    ax2.plot(e_deg2, psi_slerp, color="#7F1D1D", ls="--", lw=1.55, label=r"$S^2$-AKF SLERP Proxy $K_k e_k$ (0.0177° at 90°)")
    ax2.plot(e_deg2, theta_chord, color="#DC2626", ls="-", lw=2.2, label=r"$S^2$-AKF Exact Chordal $\theta_c(K_k, e_k)$ (0.0113° at 90°)")

    ax2.axvline(e_thresh_deg, color="#2563EB", ls=":", lw=1.2)
    ax2.text(e_thresh_deg + 1.8, 1.95, f"NIS gate onset\n($\\gamma=3\\sigma \\approx {e_thresh_deg:.1f}°$)", color="#1D4ED8", fontsize=7.9)
    ax2.scatter([90.0, 90.0], [psi_slerp[-1], theta_chord[-1]], color=["#7F1D1D", "#DC2626"], s=36, zorder=5)
    ax2.annotate(
        f"90° VLM Hallucination:\nExact chordal shift = {theta_chord[-1]:.4f}°\n(SLERP proxy = {psi_slerp[-1]:.4f}°, 99.5% attenuation)",
        xy=(90.0, theta_chord[-1]), xytext=(43.0, 1.25),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec="#FCA5A5"),
    )
    ax2.set_xlim(0, 92)
    ax2.set_ylim(-0.08, 3.65)
    ax2.set_xlabel("VLM Outlier Innovation Angle $e_k$ (deg)")
    ax2.set_ylabel("Single-Step Angular Update (deg)")
    ax2.set_title(r"(b) Prop. 3(b): Redescending NIS$^{1.5}$ Outlier Attenuation", fontweight="bold", pad=7)
    ax2.grid(True, ls="--", alpha=0.32)
    ax2.legend(loc="upper left", framealpha=0.92)

    plt.tight_layout()
    out_png = ROOT / "fig_s2akf_theory_propositions.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(ROOT / "measurement_latex/figures/fig2_theory_propositions.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved updated Prop 2/3 figure -> {out_png}")


if __name__ == "__main__":
    main()
