<div align="center">

# PhysBottle-DualRate

**Asynchronous Dual-Rate Spherical Adaptive Kalman Filtering with Explicit 2-DoF Visual Gravity Anchors for High-Dynamic Tilt Measurement**

[![Target Journal](https://img.shields.io/badge/Target%20Journal-Measurement%20(Elsevier)-005A9C.svg)](#citation)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](requirements.txt)
[![PyTorch 2.8 / CUDA 12.8](https://img.shields.io/badge/PyTorch-2.8%20%7C%20CUDA%2012.8-EE4C2C.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Yong Zhang**<sup>1,\*</sup>, **Yujia Xin**<sup>2</sup>, **Yuan Wang**<sup>3</sup>

<sup>1</sup>School of Electronic Information Engineering, Rizhao Polytechnic University, Rizhao, Shandong 276800, China (`steelofcn@gmail.com`)  
<sup>2</sup>Qufu Normal University, Rizhao, Shandong 276800, China (`yujia@qfnu.edu.cn`)  
<sup>3</sup>Shandong Water Conservancy Vocational College, Rizhao, Shandong 276800, China (`17854111585@163.com`)  
<sup>*</sup>Corresponding author

</div>

---

## Overview

<p align="center">
  <img src="assets/fig1_architecture.png" alt="PhysBottle-DualRate Architecture" width="100%">
</p>

**PhysBottle-DualRate** is a model-agnostic asynchronous dual-rate measurement framework for low-drift **2-DoF gravity tilt estimation** (roll & pitch) under sustained high-dynamic maneuvers—without relying on hardware accelerometers or brittle high-dimensional visual feature regression.

### Key Highlights
- **Explicit 2-DoF Physical Bottleneck Interface:** Constrains zero-shot upstream gravity predictions (plug-and-play compatible with [Puffin-World-Caption](https://arxiv.org/abs/2609.04196) or [GeoCalib](https://github.com/cvg/GeoCalib)) to calibrated unit gravity vectors $\mathbf{g}_{\text{vlm}} \in \mathbb{S}^2$, mitigating cross-domain overfitting of 5,120-d appearance embeddings while remaining immune to high-$G$ linear acceleration.
- **Closed-Form Asynchronous $S^2$-AKF with Causal OOSM Re-Propagation (CPU P50 0.076 ms):** Fuses sparse visual gravity anchors ($0.25$–$2.0\ \text{Hz}$) with plug-and-play high-rate angular velocities ($10$–$30\ \text{Hz}$ optical flow or MEMS gyroscope) via three GT-free physical gates (vFoV self-consistency, vertical-structure density, and redescending $\text{NIS}^{1.5}$ variance inflation) and a general multi-anchor out-of-sequence measurement (OOSM) ring buffer ($\Delta t_{\max}=2.5\ \text{s}$).
- **Verified Theoretical Properties:**
  1. *Proposition 1:* First-order tangent-space isotropic covariance equivalence ($S^2$-EKF) under isotropic noise and small-step $\mathrm{SO}(3)$ linearization.
  2. *Proposition 2:* Exact third-order chordal-vs.-SLERP expansion $\theta_c(K,e) - Ke = \frac{1}{6}K(1-K)(2K-1)e^3 + O(e^5)$ with strict global bound $|\theta_c - Ke| \le 0.01655^\circ < 0.0166^\circ$ over all $K \in [0, 1]$ for $e \le 15^\circ$.
  3. *Proposition 3:* Compact-interval strict Riccati contraction ($L = [R_{\max}/(Q_{\max}+R_{\max})]^2 < 1$) guaranteeing an asymptotic covariance upper bound and redescending outlier attenuation ($0.0113^\circ$ exact chordal shift at a $90^\circ$ outlier; $99.51\%$ attenuation vs. linear chordal; SLERP proxy $0.0177^\circ$).
- **Scoped Downstream Deployment Extensions:**
  - **PhysBottle-Adapter (30.5K, sustained GPU 521.1 FPS / CPU 544.8 FPS):** Causal pure-physics spherical residual adapter trained under strict split-first temporal isolation (offline bidirectional teacher restricted exclusively to the 55% training prefix, 0% GT), achieving `4.92° ± 0.07°` (ens. `4.91°`) on held-out `indoor_9` and `7.33° ± 0.02°` (ens. `7.30°`) zero-shot on `outdoor_1`.
  - **EdgeGravityNet (3.22M, 32.8 MB, sustained `batch=1` GPU 96.9 FPS [mean 10.32 ms] / CPU 40.1 FPS):** Target-camera GT-free self-distillation using only 244–1,022 unlabeled frames resolves **85%–92%** of cross-FoV degradation across $29.1^\circ$–$99.1^\circ$ lenses ($516\times$ parameter compression; $118.2\times$ faster vs. Puffin `batch=8` amortized 1.22 s/fr; $33.6\times$ faster vs. GeoCalib `batch=1` 346.7 ms/fr).

---

## Cross-Platform Benchmark Summary (4 Platforms · 11 Sequences · 16,006 GT Frames)

Evaluated without target-dataset hyperparameter tuning under explicitly separated **Blind-Init (0% GT, un-double-counted $k_0$)** and **GT-Aligned Init (diagnostic reference)** protocols (uniform single-prior $\sigma_\omega \in \{0.02, 0.025, 0.03\}\ \text{rad/s}$ sensitivity audited in `v6_final_checks.json`):

| Platform & Motion | Sequences (Frames / Dur.) | HW VQF (2023) | HW Madgwick | Gyro Open-Loop (0 Hz Vis) | Ours Pure-Vision (Al. / Bl.) | Ours VI $S^2$-AKF (Al. / Bl.) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **UZH-FPV** (High-$G$ Racing, $99^\circ$) | 3 seqs (2,376 / 89.0 s) | 8.35° (500 Hz) | 6.85° | 2.10° | 11.21° / 11.53° (−49.6%) | **1.66°** / 5.05° (0.25 Hz) · **1.76° / 4.63°** (0.50 Hz) |
| **EuRoC MAV** (Blur/Dark, $59.7^\circ$) | 3 seqs (7,403 / 370.0 s) | 1.24° (200 Hz) | 2.35° | 3.01° | 5.37° / 5.40° (−82.7%) | **1.44° / 1.53°** (1.0 Hz) |
| **KITTI Raw** (Urban Driving, $29.1^\circ$) | 3 seqs (1,179 / 121.7 s) | 3.06° | 3.39° | 0.17° *(survey)* | **0.99° / 1.05°** (−91.7%) | **0.45° / 0.74°** (GeoCalib) · 0.68° / 1.30° (Puffin) |
| **TUM-VI** (Handheld AR, $195^\circ\to 90^\circ$) | 2 seqs (5,048 / 252.3 s) | 1.02° (200 Hz) | 1.94° | 2.17° | 15.94° / 15.96° (−71.4%) | **0.88° / 0.92°** (GeoCalib) · 1.94° / 2.03° (Puffin) |

### Key Rigor & Application Highlights
- **True Linear Acceleration High-$G$ Overload ($\|\mathbf{a}_{\text{lin}}\|_2 \ge 3\ \text{m/s}^2$, UZH $n=1{,}133$):** **`1.73°`** (95% block-bootstrap CI `[1.55°, 1.90°]`) vs. `10.85° [9.48°, 12.13°]` for 6-axis VQF (**$6.3\times$ lower**) and `7.47° [6.60°, 8.33°]` for Madgwick.
- **Causal Multi-Anchor / Out-of-Order OOSM Replay:** Rescues delayed TUM-VI GeoCalib (`0.35 s` native: `2.63°` naive → **`0.88°`**; `1.22 s` stress test: `3.38°` → **`0.89°`**; jittered out-of-order arrivals `0.2–1.8 s`: **`0.88°`**) and TUM-VI Puffin (`1.22 s` native: `2.32°` → **`1.97°`**).
- **Semi-Physical Offline IMU Fault Backup:** `6/6` (**100%**) event-level recall, `0.000–0.300 s` detection latency, `0.199–0.400 s` recovery latency, `0.00 FA/min` on EuRoC `V1_02` (`0.26%–0.46%` frame FPR) and `1` transient event on agile UZH `indoor_9` (`1.61%–2.14%` frame FPR).

---

## Repository Structure

```text
PhysBottle-DualRate/
├── core/               # Closed-form S^2-AKF filter, rotational flow, zoned Flow-TCN, 30.5K PhysBottle-Adapter
├── benchmarks/         # 4-platform evaluation harnesses, VQF/GeoCalib, and v3/v4/v5/v6 rigor audits
│   └── data_prep/      # Dataset download & Kalibr rectification scripts
├── distillation/       # GT-free offline teacher labeling & target-camera EdgeGravityNet self-distillation
├── applications/       # Virtual IMU synthesis, semi-physical fault backup, high-G analysis, real-time edge inference
├── scripts/            # Publication figure generators (incl. Fig. 1/2/5/11 v5) & canonical JSON audit suite
├── results_json/       # Complete canonical JSON evaluation logs (incl. v5_major_revision_audits.json & v6_final_checks.json)
└── assets/             # Architecture overview diagram
```

---

## Quick Start & Reproducibility Provenance

- **Reference Environment:** NVIDIA RTX 3070 Laptop GPU (8 GB), Python 3.11, PyTorch 2.8, CUDA 12.8, fixed seeds `{20261216, 42, 123}`.
- **Upstream Checkpoints:** `Puffin-World-Caption` (1.66B FP16) and `GeoCalib` (ECCV 2024, 28.9M).

### 1. Environment Installation
```bash
conda create -n physbottle python=3.11 -y
conda activate physbottle
pip install -r requirements.txt
```

### 2. Verify All Paper Metrics from Archived Canonical JSON Logs (< 1 s)
```bash
python scripts/audit_canonical_results.py
```

### 3. Reproduce Benchmarks, Major-Revision Audits & Figures
```bash
# Core cross-platform benchmarks (Tables 3-10)
python benchmarks/run_sci_6dof_full.py                     # Table 3: UZH 6-axis diagnosis
python benchmarks/run_sci_dual_rate_full.py                # Table 4: UZH Leica 6-DoF
python benchmarks/run_phase1_ablations_and_multiseed.py    # Table 5: Ablations & SLERP
python benchmarks/run_v3_rigor_checks.py                   # Blind-Init & Adapter reference
python benchmarks/run_v4_diagnostics.py                    # Table 6: All-phase rate audit
python benchmarks/run_euroc_cross_dataset.py               # Table 8: EuRoC MAV
python benchmarks/run_kitti_3seq_eval.py                   # Table 9: KITTI Raw + 10 s blackout
python benchmarks/run_tumvi_handheld_eval.py               # Table 10: TUM-VI 4th platform

# Major-revision rigor audits (Tables 3, 4, 6, 7, 12 & Figs. 2, 5, 11)
python benchmarks/run_v5_major_revision_audits.py          # Prop 2/3, OOSM, split-isolated Adapter,
                                                           # ±1-frame sync, NIS coverage, equal-pull,
                                                           # true linear-accel block-bootstrap, event faults
python benchmarks/run_v6_final_checks.py                   # Uniform sigma_w, sustained throughput, OOO-OOSM

# Target-camera self-distillation & regenerated figures
python distillation/distill_target_cameras_euroc_kitti.py  # Table 11: EdgeGravityNet cross-FoV
python scripts/make_s2akf_theory_figure.py                 # Fig. 2 (corrected Prop. 2 & exact chordal Prop. 3b)
python scripts/fix_fig_adapter_v5.py                       # Fig. 5 (split-first isolated Adapter)
python scripts/make_fig11_true_lin_accel_v5.py             # Fig. 11 (true linear accel + 95% block-bootstrap CI)
```

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{zhang2026physbottle,
  title   = {Asynchronous Dual-Rate Spherical Adaptive Kalman Filtering with Explicit 2-DoF Visual Gravity Anchors for High-Dynamic Tilt Measurement},
  author  = {Zhang, Yong and Xin, Yujia and Wang, Yuan},
  journal = {Measurement},
  year    = {2026}
}
```
