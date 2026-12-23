<div align="center">

# PhysBottle-DualRate

**Explicit 2-DoF Physical Bottleneck and Asynchronous Dual-Rate $S^2$-AKF Manifold Filtering for High-Dynamic Gravity Tilt Estimation and Virtual IMU Sensing**

[![Target Journal](https://img.shields.io/badge/Target%20Journal-Measurement%20(Elsevier)-005A9C.svg)](#citation)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Yong Zhang**<sup>1,\*,†</sup>, **Yujia Xin**<sup>2,†</sup>, **Yuan Wang**<sup>3</sup>

<sup>1</sup>School of Electronic Information Engineering, Rizhao Polytechnic University, Rizhao, Shandong 276800, China (`steelofcn@gmail.com`)  
<sup>2</sup>Qufu Normal University, Rizhao, Shandong 276800, China (`yujia@qfnu.edu.cn`)  
<sup>3</sup>Shandong Water Conservancy Vocational College, Rizhao, Shandong 276800, China (`17854111585@163.com`)  
<sup>†</sup>Co-first authors (contributed equally) · <sup>*</sup>Corresponding author

</div>

---

## Overview

<p align="center">
  <img src="assets/fig1_architecture.png" alt="PhysBottle-DualRate Architecture" width="100%">
</p>

**PhysBottle-DualRate** is a unified, model-agnostic visual–inertial manifold estimation framework for low-drift **2-DoF gravity tilt estimation** (roll & pitch) and **6-axis virtual IMU sensing** under sustained high-dynamic maneuvers—without relying on hardware accelerometers or brittle high-dimensional visual feature regression.

### Key Highlights
- **Explicit 2-DoF Physical Bottleneck Interface:** Constrains zero-shot foundation-model outputs (plug-and-play compatible with [Puffin-World-Caption](https://arxiv.org/abs/2609.04196) or [GeoCalib](https://github.com/cvg/GeoCalib)) to calibrated unit gravity vectors $\mathbf{g}_{\text{vlm}} \in \mathbb{S}^2$, curbing cross-domain overfitting of 5,120-d appearance embeddings while remaining inherently immune to high-$G$ linear acceleration.
- **Closed-Form Asynchronous Dual-Rate $S^2$-AKF ($<0.05\ \text{ms}$):** Fuses sparse visual gravity anchors ($0.25$–$2.0\ \text{Hz}$) with plug-and-play high-rate angular velocities ($10$–$30\ \text{Hz}$ calibrated rotational optical flow, zoned Flow-TCN, or MEMS gyroscope) via three zero-GT physical gates (vFoV self-consistency, vertical structure density, and redescending $\text{NIS}^{1.5}$ variance inflation).
- **Formal Theoretical Guarantees:**
  1. *Proposition 1:* Exact equivalence to a $2\times 2$ linearized tangent-space Kalman filter ($S^2$-EKF) under isotropic noise.
  2. *Proposition 2:* $O(e^3)$ chordal-vs.-SLERP equivalence ($\le 0.0162^\circ$ single-step gap for $e \le 15^\circ$).
  3. *Proposition 3:* Compact-interval strict Riccati contraction ($L = [R_{\max}/(Q_{\max}+R_{\max})]^2 < 1$) and redescending outlier rejection ($0.018^\circ$ single-step shift under a $90^\circ$ outlier).
- **Zero-GT Downstream Deployment Extensions:**
  - **PhysBottle-Adapter (30.5K, 1.81 ms / 553 FPS):** Causal pure-physics spherical residual adapter trained solely on offline bidirectional $S^2$-AKF pseudo-targets ($0\%$ GT), cutting pure-vision tilt errors by **14%–32%**.
  - **EdgeGravityNet (3.22M, 32.8 MB, 96.6 FPS GPU / 41.5 FPS CPU):** Target-camera zero-GT self-distillation using only 244–1,022 unlabeled frames eliminates **85%–92%** of cross-FoV degradation across $29.1^\circ$–$99.1^\circ$ cameras ($516\times$ parameter compression, $118\times$ speedup over the 1.66B teacher, $33.5\times$ faster than GeoCalib).

---

## Cross-Platform Zero-Retuning Benchmark Summary (4 Platforms · 11 Sequences · 16,006 GT Frames)

All core $S^2$-AKF parameters ($\sigma_{\text{vlm}}=5^\circ$, $\sigma_f=15^\circ$, $\rho_0=0.012$, $\gamma=3.0$) are held **strictly identical** across all four heterogeneous platforms with **zero target-platform retuning**:

| Platform & Motion | Sequences (Frames / Dur.) | HW VQF (2023) | HW Madgwick | Gyro Open-Loop (0 Hz Vis) | Ours Pure-Vision (Zero-IMU) | Ours VI $S^2$-AKF (Accel-Free) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **UZH-FPV** (High-$G$ Racing, $99^\circ$) | 3 seqs (2,376 / 89.0 s) | 8.35° (500 Hz) | 6.85° | 2.10° | 11.21° (Adap. 4.87°/7.33°) | **1.66°** (0.25 Hz) / **1.76°** (0.5 Hz) |
| **EuRoC MAV** (Blur/Dark, $59.7^\circ$) | 3 seqs (7,403 / 370.0 s) | 1.24° (200 Hz) | 2.35° | 3.01° | 5.37° (Fixed 4.50°) | **1.44°** (1 Hz, Blind 1.53°) |
| **KITTI Raw** (Urban Driving, $29.1^\circ$) | 3 seqs (1,179 / 121.7 s) | 3.06° | 3.39° | 0.17° *(survey)* | **0.99°** (Blind **1.05°**) | **0.68°** (Puffin) / **0.45°** (GeoCalib) |
| **TUM-VI** (Handheld AR, $195^\circ\to 90^\circ$) | 2 seqs (5,048 / 252.3 s) | 1.02° (200 Hz) | 1.94° | 2.17° | 15.94° (-71.4% vs Flow) | **0.88°** (GeoCalib, Blind **0.92°**) |

### Engineering & Edge Highlights
- **High-$G$ Overload ($\ge 3\ \text{m/s}^2$):** `2.1°` (Ours Accel-Free VI) vs. `16.0°` (VQF, **$7.5\times$ lower**) and `8.5°` (Madgwick).
- **Semi-Physical IMU Fault Backup:** `96.3%–100.0%` fault recall with `0.26%–2.14%` FPR across 8 s bus blackouts, vibration clipping, and $+1.2\ \text{rad/s}$ acoustic gyroscope bias injection.
- **Target-Camera Zero-GT Self-Distillation (96.6 FPS GPU / 41.5 FPS CPU):**
  - EuRoC `V1_02_medium` ($59.7^\circ$): `22.88° → 2.60°` single-frame, **`0.94° ± 0.04°`** VI (2 Hz, beats 200 Hz VQF `1.25°`).
  - KITTI `drive_0009` ($29.1^\circ$, 244 unlabeled frames): `20.39° → 1.70°` single-frame, **`1.13° ± 0.03°`** pure-vision zero-IMU ($3.4\times$ lower than onboard VQF `3.88°`).

---

## Repository Structure

```text
PhysBottle-DualRate/
├── core/               # Closed-form S^2-AKF filter, rotational flow, zoned Flow-TCN, 30.5K PhysBottle-Adapter
├── benchmarks/         # 4-platform evaluation harnesses (UZH-FPV, EuRoC, KITTI, TUM-VI), VQF/GeoCalib, rigor audits
│   └── data_prep/      # Dataset download & Kalibr rectification scripts
├── distillation/       # Zero-GT offline teacher labeling & target-camera EdgeGravityNet self-distillation
├── applications/       # Virtual IMU synthesis, semi-physical fault backup, high-G analysis, real-time edge inference
├── scripts/            # Publication figure generators & canonical JSON verification suite
├── results_json/       # Complete canonical JSON evaluation logs for 100% transparent metric verification
└── assets/             # Architecture overview diagram
```

---

## Quick Start

### 1. Environment Installation
```bash
conda create -n physbottle python=3.11 -y
conda activate physbottle
pip install -r requirements.txt
```

### 2. Verify All Reported Paper Metrics from Canonical JSON Logs (< 1 s)
Every number reported in Tables 3–12 and Supplementary Table S1 can be audited directly against the archived canonical JSON logs:
```bash
python scripts/audit_canonical_results.py
```

### 3. Reproduce Benchmarks & Downstream Extensions
1. **Prepare datasets** (UZH-FPV, EuRoC MAV, KITTI Raw, TUM-VI) using the scripts in `benchmarks/data_prep/`.
2. **Extract zero-shot visual gravity anchors** via frozen Puffin-World-Caption (`benchmarks/extract_puffin_world_2hz_anchors.py`) or GeoCalib (`benchmarks/benchmark_geocalib_vs_puffin.py`).
3. **Run cross-platform evaluations:**
   ```bash
   python benchmarks/run_sci_6dof_full.py                # Table 3: UZH 6-axis diagnosis
   python benchmarks/run_sci_dual_rate_full.py           # Table 4: UZH Leica 6-DoF
   python benchmarks/run_phase1_ablations_and_multiseed.py # Table 5: Ablations & SLERP
   python benchmarks/run_v3_rigor_checks.py              # Blind-Init, Zero-GT Adapter, Prop 2/3
   python benchmarks/run_v4_diagnostics.py               # Table 6: All-phase rate audit & intervention
   python benchmarks/run_euroc_cross_dataset.py          # Table 8: EuRoC MAV
   python benchmarks/run_kitti_3seq_eval.py              # Table 9: KITTI Raw + 10 s blackout
   python benchmarks/run_tumvi_handheld_eval.py          # Table 10: TUM-VI 4th platform
   ```
4. **Target-camera zero-GT self-distillation & applications:**
   ```bash
   python distillation/distill_target_cameras_euroc_kitti.py # Table 11: 96.6 FPS cross-FoV student
   python applications/demo1_video_to_virtual_imu.py         # Fig. S1: Virtual IMU synthesis
   python applications/demo2_imu_fault_visual_backup.py      # Fig. 10: Semi-physical fault backup
   python applications/demo3_accel_free_highg_analysis.py    # Fig. 11: High-G overload stratification
   ```

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{zhang2026physbottle,
  title   = {Explicit 2-DoF Physical Bottleneck and Asynchronous Dual-Rate {$S^2$}-AKF Manifold Filtering for High-Dynamic Gravity Tilt Estimation and Virtual IMU Sensing},
  author  = {Zhang, Yong and Xin, Yujia and Wang, Yuan},
  journal = {Measurement (Submitted)},
  year    = {2026},
  url     = {https://github.com/steelofcn-blip/PhysBottle-DualRate}
}
```

## License

This project is released under the [MIT License](LICENSE). Third-party datasets (UZH-FPV, EuRoC MAV, KITTI Raw, TUM-VI) and pretrained models (Puffin-World-Caption, GeoCalib) remain subject to their respective licenses.
