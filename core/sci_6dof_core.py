"""Core physics-guided 6-DoF virtual IMU models, losses, and SO(3)/S^2 attitude filter.

Includes:
1. `PhysicsAccelLoss`: explicit decomposition into unit specific-force direction (cosine loss
   on S^2, thrust-scale invariant) + magnitude SmoothL1 + reconstructed 3D vector SmoothL1.
2. `PhysAccelMLP` & `PhysAccelTCN`: decoupled direction (S^2 unit vector) + magnitude heads.
3. `Joint6DoFMLP` & `Joint6DoFTCN`: coupled 6-axis baseline (for ablation proving decoupling gain).
4. `rodrigues_rotate` & `run_complementary_attitude_filter`: exact singularity-free S^2
   gravity-vector complementary filter for Roll/Pitch tracking & 5s/10s IMU outage recovery.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from run_step3_fusion_and_temporal import CausalTCNBlock


# ---------------- Physics-Decomposed Accelerometer Heads ----------------
class PhysAccelMLP(nn.Module):
    """Predicts unit specific-force direction d_hat in S^2 and magnitude m_hat > 0."""
    def __init__(self, d_flow: int, d_vis: int = 0, init_mag: float = 10.5):
        super().__init__()
        self.has_flow = d_flow > 0
        self.has_vis = d_vis > 0
        in_dim = 0
        if self.has_flow:
            self.flow_enc = nn.Sequential(
                nn.Linear(d_flow, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            in_dim += 64
        if self.has_vis:
            self.vis_enc = nn.Sequential(
                nn.Linear(d_vis, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(192, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            in_dim += 64
        self.shared = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.dir_head = nn.Linear(64, 3)
        self.mag_head = nn.Linear(64, 1)
        self.register_buffer("init_mag", torch.tensor(float(init_mag)))
        # Initialize direction head bias toward +z (level hover)
        nn.init.zeros_(self.dir_head.bias)
        with torch.no_grad():
            self.dir_head.bias[2] = 1.0
        nn.init.zeros_(self.mag_head.bias)

    def forward(self, *xs):
        parts = []
        idx = 0
        if self.has_flow:
            parts.append(self.flow_enc(xs[idx]))
            idx += 1
        if self.has_vis:
            parts.append(self.vis_enc(xs[idx]))
        h = self.shared(torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0])
        d_raw = self.dir_head(h)
        d_hat = F.normalize(d_raw, p=2, dim=-1, eps=1e-6)
        m_hat = F.softplus(self.mag_head(h) + self.init_mag)
        return d_hat, m_hat.squeeze(-1)


class PhysAccelTCN(nn.Module):
    """Causal multi-frame TCN predicting unit specific-force direction d_hat in S^2 & magnitude m_hat."""
    def __init__(self, d_flow: int, d_vis: int = 0, ch: int = 128, init_mag: float = 10.5):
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
        self.shared = nn.Sequential(
            nn.LayerNorm(ch),
            nn.Linear(ch, 64),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.dir_head = nn.Linear(64, 3)
        self.mag_head = nn.Linear(64, 1)
        self.register_buffer("init_mag", torch.tensor(float(init_mag)))
        nn.init.zeros_(self.dir_head.bias)
        with torch.no_grad():
            self.dir_head.bias[2] = 1.0
        nn.init.zeros_(self.mag_head.bias)

    def forward(self, *xs):
        parts = []
        idx = 0
        if self.has_flow:
            parts.append(self.flow_proj(xs[idx]))
            idx += 1
        if self.has_vis:
            parts.append(self.vis_proj(xs[idx]))
        seq = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        h = self.in_conv(seq.transpose(1, 2))
        h = self.blocks(h)[:, :, -1]
        h = self.shared(h)
        d_hat = F.normalize(self.dir_head(h), p=2, dim=-1, eps=1e-6)
        m_hat = F.softplus(self.mag_head(h) + self.init_mag)
        return d_hat, m_hat.squeeze(-1)


class PhysicsAccelLoss(nn.Module):
    """Combined S^2 cosine direction loss + magnitude SmoothL1 + vector SmoothL1."""
    def __init__(self, w_dir: float = 4.0, w_mag: float = 0.25, w_vec: float = 0.5):
        super().__init__()
        self.w_dir = w_dir
        self.w_mag = w_mag
        self.w_vec = w_vec

    def forward(self, d_hat: torch.Tensor, m_hat: torch.Tensor, a_gt: torch.Tensor):
        m_gt = torch.linalg.norm(a_gt, dim=-1).clamp_min(1e-6)
        d_gt = a_gt / m_gt.unsqueeze(-1)
        # Cosine direction loss: 1 - cos(theta)
        cos = (d_hat * d_gt).sum(dim=-1).clamp(-1.0, 1.0)
        loss_dir = (1.0 - cos).mean()
        loss_mag = F.smooth_l1_loss(m_hat, m_gt, beta=1.0)
        a_hat = d_hat * m_hat.unsqueeze(-1)
        loss_vec = F.smooth_l1_loss(a_hat, a_gt, beta=1.0)
        return self.w_dir * loss_dir + self.w_mag * loss_mag + self.w_vec * loss_vec


class Joint6DoFTCN(nn.Module):
    """Coupled 6-axis baseline predicting [gyro_x/y/z, accel_x/y/z] from a shared trunk."""
    def __init__(self, d_flow: int, d_vis: int = 0, ch: int = 128):
        super().__init__()
        self.has_flow = d_flow > 0
        self.has_vis = d_vis > 0
        in_dim = 0
        if self.has_flow:
            self.flow_proj = nn.Sequential(nn.Linear(d_flow, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.1))
            in_dim += 64
        if self.has_vis:
            self.vis_proj = nn.Sequential(
                nn.Linear(d_vis, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.35),
                nn.Linear(192, 64), nn.LayerNorm(64), nn.GELU(),
            )
            in_dim += 64
        self.in_conv = nn.Conv1d(in_dim, ch, kernel_size=1)
        self.blocks = nn.Sequential(
            CausalTCNBlock(ch, kernel_size=3, dilation=1, dropout=0.2),
            CausalTCNBlock(ch, kernel_size=3, dilation=2, dropout=0.2),
            CausalTCNBlock(ch, kernel_size=3, dilation=4, dropout=0.2),
        )
        self.head = nn.Sequential(nn.LayerNorm(ch), nn.Linear(ch, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 6))

    def forward(self, *xs):
        parts = []
        idx = 0
        if self.has_flow:
            parts.append(self.flow_proj(xs[idx]))
            idx += 1
        if self.has_vis:
            parts.append(self.vis_proj(xs[idx]))
        seq = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        h = self.blocks(self.in_conv(seq.transpose(1, 2)))[:, :, -1]
        return self.head(h)


# ---------------- Downstream S^2 Complementary Attitude Filter ----------------
def rodrigues_rotate(v: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v by rotation vector rotvec (axis * angle in rad)."""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        return v.copy()
    k = rotvec / angle
    c = np.cos(angle)
    s = np.sin(angle)
    return v * c + np.cross(k, v) * s + k * (np.dot(k, v) * (1.0 - c))


def gravity_to_roll_pitch_deg(g_unit: np.ndarray):
    """Convert unit gravity vector(s) in FLU body frame to (roll_deg, pitch_deg)."""
    gx, gy, gz = g_unit[..., 0], g_unit[..., 1], g_unit[..., 2]
    roll = np.degrees(np.arctan2(gy, gz))
    pitch = np.degrees(np.arctan2(-gx, np.sqrt(gy * gy + gz * gz) + 1e-12))
    return roll, pitch


def run_complementary_attitude_filter(
    gyro: np.ndarray,
    accel: np.ndarray,
    dt: np.ndarray,
    beta: float = 0.04,
    g_init: np.ndarray = None,
) -> np.ndarray:
    """Singularity-free S^2 gravity-vector complementary filter.

    gyro: (N, 3) rad/s, accel: (N, 3) m/s^2 (or unit direction), dt: (N,) s.
    Returns g_est: (N, 3) unit gravity vector trajectory in body frame.
    """
    n = len(gyro)
    a_norm = np.linalg.norm(accel, axis=1, keepdims=True) + 1e-8
    a_unit = accel / a_norm
    g_est = np.zeros((n, 3), dtype=np.float64)
    g = (a_unit[0] if g_init is None else g_init / (np.linalg.norm(g_init) + 1e-8)).astype(np.float64)
    for k in range(n):
        # World gravity rotates by -omega*dt in body frame
        g_pred = rodrigues_rotate(g, -gyro[k].astype(np.float64) * float(dt[k]))
        if beta > 0.0:
            g = (1.0 - beta) * g_pred + beta * a_unit[k].astype(np.float64)
        else:
            g = g_pred
        g = g / (np.linalg.norm(g) + 1e-12)
        g_est[k] = g
    return g_est


def eval_attitude_vs_gt(g_est: np.ndarray, g_gt: np.ndarray):
    cos = np.clip(np.sum(g_est * g_gt, axis=1), -1.0, 1.0)
    geodesic_deg = np.degrees(np.arccos(cos))
    r_est, p_est = gravity_to_roll_pitch_deg(g_est)
    r_gt, p_gt = gravity_to_roll_pitch_deg(g_gt)
    # Wrap angular diff to [-180, 180]
    dr = (r_est - r_gt + 180.0) % 360.0 - 180.0
    dp = (p_est - p_gt + 180.0) % 360.0 - 180.0
    return {
        "tilt_geodesic_mae_deg": float(geodesic_deg.mean()),
        "tilt_geodesic_rmse_deg": float(np.sqrt((geodesic_deg ** 2).mean())),
        "tilt_geodesic_p90_deg": float(np.percentile(geodesic_deg, 90)),
        "roll_rmse_deg": float(np.sqrt((dr ** 2).mean())),
        "pitch_rmse_deg": float(np.sqrt((dp ** 2).mean())),
        "roll_mae_deg": float(np.abs(dr).mean()),
        "pitch_mae_deg": float(np.abs(dp).mean()),
    }


def eval_imu_outage_windows(
    gyro_gt: np.ndarray,
    accel_gt: np.ndarray,
    gyro_pred: np.ndarray,
    accel_pred: np.ndarray,
    dt: np.ndarray,
    t_start: np.ndarray,
    g_gt_traj: np.ndarray,
    outage_sec: float = 5.0,
    stride_frames: int = 40,
    beta_virtual: float = 0.04,
):
    """Simulate sudden IMU blackouts of `outage_sec` seconds starting every `stride_frames`.

    Before blackout: filter has exact ground-truth gravity state g_gt_traj[start-1].
    During blackout: only virtual IMU (gyro_pred, accel_pred) is available.
    Returns mean-during-outage and end-of-outage geodesic tilt error (deg) across all windows.
    """
    n = len(dt)
    mean_errs = []
    end_errs = []
    roll_rmses = []
    pitch_rmses = []
    for s in range(10, n - 50, stride_frames):
        t_end_target = t_start[s] + outage_sec
        e = int(np.searchsorted(t_start, t_end_target))
        if e >= n or e - s < 20:
            continue
        g_init = g_gt_traj[s - 1]
        g_virt = run_complementary_attitude_filter(
            gyro_pred[s:e], accel_pred[s:e], dt[s:e], beta=beta_virtual, g_init=g_init
        )
        m = eval_attitude_vs_gt(g_virt, g_gt_traj[s:e])
        cos_end = float(np.clip(np.dot(g_virt[-1], g_gt_traj[e - 1]), -1.0, 1.0))
        mean_errs.append(m["tilt_geodesic_mae_deg"])
        end_errs.append(float(np.degrees(np.arccos(cos_end))))
        roll_rmses.append(m["roll_rmse_deg"])
        pitch_rmses.append(m["pitch_rmse_deg"])
    return {
        "outage_sec": float(outage_sec),
        "n_windows": int(len(mean_errs)),
        "during_tilt_mae_deg": float(np.mean(mean_errs)),
        "end_tilt_mae_deg": float(np.mean(end_errs)),
        "end_tilt_p90_deg": float(np.percentile(end_errs, 90)),
        "during_roll_rmse_deg": float(np.mean(roll_rmses)),
        "during_pitch_rmse_deg": float(np.mean(pitch_rmses)),
    }
