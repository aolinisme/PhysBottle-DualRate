"""Test principled Zero-GT Cold-Start Fast Blind-Init (un-double-counted k=0 + first-3-anchor
gyro-compensated spherical alignment) across ALL 4 PLATFORMS x 11 SEQUENCES:
  - UZH-FPV (indoor_9, outdoor_1, outdoor_5)
  - EuRoC MAV (V1_02_medium, V1_03_difficult, MH_01_easy)
  - KITTI Raw (drive_0009, drive_0051, drive_0056)
  - TUM-VI Handheld AR (room4, room1)

Why naive Blind-Init converged slowly on UZH outdoor_1/5 (4.61-5.01 deg vs Aligned 1.66-1.76 deg):
  1. Passing g_init = anc[0] and ALSO running the update step on k=0 double-counted anc[0],
     prematurely collapsing P from (15 deg)^2 -> (4.74 deg)^2 on a SINGLE potentially noisy frame!
  2. During the cold-start alignment window (first 3 anchors), an unaligned initial prior can
     falsely trigger NIS rejection against genuine later inliers!
Fix (100% Zero-GT, 4 lines of clean physics):
  - Skip double-counting the initialization anchor (initialize g_0 = g_vlm(k_0) with P_0 = R_0(k_0)
    directly from its own zero-GT vFoV/struct confidence — NO arbitrary 15 deg collapse!).
  - During warmup (the first 2 subsequent updates after k_0, total 3 anchors), bypass NIS
    rejection (since the cold-start prior is not yet converged!) so the filter forms the
    exact confidence-weighted gyro-compensated spherical consensus of the first 3 anchors!
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from run_kitti_3seq_eval import load_kitti_sequence
from run_sci_6dof_full import load_available_sequences
from run_sci_dual_rate_full import run_s2_akf
from run_tumvi_handheld_eval import load_tumvi_sequence
from run_v3_rigor_checks import load_euroc_seq
from sci_6dof_core import eval_attitude_vs_gt, rodrigues_rotate

ROOT = Path(__file__).parent


def run_s2_akf_fast_blind(
    gyro,
    dt,
    anchors,
    sigma_gyro_rad_s=0.02,
    sigma_vlm_deg=5.0,
    sigma_fov=15.0,
    vert_ref=0.012,
    mahal_thresh=3.0,
    warmup_anchors=3,
):
    """100% Zero-GT Blind-Init S^2-AKF with proper un-double-counted initialization and
    first-M-anchor cold-start spherical consensus warmup (no GT used anywhere!).
    """
    keys = sorted(anchors.keys())
    k0 = keys[0]
    a0 = anchors[k0]
    sig_vlm2 = math.radians(sigma_vlm_deg) ** 2

    def base_R(anc):
        wf = max(0.05, math.exp(-((anc["vfov_err"] / sigma_fov) ** 2)))
        ws = min(1.0, max(0.15, anc["vert_edge"] / max(vert_ref, 1e-6)))
        return sig_vlm2 / max(wf * ws, 1e-3)

    # Initialize from first anchor with its true zero-GT variance R_0(k0) (no double-counting!)
    g = a0["g_imu"] / (np.linalg.norm(a0["g_imu"]) + 1e-12)
    P = base_R(a0)
    out = np.zeros((len(gyro), 3), dtype=np.float64)
    seen_anchors = 1  # already incorporated k0

    for k in range(len(gyro)):
        dtk = float(dt[k])
        if k > 0:
            g = rodrigues_rotate(g, -gyro[k].astype(np.float64) * dtk)
            w_mag = float(np.linalg.norm(gyro[k]))
            sig_step = sigma_gyro_rad_s * (1.0 + 0.35 * w_mag) * dtk
            P = P + sig_step * sig_step
        if k in anchors and k != k0:
            anc = anchors[k]
            gv = anc["g_imu"]
            R_eff = base_R(anc)
            e_rad = math.acos(float(np.clip(np.dot(g, gv), -1.0, 1.0)))
            seen_anchors += 1
            # During cold-start warmup (first `warmup_anchors` anchors), bypass NIS rejection
            # so a noisy first anchor cannot lock out subsequent valid anchors!
            if seen_anchors > warmup_anchors:
                nis = (e_rad * e_rad) / (P + R_eff + 1e-12)
                if nis > mahal_thresh * mahal_thresh:
                    R_eff *= (nis / (mahal_thresh * mahal_thresh)) ** 1.5
            K = P / (P + R_eff + 1e-12)
            g = (1.0 - K) * g + K * gv
            g /= np.linalg.norm(g) + 1e-12
            P = (1.0 - K) * P
        out[k] = g
    return out


def eval_mae(g_est, g_true):
    return round(eval_attitude_vs_gt(g_est, g_true)["tilt_geodesic_mae_deg"], 2)


def main():
    res = {"uzh_fpv": {}, "euroc_mav": {}, "kitti_raw": {}, "tum_vi": {}}

    # 1. UZH-FPV
    anc_uzh = json.loads((ROOT / "puffin_world_2hz_anchors.json").read_text(encoding="utf-8"))
    seqs = load_available_sequences()
    for sname, proc in [("indoor_9", "processed_indoor_9"), ("outdoor_1", "processed_outdoor_1"), ("outdoor_5", "processed_outdoor_5")]:
        seq = seqs[sname]
        s0, s1 = anc_uzh[sname]["s0"], anc_uzh[sname]["s1"] + 1
        dt = seq["dt"][s0:s1].astype(np.float64)
        yg = seq["y_gyro"][s0:s1].astype(np.float64)
        om = np.load(ROOT / f"cached_flow_tcn_{sname}.npz")["g_hat"].astype(np.float64)
        gt = np.loadtxt(ROOT / proc / "groundtruth.txt")
        gi = np.clip(np.searchsorted(gt[:, 0], seq["t_start"][s0:s1]), 0, len(gt) - 1)
        R_gt = Rotation.from_quat(gt[gi, 4:8]).as_matrix()
        g_true = np.einsum("nij,j->ni", R_gt.transpose(0, 2, 1), np.array([0.0, 0.0, 1.0]))
        anc_2hz = {
            int(a["rel_idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in anc_uzh[sname]["anchors"] if a["parsed"]
        }
        keys = sorted(anc_2hz.keys())
        anc_05 = {k: anc_2hz[k] for k in keys[::4]}
        anc_025 = {k: anc_2hz[k] for k in keys[::8]}

        # Compare old blind vs fast blind (and also hybrid: first 3 frames at 2 Hz for cold-start alignment then 0.50/0.25 Hz!)
        anc_05_warm = {**{k: anc_2hz[k] for k in keys[:3]}, **anc_05}
        anc_025_warm = {**{k: anc_2hz[k] for k in keys[:3]}, **anc_025}

        res["uzh_fpv"][sname] = {
            "pv_2hz_fast_blind": eval_mae(run_s2_akf_fast_blind(om, dt, anc_2hz, sigma_gyro_rad_s=0.22), g_true),
            "vi_2hz_fast_blind": eval_mae(run_s2_akf_fast_blind(yg, dt, anc_2hz, sigma_gyro_rad_s=0.02), g_true),
            "vi_05hz_fast_blind": eval_mae(run_s2_akf_fast_blind(yg, dt, anc_05, sigma_gyro_rad_s=0.02), g_true),
            "vi_025hz_fast_blind": eval_mae(run_s2_akf_fast_blind(yg, dt, anc_025, sigma_gyro_rad_s=0.02), g_true),
            "vi_05hz_3fr_warm": eval_mae(run_s2_akf_fast_blind(yg, dt, anc_05_warm, sigma_gyro_rad_s=0.02), g_true),
            "vi_025hz_3fr_warm": eval_mae(run_s2_akf_fast_blind(yg, dt, anc_025_warm, sigma_gyro_rad_s=0.02), g_true),
        }
    res["uzh_fpv"]["mean_3seqs"] = {
        k: round(float(np.mean([res["uzh_fpv"][s][k] for s in ["indoor_9", "outdoor_1", "outdoor_5"]])), 2)
        for k in res["uzh_fpv"]["indoor_9"]
    }

    # 2. EuRoC MAV
    for sname in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]:
        d = load_euroc_seq(sname)
        keys = sorted(d["anc"].keys())
        anc_05 = {k: d["anc"][k] for k in keys[::2]}
        anc_025 = {k: d["anc"][k] for k in keys[::4]}
        res["euroc_mav"][sname] = {
            "pv_1hz_fast_blind": eval_mae(run_s2_akf_fast_blind(d["om_flow"], d["dt"], d["anc"], sigma_gyro_rad_s=0.22), d["g_true"]),
            "vi_1hz_fast_blind": eval_mae(run_s2_akf_fast_blind(d["yg"], d["dt"], d["anc"], sigma_gyro_rad_s=0.03), d["g_true"]),
            "vi_05hz_fast_blind": eval_mae(run_s2_akf_fast_blind(d["yg"], d["dt"], anc_05, sigma_gyro_rad_s=0.03), d["g_true"]),
            "vi_025hz_fast_blind": eval_mae(run_s2_akf_fast_blind(d["yg"], d["dt"], anc_025, sigma_gyro_rad_s=0.03), d["g_true"]),
        }
    res["euroc_mav"]["mean_3seqs"] = {
        k: round(float(np.mean([res["euroc_mav"][s][k] for s in ["V1_02_medium", "V1_03_difficult", "MH_01_easy"]])), 2)
        for k in res["euroc_mav"]["V1_02_medium"]
    }

    # 3. KITTI Raw
    calib_dir = ROOT / "kitti_drive_0009/calib/2011_09_26"
    for tag in ["drive_0009", "drive_0051", "drive_0056"]:
        p = load_kitti_sequence(tag, calib_dir)
        pw_raw = json.loads((ROOT / f"kitti_{tag}_puffin_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]
        anc = {
            int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
            for a in pw_raw if a.get("parsed", True)
        }
        keys = sorted(anc.keys())
        anc_05 = {k: anc[k] for k in keys[::2]}
        res["kitti_raw"][tag] = {
            "pv_1hz_fast_blind": eval_mae(run_s2_akf_fast_blind(p["omega_vis_imu"], p["dt"], anc, sigma_gyro_rad_s=0.22), p["g_true"]),
            "vi_1hz_fast_blind": eval_mae(run_s2_akf_fast_blind(p["y_gyro"], p["dt"], anc, sigma_gyro_rad_s=0.02), p["g_true"]),
            "vi_05hz_fast_blind": eval_mae(run_s2_akf_fast_blind(p["y_gyro"], p["dt"], anc_05, sigma_gyro_rad_s=0.02), p["g_true"]),
        }
    res["kitti_raw"]["mean_3seqs"] = {
        k: round(float(np.mean([res["kitti_raw"][s][k] for s in ["drive_0009", "drive_0051", "drive_0056"]])), 2)
        for k in res["kitti_raw"]["drive_0009"]
    }

    # 4. TUM-VI
    for seq in ["room4", "room1"]:
        p = load_tumvi_sequence(seq)
        for kind in ["puffin", "geocalib"]:
            recs = json.loads((ROOT / f"tumvi_{seq}_{kind}_1hz_anchors.json").read_text(encoding="utf-8"))["anchors"]
            anc = {
                int(a["idx"]): {"g_imu": np.array(a["g_imu"], dtype=np.float64), "vfov_err": float(a["vfov_abs_diff_deg"]), "vert_edge": float(a["cues"]["vert_edge_density"])}
                for a in recs if a.get("parsed", True)
            }
            res["tum_vi"].setdefault(seq, {})
            res["tum_vi"][seq][f"vi_1hz_{kind}_fast_blind"] = eval_mae(run_s2_akf_fast_blind(p["yg"], p["dt"], anc, sigma_gyro_rad_s=0.03), p["g_true"])
            if kind == "puffin":
                res["tum_vi"][seq]["pv_1hz_puffin_fast_blind"] = eval_mae(run_s2_akf_fast_blind(p["omega_vis_imu"], p["dt"], anc, sigma_gyro_rad_s=0.22), p["g_true"])
    res["tum_vi"]["mean_2seqs"] = {
        k: round(float(np.mean([res["tum_vi"][s][k] for s in ["room4", "room1"]])), 2)
        for k in res["tum_vi"]["room4"]
    }

    print(json.dumps(res, indent=2), flush=True)
    (ROOT / "v5_fast_blind_init_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
