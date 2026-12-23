"""Step 2: Complete frame-timestamp-IMU alignment audit & canonical split export.

Checks:
1. Row-by-row identity between raw `left_images.txt` in zip, `processed/left_frame_imu_windows.csv`,
   and feature arrays (`radio`, `puffin_base`, `flow`).
2. Official Kalibr `camchain-imucam-*.yaml` `timeshift_cam_imu` and `T_cam_imu`.
3. Empirical time-shift sweep [-60 ms, +60 ms] (2 ms step) using optical flow -> gyro
   (both raw flow and flow/dt) to verify the exact sign and magnitude of timeshift.
4. Frame interval (`dt`) anomalies, dropped frames, and IMU sample counts per window.
5. Independent verification of `puffin_mlp_predictions.csv` against handover doc numbers.
6. Exports frozen `canonical_split_indoor_forward_3.npz` and `step2_alignment_audit.json`.
"""
import csv
import glob
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
ZIP_PATH = ROOT / "indoor_forward_3_snapdragon_with_gt.zip"
WIN_CSV = ROOT / "processed/left_frame_imu_windows.csv"
IMU_CSV = ROOT / "processed/imu.csv"
OUT_JSON = ROOT / "step2_alignment_audit.json"
OUT_NPZ = ROOT / "canonical_split_indoor_forward_3.npz"


def read_kalibr_yaml():
    yamls = list((ROOT / "calib/indoor_forward_calib_snapdragon").glob("camchain-imucam-*.yaml"))
    assert len(yamls) == 1, f"Expected 1 camchain-imucam yaml, found {yamls}"
    text = yamls[0].read_text(encoding="utf-8")
    timeshift = None
    in_cam0 = False
    for line in text.splitlines():
        if line.strip().startswith("cam0:"):
            in_cam0 = True
        elif line.strip().startswith("cam1:"):
            in_cam0 = False
        if in_cam0 and "timeshift_cam_imu:" in line:
            timeshift = float(line.split(":")[1].strip())
            break
    return str(yamls[0]), timeshift, text


def main():
    # 1. Read raw left_images.txt from zip
    with ZipFile(ZIP_PATH) as z:
        raw_frames = []
        for line in z.read("left_images.txt").decode().splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            raw_frames.append((int(parts[0]), float(parts[1]), parts[2]))

    with WIN_CSV.open(newline="") as f:
        win_rows = list(csv.DictReader(f))

    with IMU_CSV.open(newline="") as f:
        imu_rows = list(csv.DictReader(f))

    imu_t = np.array([float(r["timestamp_s"]) for r in imu_rows], dtype=np.float64)
    gyro = np.array([[float(r[k]) for k in ("gyro_x", "gyro_y", "gyro_z")] for r in imu_rows], dtype=np.float32)

    # Row-by-row exact alignment check
    mismatches = []
    skipped_frame_ids = []
    for i, row in enumerate(win_rows):
        fid = int(row["frame_id"])
        t0 = float(row["t_start_s"])
        t1 = float(row["t_end_s"])
        img_name = Path(row["image_path"]).name
        raw_fid, raw_t0, raw_path0 = raw_frames[i]
        raw_fid1, raw_t1, raw_path1 = raw_frames[i + 1]
        if fid != i or fid != raw_fid:
            skipped_frame_ids.append((i, fid, raw_fid))
        if img_name != Path(raw_path0).name:
            mismatches.append((i, "image_name", img_name, raw_path0))
        if abs(t0 - raw_t0) > 1e-7 or abs(t1 - raw_t1) > 1e-7:
            mismatches.append((i, "timestamp", (t0, t1), (raw_t0, raw_t1)))

    # Check feature arrays alignment
    radio_g = np.load(ROOT / "radio_frame_features.npy")
    puffin_g = np.load(ROOT / "puffin_base_frame_features.npy")
    n = min(len(win_rows), len(radio_g) - 1)  # 2550 (pairs 0->1 .. 2549->2550)
    assert len(raw_frames) == 2552
    assert len(win_rows) == 2551
    assert len(radio_g) == 2551 and len(puffin_g) == 2551
    assert n == 2550

    t_start = np.array([float(r["t_start_s"]) for r in win_rows[:n]], dtype=np.float64)
    t_end = np.array([float(r["t_end_s"]) for r in win_rows[:n]], dtype=np.float64)
    dt = t_end - t_start

    # Check if CSV gyro_mean equals raw (shift=0)
    csv_gyro = np.array([[float(r[k]) for k in ("gyro_x_mean", "gyro_y_mean", "gyro_z_mean")] for r in win_rows[:n]], dtype=np.float32)

    # 2. Kalibr calibration check
    yaml_path, timeshift_cam_imu, yaml_text = read_kalibr_yaml()
    calibrated_shift = -timeshift_cam_imu  # t_cam = t_imu - timeshift_cam_imu

    def aggregate_imu(shift_s: float):
        st = imu_t + shift_s
        y = np.zeros((n, 3), dtype=np.float32)
        counts = np.zeros(n, dtype=np.int32)
        for i in range(n):
            l, r = np.searchsorted(st, [t_start[i], t_end[i]])
            counts[i] = r - l
            if r > l:
                y[i] = gyro[l:r].mean(axis=0)
        return y, counts

    y_raw, cnt_raw = aggregate_imu(0.0)
    y_cal, cnt_cal = aggregate_imu(calibrated_shift)
    y_opp, cnt_opp = aggregate_imu(-calibrated_shift)

    csv_vs_raw_max_diff = float(np.abs(csv_gyro - y_raw).max())
    cal_vs_raw_mae = float(np.abs(y_cal - y_raw).mean())
    cal_vs_raw_max = float(np.abs(y_cal - y_raw).max())
    cal_vs_opp_mae = float(np.abs(y_cal - y_opp).mean())

    # Canonical split (exact match with previous scripts)
    train_end, val_end, gap = int(0.60 * n), int(0.80 * n), 30
    train_idx = np.arange(0, train_end - gap)
    val_idx = np.arange(train_end + gap, val_end - gap)
    test_idx = np.arange(val_end + gap, n)

    # 3. Empirical time-shift sweep with Farneback optical flow (both raw flow and flow/dt)
    bf = np.load(ROOT / "baseline_features.npz")
    flow = bf["flow"][:n].astype(np.float32)
    flow_rate = (flow / np.clip(dt[:, None], 1e-3, None)).astype(np.float32)

    sweep_ms = list(range(-60, 62, 2))
    sweep_results = []
    for ms in sweep_ms:
        ys, _ = aggregate_imu(ms / 1000.0)
        row_out = {"shift_ms": ms}
        for tag, feat in [("flow_raw", flow), ("flow_per_sec", flow_rate)]:
            sc = StandardScaler().fit(feat[train_idx])
            xt, xv = sc.transform(feat[train_idx]), sc.transform(feat[val_idx])
            best_v = float("inf")
            for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
                m = Ridge(alpha=alpha, solver="lsqr").fit(xt, ys[train_idx])
                v = float(np.abs(ys[val_idx] - m.predict(xv)).mean())
                if v < best_v:
                    best_v = v
            # Also compute Pearson correlation between -flow_x (horizontal flow) and gyro_y, flow_y and gyro_x/z
            corr_fx = [float(np.corrcoef(feat[:, 0], ys[:, ax])[0, 1]) for ax in range(3)]
            corr_fy = [float(np.corrcoef(feat[:, 1], ys[:, ax])[0, 1]) for ax in range(3)]
            row_out[f"{tag}_val_mae"] = best_v
            row_out[f"{tag}_max_abs_corr_fx"] = max(abs(c) for c in corr_fx)
            row_out[f"{tag}_max_abs_corr_fy"] = max(abs(c) for c in corr_fy)
        sweep_results.append(row_out)

    best_raw_flow_shift = min(sweep_results, key=lambda d: d["flow_raw_val_mae"])
    best_rate_flow_shift = min(sweep_results, key=lambda d: d["flow_per_sec_val_mae"])

    # Also compute exact 3-shift evaluation (raw=0, calibrated=+16.685ms, opposite=-16.685ms)
    three_shift_eval = {}
    for sname, sval in [("raw_0ms", 0.0), ("calibrated_plus16.685ms", calibrated_shift), ("opposite_minus16.685ms", -calibrated_shift)]:
        ys, cnts = aggregate_imu(sval)
        sc = StandardScaler().fit(flow[train_idx])
        xt, xv, xe = sc.transform(flow[train_idx]), sc.transform(flow[val_idx]), sc.transform(flow[test_idx])
        best = min(
            ((float(np.abs(ys[val_idx] - Ridge(alpha=a, solver="lsqr").fit(xt, ys[train_idx]).predict(xv)).mean()), a)
             for a in [0.1, 1.0, 10.0, 100.0, 1000.0]),
            key=lambda z: z[0],
        )
        m = Ridge(alpha=best[1], solver="lsqr").fit(xt, ys[train_idx])
        ptest = m.predict(xe)
        # Same for flow_rate
        sc2 = StandardScaler().fit(flow_rate[train_idx])
        xt2, xv2, xe2 = sc2.transform(flow_rate[train_idx]), sc2.transform(flow_rate[val_idx]), sc2.transform(flow_rate[test_idx])
        best2 = min(
            ((float(np.abs(ys[val_idx] - Ridge(alpha=a, solver="lsqr").fit(xt2, ys[train_idx]).predict(xv2)).mean()), a)
             for a in [0.1, 1.0, 10.0, 100.0, 1000.0]),
            key=lambda z: z[0],
        )
        m2 = Ridge(alpha=best2[1], solver="lsqr").fit(xt2, ys[train_idx])
        ptest2 = m2.predict(xe2)
        three_shift_eval[sname] = {
            "shift_s": sval,
            "zero_imu_windows": int((cnts == 0).sum()),
            "min_imu_count": int(cnts.min()),
            "flow_raw_val_mae": best[0],
            "flow_raw_test_mae": float(np.abs(ys[test_idx] - ptest).mean()),
            "flow_rate_val_mae": best2[0],
            "flow_rate_test_mae": float(np.abs(ys[test_idx] - ptest2).mean()),
        }

    # 4. Frame interval (dt) and image blur statistics for all n=2550 pairs
    blur_laplacian = np.zeros(n, dtype=np.float32)
    brightness_mean = np.zeros(n, dtype=np.float32)
    for i in range(n):
        p0 = ROOT / "processed" / win_rows[i]["image_path"]
        img = cv2.imread(str(p0), cv2.IMREAD_GRAYSCALE)
        blur_laplacian[i] = float(cv2.Laplacian(img, cv2.CV_64F).var())
        brightness_mean[i] = float(img.mean())

    dt_ms = dt * 1000.0
    abnormal_dt_mask = dt_ms > 50.0
    dt_stats = {
        "min_ms": float(dt_ms.min()),
        "p05_ms": float(np.percentile(dt_ms, 5)),
        "median_ms": float(np.median(dt_ms)),
        "mean_ms": float(dt_ms.mean()),
        "p95_ms": float(np.percentile(dt_ms, 95)),
        "p99_ms": float(np.percentile(dt_ms, 99)),
        "max_ms": float(dt_ms.max()),
        "count_gt_40ms": int((dt_ms > 40.0).sum()),
        "count_gt_50ms": int((dt_ms > 50.0).sum()),
        "count_gt_80ms": int((dt_ms > 80.0).sum()),
        "count_gt_100ms": int((dt_ms > 100.0).sum()),
        "count_gt_50ms_in_train": int((dt_ms[train_idx] > 50.0).sum()),
        "count_gt_50ms_in_val": int((dt_ms[val_idx] > 50.0).sum()),
        "count_gt_50ms_in_test": int((dt_ms[test_idx] > 50.0).sum()),
        "top10_longest_dt": [
            {"frame_id": int(idx), "dt_ms": float(dt_ms[idx]), "imu_count_cal": int(cnt_cal[idx])}
            for idx in np.argsort(dt_ms)[-10:][::-1]
        ],
    }

    # 5. Re-verify handover doc numbers from puffin_mlp_predictions.csv
    with (ROOT / "puffin_mlp_predictions.csv").open(newline="") as f:
        prows = list(csv.DictReader(f))
    p_fids = np.array([int(r["frame_id"]) for r in prows])
    p_true = np.array([[float(r[k]) for k in ("true_x", "true_y", "true_z")] for r in prows], dtype=np.float32)
    p_pred = np.array([[float(r[k]) for k in ("pred_x", "pred_y", "pred_z")] for r in prows], dtype=np.float32)
    handover_true_match = float(np.abs(p_true - y_cal[p_fids]).max())
    diff = p_pred - p_true
    abs_err = np.abs(diff)
    s_mae = abs_err.mean(axis=1)
    vec_err = np.linalg.norm(diff, axis=1)
    gt_norm = np.linalg.norm(p_true, axis=1)

    handover_groups = {}
    for gname, mask in [
        ("stationary_lt_0.05", gt_norm < 0.05),
        ("slow_0.05_0.25", (gt_norm >= 0.05) & (gt_norm < 0.25)),
        ("medium_0.25_0.75", (gt_norm >= 0.25) & (gt_norm < 0.75)),
        ("fast_ge_0.75", gt_norm >= 0.75),
    ]:
        handover_groups[gname] = {
            "n": int(mask.sum()),
            "mae": float(abs_err[mask].mean()),
            "median_mae": float(np.median(s_mae[mask])),
            "p90_mae": float(np.percentile(s_mae[mask], 90)),
            "frac_lt_0.1": float((s_mae[mask] < 0.1).mean()),
            "frac_lt_0.2": float((s_mae[mask] < 0.2).mean()),
            "axis_mae": [float(v) for v in abs_err[mask].mean(axis=0)],
            "axis_bias": [float(v) for v in diff[mask].mean(axis=0)],
            "pred_mean": [float(v) for v in p_pred[mask].mean(axis=0)],
            "vec_err_mean": float(vec_err[mask].mean()),
        }

    handover_verify = {
        "n_test": int(len(prows)),
        "frame_id_range": [int(p_fids[0]), int(p_fids[-1])],
        "matches_canonical_test_idx": bool(np.array_equal(p_fids, test_idx)),
        "max_diff_vs_recomputed_y_cal": handover_true_match,
        "overall_mae": float(abs_err.mean()),
        "overall_rmse": float(np.sqrt((diff ** 2).mean())),
        "axis_mae": [float(v) for v in abs_err.mean(axis=0)],
        "axis_bias": [float(v) for v in diff.mean(axis=0)],
        "vec_err_mean": float(vec_err.mean()),
        "vec_err_median": float(np.median(vec_err)),
        "vec_err_p90": float(np.percentile(vec_err, 90)),
        "groups": handover_groups,
    }

    # 6. Also check spatial 2x2 Farneback optical flow (for richer flow comparison in Step 3!)
    # Wait: let's compute 2x2 grid optical flow (32 dims) + global 8 dims here and store in canonical NPZ!
    flow_grid_2x2 = np.zeros((n, 32), dtype=np.float32)
    for i in range(n):
        p0 = ROOT / "processed" / win_rows[i]["image_path"]
        p1 = ROOT / "processed" / win_rows[i + 1]["image_path"]
        a = cv2.resize(cv2.imread(str(p0), cv2.IMREAD_GRAYSCALE), (160, 120))
        b = cv2.resize(cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE), (160, 120))
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 15, 2, 5, 1.2, 0)
        # 2x2 quadrants: TL, TR, BL, BR (60x80 each) -> 8 stats per quadrant = 32 dims
        quads = [fl[:60, :80], fl[:60, 80:], fl[60:, :80], fl[60:, 80:]]
        vec = []
        for q in quads:
            vec.extend([
                q[..., 0].mean(), q[..., 1].mean(),
                np.median(q[..., 0]), np.median(q[..., 1]),
                q[..., 0].std(), q[..., 1].std(),
                np.abs(q[..., 0]).mean(), np.abs(q[..., 1]).mean(),
            ])
        flow_grid_2x2[i] = vec

    # Save canonical frozen dataset split
    np.savez_compressed(
        OUT_NPZ,
        frame_ids=np.arange(n, dtype=np.int32),
        t_start_s=t_start,
        t_end_s=t_end,
        dt_s=dt.astype(np.float32),
        imu_count_cal=cnt_cal,
        y_raw=y_raw,
        y_cal=y_cal,
        y_opp=y_opp,
        flow_8d=flow,
        flow_8d_rate=flow_rate,
        flow_32d_grid2x2=flow_grid_2x2,
        flow_32d_grid2x2_rate=(flow_grid_2x2 / np.clip(dt[:, None], 1e-3, None)).astype(np.float32),
        blur_laplacian=blur_laplacian,
        brightness_mean=brightness_mean,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        purge_frames=np.array(gap, dtype=np.int32),
        timeshift_cam_imu_s=np.array(timeshift_cam_imu, dtype=np.float64),
    )

    report = {
        "sequence": "indoor_forward_3_snapdragon_with_gt",
        "raw_left_images_count": len(raw_frames),
        "windows_csv_count": len(win_rows),
        "canonical_pair_count": int(n),
        "note_on_2552_vs_2550": (
            "raw zip has 2552 left frames (0..2551), yielding 2551 intervals in left_frame_imu_windows.csv "
            "(each row i has image_0_i.png and interval [t_i, t_{i+1})). Because extract_radio_features.py "
            "iterated over the 2551 rows of left_frame_imu_windows.csv, frame 2551 was not encoded, "
            "leaving n=2550 adjacent frame pairs (0->1 through 2549->2550)."
        ),
        "skipped_frame_ids": skipped_frame_ids,
        "row_mismatches": mismatches,
        "pair_alignment_verified": (len(skipped_frame_ids) == 0 and len(mismatches) == 0),
        "kalibr_yaml_path": yaml_path,
        "timeshift_cam_imu_s": timeshift_cam_imu,
        "applied_imu_shift_s": calibrated_shift,
        "csv_stored_gyro_vs_raw_max_diff": csv_vs_raw_max_diff,
        "cal_vs_raw_label_mae_rad_s": cal_vs_raw_mae,
        "cal_vs_raw_label_max_rad_s": cal_vs_raw_max,
        "cal_vs_opp_label_mae_rad_s": cal_vs_opp_mae,
        "split": {
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "purge_frames": int(gap),
            "train_range": [int(train_idx[0]), int(train_idx[-1])],
            "val_range": [int(val_idx[0]), int(val_idx[-1])],
            "test_range": [int(test_idx[0]), int(test_idx[-1])],
        },
        "three_shift_eval": three_shift_eval,
        "empirical_best_shift_flow_raw": best_raw_flow_shift,
        "empirical_best_shift_flow_per_sec": best_rate_flow_shift,
        "dt_stats": dt_stats,
        "handover_csv_verification": handover_verify,
        "shift_sweep_ms": sweep_results,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== STEP 2 ALIGNMENT AUDIT SUMMARY ===", flush=True)
    print(f"Pair alignment verified (0 mismatches, 0 skips): {report['pair_alignment_verified']}", flush=True)
    print(f"CSV pre-stored gyro == raw (shift=0) max diff: {csv_vs_raw_max_diff:.2e}", flush=True)
    print(f"Kalibr timeshift_cam_imu: {timeshift_cam_imu:.9f} s -> applied t_cam = t_imu + {calibrated_shift*1000:.3f} ms", flush=True)
    print(f"Label diff (cal vs raw): MAE={cal_vs_raw_mae:.4f}, max={cal_vs_raw_max:.4f} rad/s", flush=True)
    print("Three-shift check (flow_raw vs flow_rate):", json.dumps(three_shift_eval, indent=2), flush=True)
    print(f"Empirical best shift (flow_raw val MAE): {best_raw_flow_shift['shift_ms']} ms (val={best_raw_flow_shift['flow_raw_val_mae']:.4f})", flush=True)
    print(f"Empirical best shift (flow/dt  val MAE): {best_rate_flow_shift['shift_ms']} ms (val={best_rate_flow_shift['flow_per_sec_val_mae']:.4f})", flush=True)
    print("dt stats:", json.dumps({k: v for k, v in dt_stats.items() if k != 'top10_longest_dt'}), flush=True)
    print("Top 5 longest dt:", dt_stats["top10_longest_dt"][:5], flush=True)
    print(
        f"Handover CSV verify: match_test_idx={handover_verify['matches_canonical_test_idx']}, "
        f"max_y_diff={handover_verify['max_diff_vs_recomputed_y_cal']:.2e}, "
        f"MAE={handover_verify['overall_mae']:.4f}, RMSE={handover_verify['overall_rmse']:.4f}, "
        f"vec_mean={handover_verify['vec_err_mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
