"""Extract dense ~2 Hz (stride=15 frames) zero-shot Puffin-World-Caption anchors
on undistorted UZH-FPV frames spanning the full 6-DoF groundtruth.txt window
for indoor_9, outdoor_1, and outdoor_5.

Also logs zero-GT image quality cues (Sobel vertical edge energy, Laplacian sharpness,
predicted vFoV vs calibrated vFoV) for adaptive manifold gating & frequency ablation.
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from verify_puffin_world_zeroshot import (
    PROMPT_CAPTION,
    StandalonePuffinWorldCaption,
    build_undistort_maps,
    gravity_from_rp,
    load_sequence_frames,
    parse_camera_params,
    preprocess_rgb_to_puffin,
)

ROOT = Path(__file__).parent


def image_structure_cues(gray: np.ndarray) -> dict:
    """Compute zero-GT geometric structure cues on an undistorted grayscale frame."""
    g = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)  # vertical edges have large |gx|
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)  # horizontal edges have large |gy|
    mag = np.sqrt(gx * gx + gy * gy)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    # Strong vertical-structure ratio (walls, poles, doors, trees)
    strong = mag > 0.08
    vert = strong & (np.abs(gx) > 2.0 * np.abs(gy))
    horiz = strong & (np.abs(gy) > 2.0 * np.abs(gx))
    return {
        "lap_var": float(lap.var()),
        "edge_density": float(strong.mean()),
        "vert_edge_density": float(vert.mean()),
        "horiz_edge_density": float(horiz.mean()),
        "hv_edge_density": float((vert | horiz).mean()),
    }


def main():
    stride = 15  # ~2 Hz at 30 fps; subsampling by 2/4/8 yields 1.0 / 0.5 / 0.25 Hz!
    batch_size = 8

    model = StandalonePuffinWorldCaption(
        ckpt_path=ROOT / "Puffin-World-Caption.pth",
        qwen_cfg_dir=ROOT / "qwen3_5_0_8b_cfg",
        radio_cfg_path=ROOT / "hconfig.json",
    )

    jobs = [
        ("indoor_9", "canonical_indoor_forward_9.npz", "processed_indoor_9/groundtruth.txt"),
        ("outdoor_1", "canonical_outdoor_forward_1.npz", "processed_outdoor_1/groundtruth.txt"),
        ("outdoor_5", "canonical_outdoor_forward_5.npz", "processed_outdoor_5/groundtruth.txt"),
    ]

    results = {}
    t_all = time.time()
    for seq_name, npz_name, gt_rel in jobs:
        paths, y_acc, y_gyro, blur, calib_yaml = load_sequence_frames(seq_name)
        map1, map2, R_ci, vfov_calib = build_undistort_maps(calib_yaml, balance=0.0)
        npz = np.load(ROOT / npz_name, allow_pickle=True)
        t_cam = npz["t_start_s"].astype(np.float64)
        gt = np.loadtxt(ROOT / gt_rel)
        in_gt = np.where((t_cam >= gt[0, 0]) & (t_cam <= gt[-1, 0]))[0]
        s0, s1 = int(in_gt[0]), int(in_gt[-1])
        idxs = list(range(s0, s1 + 1, stride))
        print(
            f"\n[{seq_name}] GT overlap=[{s0}..{s1}] ({s1-s0+1} frames) -> "
            f"{len(idxs)} anchors (stride={stride}, ~{len(idxs)/(t_cam[s1]-t_cam[s0]):.2f} Hz), "
            f"vfov_calib={vfov_calib:.2f}deg",
            flush=True,
        )

        recs = []
        t0 = time.time()
        for start in range(0, len(idxs), batch_size):
            sub = idxs[start : start + batch_size]
            tensors = []
            cues_list = []
            for idx in sub:
                gray_raw = cv2.imread(str(paths[idx]), cv2.IMREAD_GRAYSCALE)
                gray_u = cv2.remap(gray_raw, map1, map2, cv2.INTER_LINEAR)
                cues_list.append(image_structure_cues(gray_u))
                rgb_u = cv2.cvtColor(gray_u, cv2.COLOR_GRAY2RGB)
                tensors.append(preprocess_rgb_to_puffin(rgb_u, image_size=640))

            texts = model.understand_batch(tensors, prompt=PROMPT_CAPTION, max_new_tokens=220)
            for idx, txt, cues in zip(sub, texts, cues_list):
                parsed = parse_camera_params(txt)
                rec = {
                    "idx": int(idx),
                    "rel_idx": int(idx - s0),
                    "t_s": float(t_cam[idx]),
                    "parsed": parsed is not None,
                    "cues": cues,
                    "raw_text": txt,
                }
                if parsed is not None:
                    r_p, p_p, f_p, k1_p, fmt = parsed
                    g_cam = gravity_from_rp(r_p, p_p)
                    g_imu = R_ci.T @ g_cam
                    g_imu /= np.linalg.norm(g_imu) + 1e-12
                    rec.update({
                        "pred_roll_deg": math.degrees(r_p),
                        "pred_pitch_deg": math.degrees(p_p),
                        "pred_vfov_deg": math.degrees(f_p),
                        "pred_k1": k1_p,
                        "vfov_abs_diff_deg": abs(math.degrees(f_p) - vfov_calib),
                        "g_cam": [float(x) for x in g_cam],
                        "g_imu": [float(x) for x in g_imu],
                    })
                recs.append(rec)
            print(
                f"  [{seq_name}] {min(start+batch_size, len(idxs))}/{len(idxs)} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        results[seq_name] = {
            "s0": s0,
            "s1": s1,
            "stride": stride,
            "vfov_calib_deg": float(vfov_calib),
            "n_anchors": len(recs),
            "n_parsed": sum(1 for r in recs if r["parsed"]),
            "elapsed_s": time.time() - t0,
            "anchors": recs,
        }

    out_path = ROOT / "puffin_world_2hz_anchors.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE all 3 sequences in {time.time()-t_all:.1f}s -> {out_path}", flush=True)
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
