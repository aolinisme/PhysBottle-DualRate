"""Step 1 of Distillation: Run 1.66B Puffin-World-Caption offline across ALL 5 UZH-FPV
sequences (indoor_3, indoor_6, indoor_9, outdoor_1, outdoor_5) to generate ~1,000+
zero-GT teacher pseudo-labels (roll, pitch, vFoV, g_cam, g_imu, vfov_err, vert_edge)
for training our real-time EdgeGravityNet student model (<5 ms/frame).

Saves incremental checkpoints after each sequence to distill_teacher_labels_uzh5seq.json.
"""
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from extract_puffin_world_2hz_anchors import image_structure_cues
from verify_puffin_world_zeroshot import (
    PROMPT_CAPTION,
    StandalonePuffinWorldCaption,
    build_undistort_maps,
    gravity_from_rp,
    parse_camera_params,
    preprocess_rgb_to_puffin,
)

ROOT = Path(__file__).parent
OUT_JSON = ROOT / "distill_teacher_labels_uzh5seq.json"


def load_any_uzh_frames(seq_name: str):
    in_calib = ROOT / "calib/indoor_forward_calib_snapdragon/camchain-imucam-..indoor_forward_calib_snapdragon_imu.yaml"
    out_calib = ROOT / "calib/outdoor_forward_calib_snapdragon/camchain-imucam-..outdoor_forward_calib_snapdragon_imu.yaml"
    seq_map = {
        "indoor_3": (ROOT / "canonical_split_indoor_forward_3.npz", None, ROOT / "processed", in_calib),
        "indoor_6": (ROOT / "canonical_seq2_indoor_forward_6.npz", ROOT / "processed_seq6/left_frames_manifest.csv", ROOT / "processed_seq6", in_calib),
        "indoor_9": (ROOT / "canonical_indoor_forward_9.npz", ROOT / "processed_indoor_9/left_frames_manifest.csv", ROOT / "processed_indoor_9", in_calib),
        "outdoor_1": (ROOT / "canonical_outdoor_forward_1.npz", ROOT / "processed_outdoor_1/left_frames_manifest.csv", ROOT / "processed_outdoor_1", out_calib),
        "outdoor_5": (ROOT / "canonical_outdoor_forward_5.npz", ROOT / "processed_outdoor_5/left_frames_manifest.csv", ROOT / "processed_outdoor_5", out_calib),
    }
    npz_path, manifest_path, proc_dir, calib_yaml = seq_map[seq_name]
    d = np.load(npz_path, allow_pickle=True)
    frame_ids = d["frame_ids"]
    paths = []
    if manifest_path is None:
        # indoor_3 uses processed/left_frames/image_0_{fid}.png
        for fid in frame_ids:
            p = proc_dir / "left_frames" / f"image_0_{int(fid)}.png"
            assert p.exists(), f"Missing frame: {p}"
            paths.append(p)
    else:
        id_to_path = {}
        manifest_rows = list(csv.DictReader(manifest_path.open(newline="")))
        for row in manifest_rows:
            fid = int(row.get("frame_id", row.get("id", len(id_to_path))))
            rel = row.get("image_path", row.get("path", ""))
            id_to_path[fid] = proc_dir / rel
        for fid in frame_ids:
            fid_int = int(fid)
            if fid_int in id_to_path and id_to_path[fid_int].exists():
                paths.append(id_to_path[fid_int])
            else:
                paths.append(proc_dir / manifest_rows[fid_int]["image_path"])
    return paths, calib_yaml


def main():
    # ~200 frames per sequence -> ~1,020 total teacher pseudo-labels across 5 sequences
    jobs = [
        ("indoor_3", 12),
        ("indoor_6", 10),
        ("indoor_9", 10),
        ("outdoor_1", 12),
        ("outdoor_5", 12),
    ]
    batch_size = 8

    results = {}
    if OUT_JSON.exists():
        try:
            results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            print(f"Resuming from existing checkpoint with {len(results)} sequences: {list(results.keys())}", flush=True)
        except Exception:
            results = {}

    model = StandalonePuffinWorldCaption(
        ckpt_path=ROOT / "Puffin-World-Caption.pth",
        qwen_cfg_dir=ROOT / "qwen3_5_0_8b_cfg",
        radio_cfg_path=ROOT / "hconfig.json",
    )

    t_all = time.time()
    for seq_name, stride in jobs:
        if seq_name in results and results[seq_name].get("n_anchors", 0) > 100:
            print(f"[SKIP] {seq_name} already labeled ({results[seq_name]['n_anchors']} frames)", flush=True)
            continue

        paths, calib_yaml = load_any_uzh_frames(seq_name)
        map1, map2, R_ci, vfov_calib = build_undistort_maps(calib_yaml, balance=0.0)
        n_total = len(paths)
        idxs = list(range(0, n_total, stride))
        print(
            f"\n[{seq_name}] total={n_total} frames -> labeling {len(idxs)} keyframes (stride={stride}), "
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
                    "img_path": str(paths[idx]),
                    "parsed": parsed is not None,
                    "cues": cues,
                }
                if parsed is not None:
                    r_p, p_p, f_p, k1_p, fmt = parsed
                    g_cam = gravity_from_rp(r_p, p_p)
                    g_imu = R_ci.T @ g_cam
                    g_imu /= np.linalg.norm(g_imu) + 1e-12
                    vfov_diff = abs(math.degrees(f_p) - vfov_calib)
                    # Zero-GT teacher confidence weight in (0.05, 1.0]
                    w_vfov = math.exp(-max(0.0, vfov_diff - 3.0) / 8.0)
                    w_vert = min(1.0, cues["vert_edge_density"] / 0.06)
                    w_conf = max(0.05, float(w_vfov * (0.35 + 0.65 * w_vert)))
                    rec.update({
                        "pred_roll_deg": math.degrees(r_p),
                        "pred_pitch_deg": math.degrees(p_p),
                        "pred_vfov_deg": math.degrees(f_p),
                        "vfov_abs_diff_deg": vfov_diff,
                        "w_conf": w_conf,
                        "g_cam": [float(x) for x in g_cam],
                        "g_imu": [float(x) for x in g_imu],
                    })
                recs.append(rec)

            done_n = min(start + batch_size, len(idxs))
            if done_n % 32 == 0 or done_n == len(idxs):
                el = time.time() - t0
                print(
                    f"  [{seq_name}] {done_n}/{len(idxs)} ({el:.1f}s, {el/done_n:.2f}s/img)",
                    flush=True,
                )

        results[seq_name] = {
            "calib_yaml": str(calib_yaml),
            "vfov_calib_deg": float(vfov_calib),
            "R_ci": R_ci.tolist(),
            "stride": stride,
            "n_anchors": len(recs),
            "n_parsed": sum(1 for r in recs if r["parsed"]),
            "elapsed_s": time.time() - t0,
            "anchors": recs,
        }
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Checkpoint saved -> {OUT_JSON.name} ({seq_name}: {results[seq_name]['n_parsed']}/{len(recs)} parsed)", flush=True)

    tot_parsed = sum(v["n_parsed"] for v in results.values())
    print(f"\nALL DONE in {(time.time()-t_all)/60:.1f} min | Total parsed teacher labels: {tot_parsed}", flush=True)


if __name__ == "__main__":
    main()
