"""Standalone Real-Time Edge Inference Tool for Distilled EdgeGravityNet (3.22M params, 32.8 MB VRAM).

Runs at ~96 FPS on RTX 3070 GPU or ~41 FPS on CPU.
Usage:
    python applications/run_edge_gravity_inference.py --input path/to/image_or_folder
"""
import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from distill_2_train_edge_student import EdgeGravityNet, preprocess_img_tensor


def g_cam_to_roll_pitch_deg(g_cam: np.ndarray):
    # g_cam = [-sin(r)*cos(p), -cos(r)*cos(p), sin(p)]
    pitch = math.degrees(math.asin(float(np.clip(g_cam[2], -1.0, 1.0))))
    roll = math.degrees(math.atan2(float(-g_cam[0]), float(-g_cam[1])))
    return roll, pitch


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Real-Time EdgeGravityNet (Distilled from 1.66B Puffin-World)")
    ap.add_argument("--input", type=str, required=True, help="Path to an image file or directory of images")
    ap.add_argument("--ckpt", type=str, default=str(ROOT / "distill_edge_gravity_student.pt"))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    model = EdgeGravityNet(pretrained=False).to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev, weights_only=True))
    model.eval()

    inp = Path(args.input)
    files = [inp] if inp.is_file() else sorted([p for p in inp.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    assert files, f"No images found at {inp}"

    t0 = time.perf_counter()
    for p in files:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        x = torch.from_numpy(preprocess_img_tensor(gray)[None, ...]).to(dev)
        g_cam, log_sig = model(x)
        g = g_cam[0].cpu().numpy()
        roll, pitch = g_cam_to_roll_pitch_deg(g)
        unc_deg = math.degrees(float(torch.exp(log_sig[0, 0]).item()))
        print(f"{p.name:30s} | Roll={roll:+6.2f} deg | Pitch={pitch:+6.2f} deg | Unc={unc_deg:4.1f} deg | g_cam={np.round(g, 3)}")

    el = time.perf_counter() - t0
    print(f"\nProcessed {len(files)} images on {dev} in {el:.3f}s ({len(files)/max(el,1e-6):.1f} FPS)")


if __name__ == "__main__":
    main()
