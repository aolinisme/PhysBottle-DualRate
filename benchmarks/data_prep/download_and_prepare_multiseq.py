"""Download & prepare 3 additional UZH-FPV Snapdragon sequences (indoor_9, outdoor_1, outdoor_5)
plus official outdoor_forward_calib_snapdragon directly from the HuggingFace mirror ZIP via HTTP Range.

Extracts left frames, 6-axis calibrated IMU, 8-d/32-d optical flow, blur, AND Puffin-Base visual
features for all 3 sequences.
"""
import concurrent.futures
import csv
import io
import json
import struct
import sys
import time
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import requests
import torch

ROOT = Path(__file__).parent
HF_ZIP_URL = (
    "https://hf-mirror.com/datasets/huseyincavus/uzh-fpv-drone-racing-benchmark/"
    "resolve/main/uzh-fpv-drone-racing-benchmark.zip"
)
SCRATCH_DIR = Path(
    r"C:\Users\omen\.gemini\antigravity\brain\8a7aa89c-e39e-4172-8cd9-65f2113d907e\scratch\uzh_hf_chunks"
)
INDOOR_TIMESHIFT = -0.016684572091862235

TARGETS = [
    ("indoor_9", "indoor", "UZH_FPV/indoor_forward_9_snapdragon_with_gt/", "processed_indoor_9", "canonical_indoor_forward_9.npz"),
    ("outdoor_1", "outdoor", "UZH_FPV/outdoor_forward_1_snapdragon_with_gt/", "processed_outdoor_1", "canonical_outdoor_forward_1.npz"),
    ("outdoor_5", "outdoor", "UZH_FPV/outdoor_forward_5_snapdragon_with_gt/", "processed_outdoor_5", "canonical_outdoor_forward_5.npz"),
]


def resolve_cdn_url():
    s = requests.Session()
    s.trust_env = False
    r = s.get(
        HF_ZIP_URL,
        headers={"Range": "bytes=0-0", "User-Agent": "huggingface_hub/0.30.0"},
        allow_redirects=True,
        timeout=30,
    )
    r.raise_for_status()
    size = int(r.headers["Content-Range"].split("/")[-1])
    print(f"Resolved HF UZH-FPV CDN ({size:,} bytes): {r.url[:85]}...", flush=True)
    return r.url, size


class RemoteRF(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.pos = 0
        self.s = requests.Session()
        self.s.trust_env = False

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, wh=0):
        if wh == 0:
            self.pos = off
        elif wh == 1:
            self.pos += off
        elif wh == 2:
            self.pos = self.size + off
        return self.pos

    def read(self, n=-1):
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        if self.pos > end:
            return b""
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=45)
        r.raise_for_status()
        self.pos += len(r.content)
        return r.content


def download_span(final_url: str, start: int, length: int, tag: str, chunk_size: int = 8 * 1024 * 1024, workers: int = 12) -> bytearray:
    cdir = SCRATCH_DIR / tag
    cdir.mkdir(parents=True, exist_ok=True)
    buf = bytearray(length)
    chunks = []
    for idx, off in enumerate(range(0, length, chunk_size)):
        sz = min(chunk_size, length - off)
        chunks.append((idx, off, start + off, start + off + sz - 1, sz))

    done_b = 0
    done_n = 0
    t0 = time.time()

    def fetch_one(item):
        idx, off, b0, b1, sz = item
        pp = cdir / f"chunk_{idx:04d}.bin"
        if pp.exists() and pp.stat().st_size == sz:
            return off, pp.read_bytes()
        s = requests.Session()
        s.trust_env = False
        cur_url = final_url
        for attempt in range(6):
            try:
                r = s.get(cur_url, headers={"Range": f"bytes={b0}-{b1}"}, timeout=(20, 90))
                if r.status_code in (401, 403):
                    cur_url, _ = resolve_cdn_url()
                    continue
                r.raise_for_status()
                content = r.content
                if len(content) != sz:
                    raise IOError(f"Short read {len(content)}/{sz}")
                pp.write_bytes(content)
                return off, content
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(1.5 * (attempt + 1))

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one, c) for c in chunks]
        for fut in concurrent.futures.as_completed(futs):
            off, content = fut.result()
            buf[off : off + len(content)] = content
            done_b += len(content)
            done_n += 1
            if done_n % 12 == 0 or done_n == len(chunks):
                dt = max(time.time() - t0, 1e-3)
                print(
                    f"  [{tag}] {done_b/1e6:.1f}/{length/1e6:.1f} MB ({100*done_b/length:.1f}%) "
                    f"at {done_b/1e6/dt:.1f} MB/s",
                    flush=True,
                )
    return buf


def extract_entry_from_span(info: zipfile.ZipInfo, span_buf: memoryview, span_start: int) -> bytes:
    rel = info.header_offset - span_start
    sig, _, _, comp_method, _, _, _, _, _, fn_len, ex_len = struct.unpack_from("<IHHHHHIIIHH", span_buf, rel)
    assert sig == 0x04034B50, f"Bad local zip header for {info.filename}"
    data_start = rel + 30 + fn_len + ex_len
    raw = bytes(span_buf[data_start : data_start + info.compress_size])
    if comp_method == 0:
        return raw
    elif comp_method == 8:
        return zlib.decompress(raw, -15)
    raise ValueError(f"Unsupported compression method {comp_method}")


def parse_outdoor_calib(zf: zipfile.ZipFile, final_url: str) -> float:
    out_dir = ROOT / "calib" / "outdoor_forward_calib_snapdragon"
    out_dir.mkdir(parents=True, exist_ok=True)
    c_infos = [i for i in zf.infolist() if i.filename.startswith("UZH_FPV/calib/outdoor_forward_calib_snapdragon/") and not i.is_dir()]
    lo = min(i.header_offset for i in c_infos)
    hi = max(i.header_offset + 30 + len(i.filename.encode()) + 256 + i.compress_size for i in c_infos)
    buf = download_span(final_url, lo, hi - lo, "outdoor_calib", chunk_size=8 * 1024 * 1024, workers=2)
    mv = memoryview(buf)
    timeshift = None
    for info in c_infos:
        rel_name = info.filename.split("outdoor_forward_calib_snapdragon/")[-1]
        data = extract_entry_from_span(info, mv, lo)
        (out_dir / rel_name).write_bytes(data)
        if "camchain-imucam" in rel_name and rel_name.endswith(".yaml"):
            txt = data.decode("utf-8")
            print("=== OFFICIAL OUTDOOR CALIB YAML (cam0) ===", flush=True)
            in_cam0 = False
            for line in txt.splitlines():
                if line.strip().startswith("cam0:"):
                    in_cam0 = True
                elif line.strip().startswith("cam1:"):
                    in_cam0 = False
                if in_cam0:
                    print(" ", line, flush=True)
                    if "timeshift_cam_imu:" in line:
                        timeshift = float(line.split(":")[1].strip())
    assert timeshift is not None, "Could not parse outdoor timeshift_cam_imu!"
    print(f"Parsed outdoor timeshift_cam_imu = {timeshift:.9f} s -> applied shift = {-timeshift*1000:+.3f} ms", flush=True)
    return timeshift


def prepare_one_sequence(zf, final_url, short_name, domain, prefix, out_folder, npz_name, timeshift_cam_imu):
    npz_path = ROOT / npz_name
    out_dir = ROOT / out_folder
    frames_dir = out_dir / "left_frames"
    if npz_path.exists() and (out_dir / "left_frames_manifest.csv").exists():
        print(f"[{short_name}] {npz_name} already exists, skipping download/flow.", flush=True)
        return

    out_dir.mkdir(exist_ok=True)
    frames_dir.mkdir(exist_ok=True)

    # Select ONLY needed entries: imu.txt, left_images.txt, groundtruth.txt, and left images (image_0_*.png)
    seq_infos = [i for i in zf.infolist() if i.filename.startswith(prefix) and not i.is_dir()]
    needed = []
    for i in seq_infos:
        sub = i.filename[len(prefix) :]
        if sub in ("imu.txt", "left_images.txt", "groundtruth.txt") or "/image_0_" in i.filename:
            needed.append(i)
    lo = min(i.header_offset for i in needed)
    hi = max(i.header_offset + 30 + len(i.filename.encode()) + 256 + i.compress_size for i in needed)
    print(
        f"[{short_name}] Downloading span {(hi-lo)/1e6:.1f} MB for {len(needed)} left/meta files "
        f"(total seq entries={len(seq_infos)})...",
        flush=True,
    )
    buf = download_span(final_url, lo, hi - lo, f"seq_{short_name}", chunk_size=8 * 1024 * 1024, workers=12)
    mv = memoryview(buf)

    imu_bytes = None
    left_txt_bytes = None
    for info in needed:
        sub = info.filename[len(prefix) :]
        data = extract_entry_from_span(info, mv, lo)
        if sub == "imu.txt":
            imu_bytes = data
        elif sub == "left_images.txt":
            left_txt_bytes = data
        elif sub == "groundtruth.txt":
            (out_dir / "groundtruth.txt").write_bytes(data)
        else:
            target = frames_dir / Path(sub).name
            if not target.exists():
                target.write_bytes(data)

    imu = np.loadtxt(io.BytesIO(imu_bytes), comments="#")
    raw_frames = []
    for line in left_txt_bytes.decode().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        raw_frames.append((int(parts[0]), float(parts[1]), parts[2]))

    with (out_dir / "imu.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "timestamp_s", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"])
        w.writerows(imu.tolist())

    frame_paths = [str(Path("left_frames") / Path(p).name) for _, _, p in raw_frames]
    with (out_dir / "left_frames_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "timestamp_s", "image_path"])
        for (fid, ts, _), rp in zip(raw_frames, frame_paths):
            w.writerow([fid, f"{ts:.9f}", rp])

    applied_shift = -timeshift_cam_imu
    imu_t_cal = imu[:, 1].astype(np.float64) + applied_shift
    gyro = imu[:, 2:5].astype(np.float32)
    accel = imu[:, 5:8].astype(np.float32)

    n_pairs = len(raw_frames) - 1
    t_start = np.array([raw_frames[i][1] for i in range(n_pairs)], dtype=np.float64)
    t_end = np.array([raw_frames[i + 1][1] for i in range(n_pairs)], dtype=np.float64)
    dt = (t_end - t_start).astype(np.float32)

    y_cal = np.zeros((n_pairs, 3), dtype=np.float32)
    y_accel_cal = np.zeros((n_pairs, 3), dtype=np.float32)
    cnt_cal = np.zeros(n_pairs, dtype=np.int32)
    for i in range(n_pairs):
        l, r = np.searchsorted(imu_t_cal, [t_start[i], t_end[i]])
        cnt_cal[i] = r - l
        if r > l:
            y_cal[i] = gyro[l:r].mean(axis=0)
            y_accel_cal[i] = accel[l:r].mean(axis=0)

    flow_8d = np.zeros((n_pairs, 8), dtype=np.float32)
    flow_32d = np.zeros((n_pairs, 32), dtype=np.float32)
    blur = np.zeros(n_pairs, dtype=np.float32)

    for i in range(n_pairs):
        img0 = cv2.imread(str(out_dir / frame_paths[i]), cv2.IMREAD_GRAYSCALE)
        img1 = cv2.imread(str(out_dir / frame_paths[i + 1]), cv2.IMREAD_GRAYSCALE)
        blur[i] = float(cv2.Laplacian(img0, cv2.CV_64F).var())
        a = cv2.resize(img0, (160, 120))
        b = cv2.resize(img1, (160, 120))
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 15, 2, 5, 1.2, 0)
        flow_8d[i] = [
            fl[..., 0].mean(), fl[..., 1].mean(),
            np.median(fl[..., 0]), np.median(fl[..., 1]),
            fl[..., 0].std(), fl[..., 1].std(),
            np.abs(fl[..., 0]).mean(), np.abs(fl[..., 1]).mean(),
        ]
        quads = [fl[:60, :80], fl[:60, 80:], fl[60:, :80], fl[60:, 80:]]
        vec = []
        for q in quads:
            vec.extend([
                q[..., 0].mean(), q[..., 1].mean(),
                np.median(q[..., 0]), np.median(q[..., 1]),
                q[..., 0].std(), q[..., 1].std(),
                np.abs(q[..., 0]).mean(), np.abs(q[..., 1]).mean(),
            ])
        flow_32d[i] = vec

    flow_8d_rate = (flow_8d / np.clip(dt[:, None], 1e-3, None)).astype(np.float32)
    flow_32d_rate = (flow_32d / np.clip(dt[:, None], 1e-3, None)).astype(np.float32)

    np.savez_compressed(
        npz_path,
        frame_ids=np.arange(n_pairs, dtype=np.int32),
        t_start_s=t_start,
        t_end_s=t_end,
        dt_s=dt,
        imu_count_cal=cnt_cal,
        timeshift_cam_imu_s=np.array(timeshift_cam_imu, dtype=np.float64),
        applied_shift_s=np.array(applied_shift, dtype=np.float64),
        y_cal=y_cal,
        y_accel_cal=y_accel_cal,
        flow_8d=flow_8d,
        flow_8d_rate=flow_8d_rate,
        flow_32d_grid2x2=flow_32d,
        flow_32d_grid2x2_rate=flow_32d_rate,
        blur_laplacian=blur,
    )
    print(
        f"[{short_name}] Saved {npz_name}: pairs={n_pairs}, valid_imu={(cnt_cal>0).sum()}/{n_pairs}, "
        f"|gyro|={np.linalg.norm(y_cal,axis=1).mean():.3f}, |accel|={np.linalg.norm(y_accel_cal,axis=1).mean():.2f}, "
        f"accel_mean={y_accel_cal.mean(0).round(2)}",
        flush=True,
    )


def extract_puffin_for_targets():
    need = []
    for short_name, _, _, out_folder, _ in TARGETS:
        g_out = ROOT / f"{short_name}_puffin_base_frame_features.npy"
        s_out = ROOT / f"{short_name}_puffin_base_spatial_frame_features.npy"
        if not (g_out.exists() and s_out.exists()):
            need.append((short_name, ROOT / out_folder, g_out, s_out))
    if not need:
        print("All Puffin-Base features already extracted.", flush=True)
        return

    sys.path.insert(0, str(ROOT / "puffin_code"))
    from src.models.radiov3.hf_model import RADIOConfig, RADIOModel

    torch.backends.cuda.matmul.allow_tf32 = True
    config = json.loads((ROOT / "hconfig.json").read_text())
    for key in ["architectures", "transformers_version", "_name_or_path"]:
        config.pop(key, None)
    model = RADIOModel(RADIOConfig(**config))
    ve_state = torch.load(ROOT / "puffin_base_visual_encoder.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ve_state, strict=True)
    model.eval().cuda().half()
    preprocess = model.make_preprocessor_external()

    for short_name, out_dir, g_out, s_out in need:
        t0 = time.time()
        with (out_dir / "left_frames_manifest.csv").open(newline="") as f:
            frame_paths = [row["image_path"] for row in csv.DictReader(f)]
        embs, sp_embs = [], []
        batch_size = 2
        with torch.inference_mode():
            for start in range(0, len(frame_paths), batch_size):
                batch = []
                for rp in frame_paths[start : start + batch_size]:
                    gray = cv2.imread(str(out_dir / rp), cv2.IMREAD_GRAYSCALE)
                    rgb = cv2.cvtColor(cv2.resize(gray, (512, 384)), cv2.COLOR_GRAY2RGB)
                    batch.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1))
                x = torch.stack(batch).cuda().half() / 255.0
                out = model(preprocess(x))
                embs.append(out.summary.float().cpu().numpy())
                patches = out.features.float().reshape(len(batch), 24, 32, 1280)
                pooled = [
                    patches[:, :12, :16].mean((1, 2)),
                    patches[:, :12, 16:].mean((1, 2)),
                    patches[:, 12:, :16].mean((1, 2)),
                    patches[:, 12:, 16:].mean((1, 2)),
                ]
                sp_embs.append(torch.cat(pooled, dim=1).cpu().numpy())
                if start % 512 == 0 or start + batch_size >= len(frame_paths):
                    print(f"[Puffin {short_name}] {min(start+batch_size, len(frame_paths))}/{len(frame_paths)}", flush=True)
        np.save(g_out, np.concatenate(embs))
        np.save(s_out, np.concatenate(sp_embs))
        print(f"[Puffin {short_name}] Done in {time.time()-t0:.1f}s -> {g_out.name}", flush=True)


def main():
    t0 = time.time()
    final_url, size = resolve_cdn_url()
    zf = zipfile.ZipFile(RemoteRF(final_url, size), "r")
    outdoor_ts = parse_outdoor_calib(zf, final_url)

    for short_name, domain, prefix, out_folder, npz_name in TARGETS:
        ts = INDOOR_TIMESHIFT if domain == "indoor" else outdoor_ts
        prepare_one_sequence(zf, final_url, short_name, domain, prefix, out_folder, npz_name, ts)

    extract_puffin_for_targets()
    print(f"\nAll 3 extra sequences prepared & Puffin-encoded in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
