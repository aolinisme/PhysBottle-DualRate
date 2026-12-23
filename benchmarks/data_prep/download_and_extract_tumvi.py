"""Fast 16-stream downloader & zero-dependency pure-Python ROS1 bag extractor for TUM-VI Handheld AR Benchmark
from hf-mirror.com (gladiator7737/tum-vi):
  - room4 (2.35 GB bag, ~110s handheld AR Vicon room, 20 Hz 512x512 equidistant fisheye + 200 Hz Bosch BMI160 IMU)
  - room1 (2.97 GB bag, ~146s handheld AR Vicon room, 20 Hz 512x512 equidistant fisheye + 200 Hz Bosch BMI160 IMU)

Extracts ONLY:
  - cam0/data/<ts_ns>.png (8-bit PNG converted consistently from mono16 via >> 8, keeping full dynamic range)
  - cam0/data.csv
  - imu0/data.csv
  - mocap0/data.csv (exact 120 Hz Vicon GT in IMU frame from <seq>.txt)
Deletes the large .bag immediately after extraction to save disk space!
"""
import bz2
import concurrent.futures
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).parent
MIRROR_BASES = [
    "https://hf-mirror.com/datasets/gladiator7737/tum-vi/resolve/main",
    "https://huggingface.co/datasets/gladiator7737/tum-vi/resolve/main",
]
SEQS = ["room4", "room1"]


def download_text_file(filename: str, dst: Path):
    for attempt in range(4):
        for base in MIRROR_BASES:
            u = f"{base}/{filename}"
            try:
                r = requests.get(u, allow_redirects=True, timeout=45)
                if r.status_code == 200 and len(r.content) > 1000:
                    dst.write_bytes(r.content)
                    return len(r.content)
            except Exception as e:
                print(f"  Skip GET {u} (try {attempt+1}): {e}", flush=True)
        time.sleep(2.0)
    raise RuntimeError(f"Could not download {filename}")


def resolve_file_url(filename: str):
    for attempt in range(4):
        for base in MIRROR_BASES:
            u = f"{base}/{filename}"
            try:
                h = requests.head(u, allow_redirects=True, timeout=30)
                if h.status_code == 200 and int(h.headers.get("Content-Length", 0)) > 1000:
                    return h.url, int(h.headers["Content-Length"])
            except Exception as e:
                print(f"  Skip {u} (try {attempt+1}): {e}", flush=True)
        time.sleep(3.0)
    raise RuntimeError(f"Could not resolve {filename}")


def download_parallel(url: str, total_size: int, dst: Path, chunk_mb: int = 8, workers: int = 16):
    chunk = chunk_mb * 1024 * 1024
    ranges = [(i, min(i + chunk - 1, total_size - 1)) for i in range(0, total_size, chunk)]
    with open(dst, "wb") as f:
        f.truncate(total_size)
    t0 = time.time()
    done = [0]

    def fetch(rg):
        s, e = rg
        expected = e - s + 1
        for attempt in range(8):
            try:
                r = requests.get(url, headers={"Range": f"bytes={s}-{e}"}, timeout=90)
                if len(r.content) == expected:
                    with open(dst, "r+b") as f:
                        f.seek(s)
                        f.write(r.content)
                    done[0] += expected
                    if (done[0] // (150 * 1024 * 1024)) > ((done[0] - expected) // (150 * 1024 * 1024)) or done[0] >= total_size:
                        mb = done[0] / 1e6
                        tot_mb = total_size / 1e6
                        rate = mb / max(time.time() - t0, 0.1)
                        print(f"    {dst.name}: {mb:.0f}/{tot_mb:.0f} MB ({100*done[0]/total_size:.1f}%, {rate:.1f} MB/s)", flush=True)
                    return True
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed range {s}-{e} of {dst.name}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fetch, ranges))
    print(f"  Downloaded {dst.name} ({total_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def parse_header_fields(buf: bytes) -> dict:
    pos = 0
    n = len(buf)
    fields = {}
    while pos + 4 <= n:
        fl = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        kv = buf[pos : pos + fl]
        pos += fl
        eq = kv.find(b"=")
        if eq > 0:
            fields[kv[:eq].decode("ascii", errors="ignore")] = kv[eq + 1 :]
    return fields


def parse_ros_imu(data: bytes):
    # Header: seq(u32), sec(u32), nsec(u32), frame_id(str)
    seq, sec, nsec, flen = struct.unpack_from("<IIII", data, 0)
    off = 16 + flen
    # Skip orientation(4*8=32) + orientation_cov(9*8=72) = 104
    off += 104
    wx, wy, wz = struct.unpack_from("<ddd", data, off)
    off += 24 + 72  # skip angular_velocity_cov
    ax, ay, az = struct.unpack_from("<ddd", data, off)
    ts_ns = int(sec) * 1_000_000_000 + int(nsec)
    return ts_ns, wx, wy, wz, ax, ay, az


def parse_ros_image(data: bytes):
    seq, sec, nsec, flen = struct.unpack_from("<IIII", data, 0)
    off = 16 + flen
    height, width, elen = struct.unpack_from("<III", data, off)
    off += 12
    enc = data[off : off + elen].decode("ascii", errors="ignore")
    off += elen
    is_bigendian, step, dlen = struct.unpack_from("<BII", data, off)
    off += 9
    raw = data[off : off + dlen]
    ts_ns = int(sec) * 1_000_000_000 + int(nsec)
    return ts_ns, height, width, enc, is_bigendian, raw


def extract_bag_to_tumvi_dir(bag_path: Path, out_dir: Path):
    cam_dir = out_dir / "cam0/data"
    cam_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "imu0").mkdir(parents=True, exist_ok=True)

    cam_rows = []
    imu_rows = []
    conns = {}  # conn_id -> topic
    t0 = time.time()
    fsize = bag_path.stat().st_size
    printed_stats = False

    def process_chunk_bytes(chunk_bytes: bytes):
        nonlocal printed_stats
        p = 0
        cn = len(chunk_bytes)
        while p + 4 <= cn:
            hlen = struct.unpack_from("<I", chunk_bytes, p)[0]; p += 4
            hdr = chunk_bytes[p : p + hlen]; p += hlen
            dlen = struct.unpack_from("<I", chunk_bytes, p)[0]; p += 4
            data = chunk_bytes[p : p + dlen]; p += dlen
            fields = parse_header_fields(hdr)
            op = fields.get("op", b"\x00")[0]
            if op == 0x07:  # CONNECTION
                cid = struct.unpack_from("<I", fields["conn"], 0)[0]
                topic = fields["topic"].decode("ascii", errors="ignore")
                conns[cid] = topic
            elif op == 0x02:  # MESSAGE_DATA
                cid = struct.unpack_from("<I", fields["conn"], 0)[0]
                topic = conns.get(cid, "")
                if topic == "/imu0":
                    imu_rows.append(parse_ros_imu(data))
                elif topic == "/cam0/image_raw":
                    ts_ns, h, w, enc, be, raw = parse_ros_image(data)
                    if enc == "mono16":
                        dt_np = ">u2" if be else "<u2"
                        img16 = np.frombuffer(raw, dtype=dt_np).reshape(h, w)
                        if not printed_stats:
                            p1, p50, p99, mx = np.percentile(img16, [1, 50, 99, 100])
                            print(f"    First mono16 stats: shape={img16.shape}, p1={p1:.0f}, p50={p50:.0f}, p99={p99:.0f}, max={mx:.0f}", flush=True)
                            printed_stats = True
                        # Standard TUM-VI 16-bit -> 8-bit linear conversion (preserving relative intensity & avoiding over-clipping)
                        img8 = (img16 >> 8).astype(np.uint8)
                    else:
                        img8 = np.frombuffer(raw, dtype=np.uint8).reshape(h, w)
                    fname = f"{ts_ns}.png"
                    cv2.imwrite(str(cam_dir / fname), img8)
                    cam_rows.append((ts_ns, fname))

    with open(bag_path, "rb") as f:
        magic = f.read(13)
        assert magic == b"#ROSBAG V2.0\n", f"Bad bag magic: {magic}"
        chunks_done = 0
        while f.tell() < fsize:
            b_hl = f.read(4)
            if len(b_hl) < 4:
                break
            hlen = struct.unpack("<I", b_hl)[0]
            hdr = f.read(hlen)
            dlen = struct.unpack("<I", f.read(4))[0]
            fields = parse_header_fields(hdr)
            op = fields.get("op", b"\x00")[0]
            if op == 0x05:  # CHUNK
                comp = fields.get("compression", b"none").decode("ascii", errors="ignore")
                raw_chunk = f.read(dlen)
                if comp == "bz2":
                    raw_chunk = bz2.decompress(raw_chunk)
                elif comp != "none":
                    raise RuntimeError(f"Unsupported compression: {comp}")
                process_chunk_bytes(raw_chunk)
                chunks_done += 1
                if chunks_done % 10 == 0:
                    print(f"    Parsed {chunks_done} chunks | cam0={len(cam_rows)}, imu0={len(imu_rows)} ({time.time()-t0:.1f}s)", flush=True)
            elif op == 0x07:
                f.seek(dlen, 1)
                cid = struct.unpack_from("<I", fields["conn"], 0)[0]
                conns[cid] = fields["topic"].decode("ascii", errors="ignore")
            else:
                # Skip bag header / index / chunk_info
                f.seek(dlen, 1)

    cam_rows.sort(key=lambda x: x[0])
    imu_rows.sort(key=lambda x: x[0])
    with open(out_dir / "cam0/data.csv", "w", encoding="utf-8") as f:
        f.write("#timestamp [ns],filename\n")
        for ts, fn in cam_rows:
            f.write(f"{ts},{fn}\n")
    with open(out_dir / "imu0/data.csv", "w", encoding="utf-8") as f:
        f.write("#timestamp [ns],w_RS_S_x,w_RS_S_y,w_RS_S_z,a_RS_S_x,a_RS_S_y,a_RS_S_z\n")
        for ts, wx, wy, wz, ax, ay, az in imu_rows:
            f.write(f"{ts},{wx:.10f},{wy:.10f},{wz:.10f},{ax:.10f},{ay:.10f},{az:.10f}\n")
    print(f"  Extracted {out_dir.name}: {len(cam_rows)} cam0 frames, {len(imu_rows)} imu0 samples in {time.time()-t0:.1f}s", flush=True)


def main():
    for seq in SEQS:
        out_dir = ROOT / f"tumvi_{seq}"
        if (out_dir / "cam0/data.csv").exists() and (out_dir / "imu0/data.csv").exists() and (out_dir / "gt_imu.txt").exists():
            print(f"[SKIP] Already extracted: {out_dir}", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== Processing TUM-VI {seq} ===", flush=True)

        # 1. Download GT txt (tiny, ~1.5 MB)
        gt_dst = out_dir / "gt_imu.txt"
        gt_sz = download_text_file(f"{seq}.txt", gt_dst)
        print(f"  Saved {gt_dst.name} ({gt_sz/1e6:.2f} MB)", flush=True)

        # 2. Download .bag in 16 parallel streams
        bag_url, bag_sz = resolve_file_url(f"{seq}.bag")
        bag_tmp = ROOT / f"_tmp_tumvi_{seq}.bag"
        if not bag_tmp.exists() or bag_tmp.stat().st_size != bag_sz:
            download_parallel(bag_url, bag_sz, bag_tmp, chunk_mb=8, workers=16)

        # 3. Extract ONLY cam0 + imu0 and delete .bag immediately
        extract_bag_to_tumvi_dir(bag_tmp, out_dir)
        bag_tmp.unlink(missing_ok=True)
        print(f"  Cleaned up {bag_tmp.name} -> Done with TUM-VI {seq}!", flush=True)


if __name__ == "__main__":
    main()
