"""Fast selective HTTP-Range downloader for KITTI Raw 2011_09_26_drive_0009_sync
(447 frames / 44.7s real urban autonomous driving with turns, acceleration, braking, and
OXTS RT 3003 6-DoF GPS/INS groundtruth + raw 3-axis gyro & accel!).

Fetches ONLY image_02 (left color rectified pinhole camera) + oxts (IMU + 6-DoF GT)
+ 2011_09_26_calib.zip, skipping velodyne & other 3 cameras (~250 MB instead of 1.79 GB!).
"""
import concurrent.futures
import io
import struct
import time
import zipfile
import zlib
from pathlib import Path

import requests

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "kitti_drive_0009"
DRIVE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_drive_0009/2011_09_26_drive_0009_sync.zip"
CALIB_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_calib.zip"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    # 1. Download calibration (4 KB)
    calib_dir = OUT_DIR / "calib"
    if not (calib_dir / "2011_09_26/calib_cam_to_cam.txt").exists():
        print("Downloading KITTI 2011_09_26_calib.zip...", flush=True)
        r = requests.get(CALIB_URL, timeout=30)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            zf.extractall(calib_dir)
        print("Extracted calib ->", calib_dir, flush=True)

    # 2. Read ZIP central directory of drive_0009_sync.zip via HTTP Range
    head = requests.head(DRIVE_URL, timeout=20)
    sz = int(head.headers["Content-Length"])
    print(f"KITTI drive_0009_sync.zip total size: {sz/1e6:.1f} MB", flush=True)

    tail_len = min(sz, 262144)
    tail = requests.get(DRIVE_URL, headers={"Range": f"bytes={sz-tail_len}-{sz-1}"}, timeout=30).content
    eocd = tail.rfind(b"PK\x05\x06")
    assert eocd >= 0, "EOCD not found"
    cd_sz, cd_off = struct.unpack_from("<II", tail, eocd + 12)
    if cd_off == 0xFFFFFFFF or cd_sz == 0xFFFFFFFF:
        z64 = tail.rfind(b"PK\x06\x06")
        cd_sz, cd_off = struct.unpack_from("<QQ", tail, z64 + 40)

    cd = requests.get(DRIVE_URL, headers={"Range": f"bytes={cd_off}-{cd_off+cd_sz-1}"}, timeout=30).content
    entries = []
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        csz, usz, fnl, exl, cml = struct.unpack_from("<IIHHH", cd, pos + 20)
        lho = struct.unpack_from("<I", cd, pos + 42)[0]
        fn = cd[pos + 46 : pos + 46 + fnl].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + fnl : pos + 46 + fnl + exl]
        if fn.endswith("/") is False and ("/image_02/" in fn or "/oxts/" in fn):
            epos = 0
            while epos + 4 <= len(extra):
                eid, esz = struct.unpack_from("<HH", extra, epos)
                if eid == 0x0001:
                    ep = epos + 4
                    if usz == 0xFFFFFFFF:
                        usz = struct.unpack_from("<Q", extra, ep)[0]; ep += 8
                    if csz == 0xFFFFFFFF:
                        csz = struct.unpack_from("<Q", extra, ep)[0]; ep += 8
                    if lho == 0xFFFFFFFF:
                        lho = struct.unpack_from("<Q", extra, ep)[0]; ep += 8
                    break
                epos += 4 + esz
            entries.append((fn, comp_method, lho, csz))
        pos += 46 + fnl + exl + cml

    tot_mb = sum(e[3] for e in entries) / 1e6
    print(f"Selected {len(entries)} files (image_02 + oxts ONLY): {tot_mb:.1f} MB (skipping {sz/1e6 - tot_mb:.1f} MB!)", flush=True)

    t0 = time.time()
    done = [0]

    def fetch_entry(item):
        fn, comp_method, lho, csz = item
        dst = OUT_DIR / fn
        if dst.exists() and dst.stat().st_size > 0:
            done[0] += 1
            return True
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Fetch local header + compressed payload in a single Range request (pad +256 bytes for header)
        end_byte = min(sz - 1, lho + 30 + len(fn) + 256 + csz)
        for attempt in range(6):
            try:
                r = requests.get(DRIVE_URL, headers={"Range": f"bytes={lho}-{end_byte}"}, timeout=45)
                buf = r.content
                assert buf[:4] == b"PK\x03\x04"
                fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
                d0 = 30 + fn_len + ex_len
                payload = buf[d0 : d0 + csz]
                if len(payload) < csz:
                    # Fetch exact remaining if extra field was larger
                    r2 = requests.get(DRIVE_URL, headers={"Range": f"bytes={lho+d0}-{lho+d0+csz-1}"}, timeout=45)
                    payload = r2.content
                data = zlib.decompress(payload, -zlib.MAX_WBITS) if comp_method == 8 else payload
                dst.write_bytes(data)
                done[0] += 1
                if done[0] % 100 == 0 or done[0] == len(entries):
                    print(f"  KITTI fetched {done[0]}/{len(entries)} files ({time.time()-t0:.1f}s)", flush=True)
                return True
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Failed fetching {fn}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(fetch_entry, entries))

    print(f"DONE KITTI drive_0009 (image_02 + oxts) in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
