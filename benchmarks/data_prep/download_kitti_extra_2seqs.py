"""Fast selective HTTP-Range downloader for 2 additional KITTI Raw 2011_09_26 driving sequences
so our non-UAV ground autonomous driving benchmark has 3 diverse sequences (matching 3 UZH + 3 EuRoC = 9 total!):
  - 2011_09_26_drive_0009_sync (already downloaded: 447 frames / 46.2s, City/Residential mixed turns & braking)
  - 2011_09_26_drive_0051_sync (City street / intersections & urban traffic)
  - 2011_09_26_drive_0056_sync (Road / higher-speed curves & slopes)
  (with fallback candidates drive_0019 / drive_0036 if any URL is unavailable)

Downloads ONLY image_02 (left color rectified pinhole camera) + oxts (IMU + OXTS RT 3003 6-DoF GT).
"""
import concurrent.futures
import struct
import time
import zlib
from pathlib import Path

import requests

ROOT = Path(__file__).parent
CANDIDATES = [
    ("2011_09_26_drive_0051", "kitti_drive_0051"),
    ("2011_09_26_drive_0056", "kitti_drive_0056"),
    ("2011_09_26_drive_0019", "kitti_drive_0019"),
    ("2011_09_26_drive_0036", "kitti_drive_0036"),
]


def download_kitti_drive(drive_id: str, out_subdir: str):
    url = f"https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{drive_id}/{drive_id}_sync.zip"
    out_dir = ROOT / out_subdir
    out_dir.mkdir(exist_ok=True)

    head = requests.head(url, timeout=20)
    if head.status_code != 200:
        print(f"SKIP {drive_id}: HTTP {head.status_code}", flush=True)
        return False
    sz = int(head.headers["Content-Length"])
    print(f"[{drive_id}] zip size: {sz/1e6:.1f} MB", flush=True)

    tail_len = min(sz, 262144)
    tail = requests.get(url, headers={"Range": f"bytes={sz-tail_len}-{sz-1}"}, timeout=30).content
    eocd = tail.rfind(b"PK\x05\x06")
    assert eocd >= 0, "EOCD not found"
    cd_sz, cd_off = struct.unpack_from("<II", tail, eocd + 12)
    if cd_off == 0xFFFFFFFF or cd_sz == 0xFFFFFFFF:
        z64 = tail.rfind(b"PK\x06\x06")
        cd_sz, cd_off = struct.unpack_from("<QQ", tail, z64 + 40)

    cd = requests.get(url, headers={"Range": f"bytes={cd_off}-{cd_off+cd_sz-1}"}, timeout=30).content
    entries = []
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        csz, usz, fnl, exl, cml = struct.unpack_from("<IIHHH", cd, pos + 20)
        lho = struct.unpack_from("<I", cd, pos + 42)[0]
        fn = cd[pos + 46 : pos + 46 + fnl].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + fnl : pos + 46 + fnl + exl]
        if not fn.endswith("/") and ("/image_02/" in fn or "/oxts/" in fn):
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
    print(f"[{drive_id}] selected {len(entries)} files (image_02 + oxts ONLY): {tot_mb:.1f} MB", flush=True)

    t0 = time.time()
    done = [0]

    def fetch_entry(item):
        fn, comp_method, lho, csz = item
        dst = out_dir / fn
        if dst.exists() and dst.stat().st_size > 0:
            done[0] += 1
            return True
        dst.parent.mkdir(parents=True, exist_ok=True)
        end_byte = min(sz - 1, lho + 30 + len(fn) + 256 + csz)
        for attempt in range(6):
            try:
                r = requests.get(url, headers={"Range": f"bytes={lho}-{end_byte}"}, timeout=45)
                buf = r.content
                assert buf[:4] == b"PK\x03\x04"
                fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
                d0 = 30 + fn_len + ex_len
                payload = buf[d0 : d0 + csz]
                if len(payload) < csz:
                    r2 = requests.get(url, headers={"Range": f"bytes={lho+d0}-{lho+d0+csz-1}"}, timeout=45)
                    payload = r2.content
                data = zlib.decompress(payload, -zlib.MAX_WBITS) if comp_method == 8 else payload
                dst.write_bytes(data)
                done[0] += 1
                if done[0] % 150 == 0 or done[0] == len(entries):
                    print(f"  [{drive_id}] fetched {done[0]}/{len(entries)} ({time.time()-t0:.1f}s)", flush=True)
                return True
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"Failed fetching {fn}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(fetch_entry, entries))
    print(f"DONE {drive_id} in {time.time()-t0:.1f}s -> {out_dir}", flush=True)
    return True


def main():
    got = 0
    for drive_id, out_sub in CANDIDATES:
        if got >= 2:
            break
        if download_kitti_drive(drive_id, out_sub):
            got += 1
    print(f"Finished downloading {got} extra KITTI sequences!", flush=True)


if __name__ == "__main__":
    main()
