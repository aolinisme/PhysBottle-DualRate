"""Extract ONLY V1_02_medium.zip (668.0 MB) from GlowBond/EuRoC_MAV_Dataset/vicon_room1.zip
via 16-stream HTTP Range requests, then decompress cam0 + imu0 + state_groundtruth_estimate0.
"""
import concurrent.futures
import os
import struct
import time
import zipfile
import zlib
from pathlib import Path

import requests

ROOT = Path(__file__).parent
OUT_ZIP = ROOT / "V1_02_medium.zip"
OUT_DIR = ROOT / "euroc_V1_02_medium"
URLS = [
    "https://hf-mirror.com/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/vicon_room1.zip",
    "https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/vicon_room1.zip",
]
LHO = 872423291  # exact local header offset for vicon_room1/V1_02_medium/V1_02_medium.zip


def resolve_url():
    for u in URLS:
        try:
            h = requests.head(u, allow_redirects=True, timeout=15)
            if h.status_code == 200 and int(h.headers.get("Content-Length", 0)) > 5e9:
                print(f"Using mirror: {u}", flush=True)
                return h.url
        except Exception as e:
            print(f"Skip {u}: {e}", flush=True)
    raise RuntimeError("No mirror available")


def main():
    if OUT_DIR.exists() and (OUT_DIR / "mav0/imu0/data.csv").exists():
        print("Already extracted:", OUT_DIR)
        return

    if not OUT_ZIP.exists():
        cdn = resolve_url()
        # 1. Read local file header at LHO (first 256 bytes) to get exact data start & compressed size
        lh = requests.get(cdn, headers={"Range": f"bytes={LHO}-{LHO+255}"}, timeout=20).content
        assert lh[:4] == b"PK\x03\x04", f"Bad local header: {lh[:4]}"
        comp_method = struct.unpack_from("<H", lh, 8)[0]
        fn_len, ex_len = struct.unpack_from("<HH", lh, 26)
        data_start = LHO + 30 + fn_len + ex_len
        # Get exact compressed size from ZIP64 central directory (known = 667,976,772 or read from CD)
        sz_total = int(requests.head(cdn, timeout=15).headers["Content-Length"])
        tail = requests.get(cdn, headers={"Range": f"bytes={sz_total-65536}-{sz_total-1}"}, timeout=20).content
        z64 = tail.rfind(b"PK\x06\x06")
        cd_sz, cd_off = struct.unpack_from("<QQ", tail, z64 + 40)
        cd = requests.get(cdn, headers={"Range": f"bytes={cd_off}-{cd_off+cd_sz-1}"}, timeout=20).content
        pos = 0
        comp_size = None
        while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
            csz, usz, fnl, exl, cml = struct.unpack_from("<IIHHH", cd, pos + 20)
            fn = cd[pos + 46 : pos + 46 + fnl].decode("utf-8", errors="replace")
            if fn.endswith("V1_02_medium.zip"):
                comp_size = csz
                break
            pos += 46 + fnl + exl + cml
        assert comp_size is not None and comp_size > 600_000_000
        print(f"Found V1_02_medium.zip: method={comp_method}, data_start={data_start}, comp_size={comp_size/1e6:.2f} MB", flush=True)

        raw_part = ROOT / "V1_02_medium.deflate.part"
        chunk = 8 * 1024 * 1024  # 8 MB chunks -> 84 chunks
        ranges = [(i, data_start + i, min(data_start + i + chunk - 1, data_start + comp_size - 1))
                  for i in range(0, comp_size, chunk)]
        with open(raw_part, "wb") as f:
            f.truncate(comp_size)

        t0 = time.time()
        done_bytes = [0]

        def fetch(item):
            idx, (rel_off, s, e) = item
            expected = e - s + 1
            for attempt in range(8):
                try:
                    sess = requests.Session()
                    r = sess.get(cdn, headers={"Range": f"bytes={s}-{e}"}, timeout=60)
                    if r.status_code in (200, 206) and len(r.content) == expected:
                        with open(raw_part, "r+b") as f:
                            f.seek(rel_off)
                            f.write(r.content)
                        done_bytes[0] += expected
                        if idx % 8 == 0 or done_bytes[0] == comp_size:
                            el = time.time() - t0
                            print(
                                f"  Downloaded {done_bytes[0]/1e6:.1f}/{comp_size/1e6:.1f} MB "
                                f"({done_bytes[0]/1e6/max(el,0.1):.2f} MB/s)",
                                flush=True,
                            )
                        return True
                except Exception as ex:
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"Chunk {idx} failed after 8 attempts")

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(fetch, enumerate(ranges)))

        print(f"Download complete in {time.time()-t0:.1f}s! Inflating inner V1_02_medium.zip...", flush=True)
        decomp = zlib.decompressobj(-zlib.MAX_WBITS)
        with open(raw_part, "rb") as fin, open(OUT_ZIP, "wb") as fout:
            while True:
                buf = fin.read(4 * 1024 * 1024)
                if not buf:
                    break
                fout.write(decomp.decompress(buf))
            fout.write(decomp.flush())
        raw_part.unlink(missing_ok=True)
        print(f"Inflated {OUT_ZIP.name}: {OUT_ZIP.stat().st_size/1e6:.1f} MB", flush=True)

    # Extract ONLY cam0, imu0, state_groundtruth_estimate0 (skip cam1 right stereo to save disk/time)
    OUT_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        members = [
            m for m in zf.namelist()
            if any(m.startswith(p) for p in [
                "mav0/cam0/",
                "mav0/imu0/",
                "mav0/state_groundtruth_estimate0/",
                "mav0/vicon0/",
            ])
        ]
        print(f"Extracting {len(members)} files to {OUT_DIR}...", flush=True)
        zf.extractall(OUT_DIR, members=members)
    print("DONE extracting EuRoC MAV V1_02_medium!", flush=True)


if __name__ == "__main__":
    main()
