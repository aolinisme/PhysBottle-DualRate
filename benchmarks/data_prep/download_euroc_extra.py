"""Download & extract two additional diverse EuRoC MAV sequences via 16-stream HTTP Range:
  1. V1_03_difficult (fast aggressive Vicon flight with motion blur) from vicon_room1.zip
  2. MH_01_easy (dark industrial machine hall, completely different environment) from machine_hall.zip

Extracts ONLY cam0 + imu0 + state_groundtruth_estimate0 to save disk/time.
"""
import concurrent.futures
import struct
import time
import zipfile
import zlib
from pathlib import Path

import requests

ROOT = Path(__file__).parent

TARGETS = [
    (
        "V1_03_difficult",
        [
            "https://hf-mirror.com/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/vicon_room1.zip",
            "https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/vicon_room1.zip",
        ],
        "V1_03_difficult.zip",
    ),
    (
        "MH_01_easy",
        [
            "https://hf-mirror.com/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/machine_hall.zip",
            "https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/machine_hall.zip",
        ],
        "MH_01_easy.zip",
    ),
]


def resolve_url(urls):
    for u in urls:
        try:
            h = requests.head(u, allow_redirects=True, timeout=20)
            if h.status_code == 200 and int(h.headers.get("Content-Length", 0)) > 1e9:
                print(f"Using mirror: {u}", flush=True)
                return h.url, int(h.headers["Content-Length"])
        except Exception as e:
            print(f"Skip {u}: {e}", flush=True)
    raise RuntimeError(f"No mirror available for {urls}")


def find_entry_in_zip64(cdn, sz_total, suffix):
    tail = requests.get(cdn, headers={"Range": f"bytes={sz_total-65536}-{sz_total-1}"}, timeout=25).content
    z64 = tail.rfind(b"PK\x06\x06")
    assert z64 >= 0, "ZIP64 EOCD not found"
    cd_sz, cd_off = struct.unpack_from("<QQ", tail, z64 + 40)
    cd = requests.get(cdn, headers={"Range": f"bytes={cd_off}-{cd_off+cd_sz-1}"}, timeout=25).content
    pos = 0
    while pos < len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        comp_method = struct.unpack_from("<H", cd, pos + 10)[0]
        csz, usz, fnl, exl, cml = struct.unpack_from("<IIHHH", cd, pos + 20)
        lho = struct.unpack_from("<I", cd, pos + 42)[0]
        fn = cd[pos + 46 : pos + 46 + fnl].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + fnl : pos + 46 + fnl + exl]
        if fn.endswith(suffix):
            # Parse ZIP64 extra field if any field is 0xFFFFFFFF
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
            return fn, comp_method, lho, csz, usz
        pos += 46 + fnl + exl + cml
    raise RuntimeError(f"Entry ending with {suffix} not found in central directory")


def download_and_extract(seq_name, urls, suffix):
    out_dir = ROOT / f"euroc_{seq_name}"
    out_zip = ROOT / f"{seq_name}.zip"
    if out_dir.exists() and (out_dir / "mav0/imu0/data.csv").exists():
        print(f"[SKIP] Already extracted: {out_dir}", flush=True)
        return

    if not out_zip.exists():
        cdn, sz_total = resolve_url(urls)
        fn, comp_method, lho, comp_size, uncomp_size = find_entry_in_zip64(cdn, sz_total, suffix)
        lh = requests.get(cdn, headers={"Range": f"bytes={lho}-{lho+255}"}, timeout=20).content
        assert lh[:4] == b"PK\x03\x04", f"Bad local header: {lh[:4]}"
        fn_len, ex_len = struct.unpack_from("<HH", lh, 26)
        data_start = lho + 30 + fn_len + ex_len
        print(
            f"[{seq_name}] Found {fn}: method={comp_method}, data_start={data_start}, "
            f"comp={comp_size/1e6:.1f} MB, uncomp={uncomp_size/1e6:.1f} MB",
            flush=True,
        )

        raw_part = ROOT / f"{seq_name}.raw.part"
        chunk = 8 * 1024 * 1024
        ranges = [
            (i, data_start + i, min(data_start + i + chunk - 1, data_start + comp_size - 1))
            for i in range(0, comp_size, chunk)
        ]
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
                        if idx % 10 == 0 or done_bytes[0] == comp_size:
                            el = time.time() - t0
                            print(
                                f"  [{seq_name}] {done_bytes[0]/1e6:.1f}/{comp_size/1e6:.1f} MB "
                                f"({done_bytes[0]/1e6/max(el,0.1):.2f} MB/s)",
                                flush=True,
                            )
                        return True
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError(f"[{seq_name}] Chunk {idx} failed")

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(fetch, enumerate(ranges)))

        if comp_method == 8:
            print(f"[{seq_name}] Inflating deflate stream...", flush=True)
            decomp = zlib.decompressobj(-zlib.MAX_WBITS)
            with open(raw_part, "rb") as fin, open(out_zip, "wb") as fout:
                while True:
                    buf = fin.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(decomp.decompress(buf))
                fout.write(decomp.flush())
            raw_part.unlink(missing_ok=True)
        else:
            raw_part.rename(out_zip)
        print(f"[{seq_name}] Ready zip: {out_zip.stat().st_size/1e6:.1f} MB", flush=True)

    out_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(out_zip, "r") as zf:
        members = [
            m for m in zf.namelist()
            if (
                m.startswith("mav0/cam0/")
                or m.startswith("mav0/imu0/")
                or m.startswith("mav0/state_groundtruth_estimate0/")
            )
        ]
        print(f"[{seq_name}] Extracting {len(members)} files (cam0+imu0+GT)...", flush=True)
        zf.extractall(out_dir, members=members)
    # Remove large zip after clean extraction to keep disk tidy
    if (out_dir / "mav0/imu0/data.csv").exists():
        out_zip.unlink(missing_ok=True)
    print(f"[{seq_name}] Extracted cleanly -> {out_dir}", flush=True)


def main():
    for seq_name, urls, suffix in TARGETS:
        download_and_extract(seq_name, urls, suffix)


if __name__ == "__main__":
    main()
