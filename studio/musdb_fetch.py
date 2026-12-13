"""Fetch MUSDB18-HQ test tracks for the benchmark without downloading the whole 22.7 GB zip.

    python studio/musdb_fetch.py [--tracks N | --names "A - B" ...] [--dest work/bench/musdb18hq]

Zenodo serves the zip with HTTP range support, so the central directory and then only the wanted members are read.
MUSDB18-HQ (Rafii et al., 2019, https://zenodo.org/records/3338373) is licensed for educational/non-commercial
research use; it is used here only to measure separation quality locally.
"""
import argparse
import io
import os
import sys
import time
import urllib.request
import zipfile

URL = "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1"
STEMS = ("mixture", "vocals", "drums", "bass", "other")


class HTTPRange(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "hankify-studio"}), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            self.url = r.url            # follow the redirect once

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "hankify-studio"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except Exception:  # noqa: BLE001 - transient network error: retry
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_member(url, zf, info, dest, threads=12, part=8 << 20):
    """Download one member's bytes with parallel range requests (Zenodo caps each connection at ~0.6 MB/s), then
    inflate if needed and check the CRC-32 recorded in the zip."""
    import concurrent.futures as cf
    import struct
    import zlib
    raw = HTTPRange(url)
    raw.seek(info.header_offset)
    head = raw.read(30)
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    size = info.compress_size

    def get(a):
        b = min(size, a + part) - 1
        for attempt in range(6):
            try:
                req = urllib.request.Request(raw.url, headers={"Range": f"bytes={start + a}-{start + b}", "User-Agent": "hankify-studio"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = r.read()
                if len(data) == b - a + 1:
                    return a, data
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"range {a}-{b} failed")
    buf = bytearray(size)
    with cf.ThreadPoolExecutor(threads) as ex:
        for a, data in ex.map(get, range(0, size, part)):
            buf[a:a + len(data)] = data
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(bytes(buf), -15)
    elif info.compress_type == zipfile.ZIP_STORED:
        data = bytes(buf)
    else:
        raise RuntimeError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise RuntimeError(f"CRC mismatch for {info.filename}")
    with open(dest + ".part", "wb") as f:
        f.write(data)
    os.replace(dest + ".part", dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work", "bench", "musdb18hq"))
    ap.add_argument("--tracks", type=int, default=50, help="how many test tracks (alphabetical), default all 50")
    ap.add_argument("--every", type=int, default=1, help="take every Nth test track (the benchmark subset uses 5)")
    ap.add_argument("--names", nargs="*", help="exact test track folder names instead of the first N")
    ap.add_argument("--list", action="store_true", help="only list the test tracks")
    a = ap.parse_args()
    z = zipfile.ZipFile(io.BufferedReader(HTTPRange(URL), buffer_size=8 << 20))
    tracks = sorted({n.split("/")[1] for n in z.namelist() if n.startswith("test/") and n.count("/") >= 2 and n.split("/")[1]})
    if a.list:
        print("\n".join(tracks))
        return
    want = [t for t in tracks if t in set(a.names)] if a.names else tracks[::a.every][:a.tracks]
    for i, t in enumerate(want):
        folder = os.path.join(a.dest, "test", t)
        os.makedirs(folder, exist_ok=True)
        for stem in STEMS:
            dest = os.path.join(folder, stem + ".wav")
            info = z.getinfo(f"test/{t}/{stem}.wav")
            if os.path.isfile(dest) and os.path.getsize(dest) == info.file_size:
                continue
            t0 = time.time()
            fetch_member(URL, z, info, dest)
            print(f"[{i + 1}/{len(want)}] {t}/{stem}.wav {info.file_size / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
    print("done:", len(want), "tracks in", os.path.join(a.dest, "test"))


if __name__ == "__main__":
    sys.exit(main())
