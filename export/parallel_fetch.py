#!/usr/bin/env python3
"""Parallel range downloader with per-chunk resume. Usage:
    parallel_fetch.py URL DEST [WORKERS]
Requires server Range support (HF, download.pytorch.org, etc.).
"""
import os
import sys
import time
import urllib.request
import threading

URL = sys.argv[1]
DEST = sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
PART_DIR = DEST + ".parts"


def total_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url, start, end, part_path):
    """Download [start, end] into part_path with resume; return bytes fetched."""
    expected = end - start + 1
    attempt = 0
    while True:
        attempt += 1
        have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        if have >= expected:
            return have
        req = urllib.request.Request(url)
        req.add_header("Range", f"bytes={start + have}-{end}")
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                # A server that ignores Range returns 200 + the full body;
                # writing that into a part would corrupt the stitch.
                if r.status != 206:
                    raise RuntimeError(f"server ignored Range (HTTP {r.status})")
                with open(part_path, "ab") as f:
                    remaining = expected - have
                    while remaining > 0:
                        chunk = r.read(min(1 << 17, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
        except RuntimeError:
            raise
        except Exception:
            if attempt > 40:
                raise
            time.sleep(min(2 * attempt, 15))


def supports_ranges(url):
    req = urllib.request.Request(url)
    req.add_header("Range", "bytes=0-0")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 206
    except Exception:
        return False


def single_stream(url, dest):
    """Fallback for servers without Range support: plain resumable-less stream."""
    t0 = time.time()
    with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 17)
            if not chunk:
                break
            f.write(chunk)
    print(f"DONE {os.path.getsize(dest)} bytes in {time.time() - t0:.0f}s (single stream)", flush=True)


def main():
    size = total_size(URL)
    if not supports_ranges(URL):
        single_stream(URL, DEST)
        return
    os.makedirs(PART_DIR, exist_ok=True)
    n = WORKERS
    chunk = (size + n - 1) // n
    ranges = [(i * chunk, min((i + 1) * chunk, size) - 1) for i in range(n) if i * chunk < size]
    threads = []
    t0 = time.time()
    for idx, (s, e) in enumerate(ranges):
        part = os.path.join(PART_DIR, f"part{idx:02d}")
        th = threading.Thread(target=fetch_range, args=(URL, s, e, part), daemon=True)
        th.start()
        threads.append(th)

    last = 0
    while any(th.is_alive() for th in threads):
        time.sleep(5)
        got = sum(os.path.getsize(os.path.join(PART_DIR, f)) for f in os.listdir(PART_DIR))
        rate = (got - last) / 5 / 1024
        last = got
        print(f"{got / 1e6:.1f}/{size / 1e6:.1f} MB  {rate:.0f} KB/s", flush=True)
    for th in threads:
        th.join()

    # verify and stitch
    for idx, (s, e) in enumerate(ranges):
        part = os.path.join(PART_DIR, f"part{idx:02d}")
        if os.path.getsize(part) != e - s + 1:
            print(f"part {idx} incomplete", file=sys.stderr)
            sys.exit(1)
    with open(DEST, "wb") as out:
        for idx in range(len(ranges)):
            part = os.path.join(PART_DIR, f"part{idx:02d}")
            with open(part, "rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    out.write(b)
    for f in os.listdir(PART_DIR):
        os.remove(os.path.join(PART_DIR, f))
    os.rmdir(PART_DIR)
    print(f"DONE {os.path.getsize(DEST)} bytes in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()