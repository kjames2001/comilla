#!/usr/bin/env python3
"""Let pip resolve the exact wheel set, fetch the files in parallel, install offline.

pip's own downloads are single-connection and throttled on this network, so:
  1. `pip install --dry-run --report` resolves versions and wheel URLs
     (metadata only, using PEP 658 so no full wheel downloads)
  2. parallel_fetch.py downloads each wheel
  3. `pip install --no-index` installs from the local files
"""
import json
import os
import subprocess
import sys

VENV = "/root/work/comilla-android/export-venv"
PIP = f"{VENV}/bin/pip"
WHEELS = "/root/work/wheels"
REPORT = "/root/work/pip_report.json"
REQS = sys.argv[1:] or ["safetensors", "onnx", "onnxruntime", "numpy"]


def main():
    os.makedirs(WHEELS, exist_ok=True)
    subprocess.run(
        [PIP, "install", "--dry-run", "--ignore-installed", "--quiet",
         "--report", REPORT, *REQS],
        check=True,
    )
    with open(REPORT) as f:
        report = json.load(f)

    files = []
    for item in report["install"]:
        info = item["download_info"]
        url = info["url"]
        name = url.rsplit("/", 1)[-1]
        files.append((item["metadata"]["name"], url, os.path.join(WHEELS, name)))

    for pkg, url, dest in files:
        print(pkg, "->", os.path.basename(dest), flush=True)
        if os.path.exists(dest):
            continue
        subprocess.run([sys.executable, "/root/work/parallel_fetch.py", url, dest, "8"], check=True)

    subprocess.run([PIP, "install", "-q", "--no-index", *[d for _, _, d in files]], check=True)
    print("WHEELS_INSTALLED", flush=True)


if __name__ == "__main__":
    sys.exit(main())
