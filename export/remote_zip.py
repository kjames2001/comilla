#!/usr/bin/env python3
"""List / extract members of a remote zip using HTTP Range requests only.

    remote_zip.py URL list [N]
    remote_zip.py URL get MEMBER DEST
"""
import io
import sys
import urllib.request
import zipfile


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def main():
    url, cmd = sys.argv[1], sys.argv[2]
    zf = zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=1 << 20))
    if cmd == "list":
        names = zf.infolist()
        print("members:", len(names))
        for i in names[: int(sys.argv[3]) if len(sys.argv) > 3 else 40]:
            print(f"{i.file_size:>10}  {i.filename}")
    elif cmd == "get":
        with zf.open(sys.argv[3]) as src, open(sys.argv[4], "wb") as dst:
            dst.write(src.read())
        print("extracted", sys.argv[3])


if __name__ == "__main__":
    main()
