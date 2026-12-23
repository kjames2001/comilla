#!/usr/bin/env python3
"""Validate the Chinese ONNX model on Chinese-LiPS mouth-ROI clips (96x96, 25 fps).

    ./export-venv/bin/python export/zh_model_test.py export/vsr_zh_int8.onnx fixtures_zh
Prints hypothesis vs reference and character error rate (punctuation removed).
"""
import csv
import os
import sys
import unicodedata

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UNITS = os.path.join(ROOT, "android/app/src/main/assets/char_units.txt")


def load_units():
    table = {}
    for line in open(UNITS, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.strip():
            tok, idx = line.rsplit(" ", 1)
            table[int(idx)] = tok
    out = [""] * (max(table) + 1)
    for i, t in table.items():
        out[i] = t
    return out


def greedy(logits, units):
    s, prev = [], -1
    for b in logits.argmax(-1):
        b = int(b)
        if b == prev:
            continue
        prev = b
        if 0 < b < len(units) and units[b] not in ("", "<unk>"):
            s.append(units[b])
    return "".join(s)


def strip(t):
    return "".join(c for c in t if not unicodedata.category(c).startswith(("P", "Z", "S")))


def cer(ref, hyp):
    r, h = strip(ref), strip(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r)), len(r)


def main():
    model, folder = sys.argv[1], sys.argv[2]
    units = load_units()
    refs = {row["ID"]: row["TEXT"] for row in csv.DictReader(open(os.path.join(folder, "meta_valid.csv"), encoding="utf-8"))}
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    total_err = total_len = 0
    for name in sorted(f for f in os.listdir(folder) if f.endswith(".mp4")):
        cid = name[:-4]
        cap = cv2.VideoCapture(os.path.join(folder, name))
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            h, w = g.shape
            y0, x0 = (h - 88) // 2, (w - 88) // 2
            frames.append(g[y0:y0 + 88, x0:x0 + 88])
        x = ((np.stack(frames).astype(np.float32) / 255.0 - 0.421) / 0.165)[None]
        hyp = greedy(sess.run(None, {"pixels": x})[0][0], units)
        ref = refs.get(cid, "?")
        c, n = cer(ref, hyp)
        total_err += c * n
        total_len += n
        print(f"{cid}  frames={len(frames)}  CER={c:.1%}\n  REF: {ref}\n  HYP: {hyp}")
    print(f"\nOVERALL CER: {total_err / max(1, total_len):.1%} over {total_len} chars")


if __name__ == "__main__":
    main()
