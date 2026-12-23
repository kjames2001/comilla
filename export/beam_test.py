#!/usr/bin/env python3
"""CTC beam search vs greedy on the shipped ONNX models.

    LANG_CODE=en ./export-venv/bin/python export/beam_test.py fixtures/en.mp4 export/vsr_en_q8mm.onnx
    LANG_CODE=zh ./export-venv/bin/python export/beam_test.py fixtures_zh/face_*.mp4 export/vsr_zh_q8mm.onnx --ref fixtures_zh/meta_test.csv

Reference text is looked up by clip stem (the "face_" prefix is stripped for
Chinese-LiPS files). Without --ref, outputs are printed for eyeballing.
"""
import csv
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

os.environ.setdefault("LANG_CODE", "en")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2e_test as E  # noqa: E402  (reads LANG_CODE at import)


def ctc_beam(logits, beam=8, topk=32):
    """Plain CTC beam search (no language model). logits: (T, V) float32.

    Ids: 0 = blank, 1..N = tokens, N+1 = eos (ignored, like greedy).
    Returns the token-id list of the best hypothesis.
    """
    T, V = logits.shape
    x = logits.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    lp = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
    neg = -lp
    k = min(topk, V - 2)
    states = [((), -1, 0.0)]  # (prefix, last_label, logp)
    for t in range(T):
        cand = np.argpartition(neg[t, 1:V - 1], k - 1)[:k] + 1
        cand = np.concatenate(([0], cand))  # blank always a candidate
        new = []
        for prefix, last, p in states:
            for l in cand:
                l = int(l)
                if l == 0:
                    new.append((prefix, -1, p + lp[t, 0]))
                elif l == last:
                    new.append((prefix, l, p + lp[t, l]))
                else:
                    new.append((prefix + (l,), l, p + lp[t, l]))
        new.sort(key=lambda s: -s[2])
        states = new[:beam]
    best = {}
    for prefix, _, p in states:
        if prefix not in best or p > best[prefix]:
            best[prefix] = p
    if not best:
        return []
    return list(max(best, key=lambda pr: best[pr]))


def decode_ids(ids, units):
    out = []
    for i in ids:
        tok = units[i]
        if tok.startswith("\u2581"):
            out.append(" " + tok[1:])
        else:
            out.append(tok)
    joined = "".join(out)
    return E.fmt(joined) if E.LANG == "en" else "".join(joined.split())


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_refs(path):
    refs = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            refs[row["ID"].strip()] = row.get("TEXT", "").strip()
    return refs


def main():
    args = sys.argv[1:]
    skip_next = False
    clips = []
    for a in args:
        if skip_next:
            skip_next = False
            continue
        if a in ("--widths", "--ref"):
            skip_next = True
            continue
        if a.startswith("--"):
            continue
        clips.append(a)
    model = next((c for c in clips if c.endswith(".onnx")), None)
    if model is None:
        raise SystemExit("usage: beam_test.py <clip...> <model.onnx> [--ref refs.csv] [--widths 4,8,16]")
    clips = [c for c in clips if c != model]
    widths = [4, 8, 16]
    if "--widths" in args:
        widths = [int(w) for w in args[args.index("--widths") + 1].split(",")]
    refs = load_refs(args[args.index("--ref") + 1]) if "--ref" in args else {}

    units = E.load_vocab()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    tracker, rec = E.MouthTracker(), E.Recording()

    for clip in clips:
        # VIDEO mode keeps state; a fresh landmarker per clip keeps timestamps valid.
        lmk = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.join(E.ASSETS, "face_landmarker.task")),
            running_mode=RunningMode.VIDEO, num_faces=1))
        tracker, rec = E.MouthTracker(), E.Recording()
        cap = cv2.VideoCapture(clip)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        idx = 0
        windows = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = idx / fps
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            res = lmk.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
            f = tracker.frame(gray, res.face_landmarks[0], t) if len(res.face_landmarks) == 1 else None
            if f is not None:
                rec.append(f)
                while (w := rec.next()) is not None:
                    windows.append(w)
            idx += 1
        cap.release()
        rec.end_utterance()
        while (w := rec.next()) is not None:
            windows.append(w)
        try:
            lmk.close()
        except Exception:
            pass

        stem = os.path.splitext(os.path.basename(clip))[0]
        ref = refs.get(stem.removeprefix("face_"), "")
        all_greedy, all_beam = [], []
        all_fg, all_fb = [], []
        print(f"\n=== {stem}  windows={len(windows)}  ref={ref[:40]}")
        for wi, (frames, final) in enumerate(windows):
            x = np.stack([f[1] for f in frames]).astype(np.float32)
            x = ((x / 255.0 - 0.421) / 0.165)[None]
            logits = sess.run(None, {"pixels": x})[0][0]
            t_g = time.perf_counter()
            greedy = E.decode_greedy(logits, units)
            dt_g = time.perf_counter() - t_g
            texts = {"greedy": greedy}
            row = f"  w{wi}{'F' if final else ' '} greedy({dt_g*1000:.0f}ms): {greedy}"
            for wdt in widths:
                t_b = time.perf_counter()
                beam = decode_ids(ctc_beam(logits, beam=wdt), units)
                dt_b = time.perf_counter() - t_b
                texts[f"b{wdt}"] = beam
                mark = "=" if beam == greedy else "!"
                row += f" | b{wdt}{mark}({dt_b*1000:.0f}ms): {beam}"
            all_greedy.append(greedy)
            all_beam.append(texts[f"b{widths[-1]}"])
            if final:
                all_fg.append(greedy)
                all_fb.append(texts[f"b{widths[-1]}"])
            print(row)
            if ref and final and E.LANG == "zh":
                n = max(1, len(ref))
                parts = [f"{k}={lev(ref, v.replace(' ', '')) / n:.1%}" for k, v in texts.items()]
                print("      CER vs ref: " + "  ".join(parts))
        # Summary: where did beam diverge from greedy, and aggregate CER.
        diff = sum(1 for g, b in zip(all_greedy, all_beam) if g != b)
        print(f"  SUMMARY {stem}: windows={len(all_greedy)} beam!=greedy in {diff}")
        if refs and E.LANG == "zh":
            ref2 = refs.get(stem.removeprefix("face_"), "")
            if ref2:
                for label, seq in (("greedy", all_fg), ("beam", all_fb)):
                    hyp = "".join(seq)
                    print(f"    whole-clip {label}: CER={lev(ref2, hyp) / max(1, len(ref2)):.1%}  ({hyp[:30]}...)")


if __name__ == "__main__":
    main()
