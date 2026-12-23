#!/usr/bin/env python3
"""N-best CTC beam + character n-gram LM rescoring, evaluated on zh fixtures.

    LANG_CODE=zh ./export-venv/bin/python export/lm_rescore.py \
        fixtures_zh/face_*.mp4 export/vsr_zh_q8mm.onnx \
        --ref fixtures_zh/meta_test.csv --lm /root/work/zh_lm.blm \
        --lambdas 0.5,1,2,4 --topk 20

Reports whole-clip CER for: greedy, beam-only, beam+LM (lambda sweep), LM-only.
"""
import math
import os
import sys
import time

os.environ.setdefault("LANG_CODE", "zh")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from mediapipe.tasks.python import BaseOptions  # noqa: E402
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode  # noqa: E402

import beam_test as B  # noqa: E402  (ctc_beam, decode_ids, lev, load_refs)
import e2e_test as E  # noqa: E402


def ctc_nbest(logits, beam=32, topk=32, K=20):
    """Top-K CTC hypotheses: list of (prefix_ids, acoustic_logp), best first."""
    T, V = logits.shape
    x = logits.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    lp = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
    neg = -lp
    k = min(topk, V - 2)
    states = [((), -1, 0.0)]
    for t in range(T):
        cand = np.argpartition(neg[t, 1:V - 1], k - 1)[:k] + 1
        cand = np.concatenate(([0], cand))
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
    ranked = sorted(best.items(), key=lambda kv: -kv[1])[:K]
    return [(pr, p) for pr, p in ranked]


class LM:
    """Character n-gram LM. Backend: kenlm (.blm/.arpa) or pure python (.pkl)."""

    def __init__(self, path):
        if path.endswith(".pkl"):
            from build_py_lm import PyLM
            self.m = PyLM(path)
            self.kind = "py"
        else:
            import kenlm
            self.m = kenlm.Model(path)
            self.kind = "kenlm"

    def logp(self, text):
        """Natural-log probability of the full string."""
        if self.kind == "kenlm":
            return self.m.score(text) * math.log(10)
        return self.m.logp(text)


def main():
    args = sys.argv[1:]
    clips, model, ref_path, lm_path = [], None, None, None
    lambdas = [0.5, 1.0, 2.0, 4.0]
    topk = 20
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--ref":
            i += 1; ref_path = args[i]
        elif a == "--lm":
            i += 1; lm_path = args[i]
        elif a == "--lambdas":
            i += 1; lambdas = [float(x) for x in args[i].split(",")]
        elif a == "--topk":
            i += 1; topk = int(args[i])
        elif a.endswith(".onnx"):
            model = a
        else:
            clips.append(a)
        i += 1

    refs = B.load_refs(ref_path) if ref_path else {}
    lm = LM(lm_path)
    units = E.load_vocab()
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])

    results = {}  # method -> {clip: hyp_chars}
    for clip in clips:
        stem = os.path.splitext(os.path.basename(clip))[0]
        ref = refs.get(stem.removeprefix("face_"), "")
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

        finals = {"greedy": [], "beam": []}
        for lam in lambdas:
            finals[f"lm{lam:g}"] = []
        finals["lmonly"] = []

        for frames, final in windows:
            if not final:
                continue
            x = np.stack([f[1] for f in frames]).astype(np.float32)
            x = ((x / 255.0 - 0.421) / 0.165)[None]
            logits = sess.run(None, {"pixels": x})[0][0]
            greedy = E.decode_greedy(logits, units)
            finals["greedy"].append(greedy)
            nbest = ctc_nbest(logits, beam=32, topk=32, K=topk)
            if not nbest:
                continue
            finals["beam"].append(B.decode_ids(list(nbest[0][0]), units))
            scored = []
            for prefix, ap in nbest:
                hyp = B.decode_ids(list(prefix), units)
                lp = lm.logp(hyp.replace(" ", "")) if hyp.strip() else -99.0
                scored.append((ap, lp, len(hyp), hyp))
            for lam in lambdas:
                best = max(scored, key=lambda s: s[0] + lam * (s[1] / max(1, s[2])))
                finals[f"lm{lam:g}"].append(best[3])
            best_lm = max(scored, key=lambda s: s[1] / max(1, s[2]))
            finals["lmonly"].append(best_lm[3])

        for method, parts in finals.items():
            results.setdefault(method, {})[stem] = "".join(parts)
        print(f"done {stem}: {len(windows)} windows", flush=True)

    # ---- report
    print("\n=== whole-clip CER ===")
    methods = ["greedy", "beam"] + [f"lm{lam:g}" for lam in lambdas] + ["lmonly"]
    header = "clip".ljust(24) + "".join(m.ljust(9) for m in methods)
    print(header)
    tot = {m: [0, 0] for m in methods}
    for c in clips:
        stem = os.path.splitext(os.path.basename(c))[0]
        ref = refs.get(stem.removeprefix("face_"), "")
        if not ref:
            continue
        row = stem.ljust(24)
        n = len(ref)
        for m in methods:
            hyp = results.get(m, {}).get(stem, "")
            e = B.lev(ref, hyp)
            row += f"{(e / n):9.1%}"
            tot[m][0] += e
            tot[m][1] += n
        print(row)
    row = "TOTAL".ljust(24)
    for m in methods:
        e, n = tot[m]
        row += f"{(e / n if n else 0):9.1%}"
    print(row)


if __name__ == "__main__":
    main()
