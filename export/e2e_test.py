#!/usr/bin/env python3
"""End-to-end check of the Android pipeline on a real talking-face clip.

Line-by-line Python mirror of the Kotlin code (MouthTracker.kt, Recording.kt,
VsrEngine.kt, Vocab.kt) so the algorithm is validated on real frames before it
reaches a phone. Uses the same face_landmarker.task asset as the app.

    ./export-venv/bin/python export/e2e_test.py fixtures/en.mp4 export/vsr_int8.onnx
"""
import math
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "android/app/src/main/assets")

SIDE = 88
REFERENCE = [(102.07394306, 94.27230352), (156.36130542, 93.57815605), (129.31337323, 157.82299635)]
WINDOW, MAX_GAP = 0.24, 0.5
EYE_A = [33, 160, 158, 133, 153, 144]
EYE_B = [362, 385, 387, 263, 373, 380]
OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]


# ---------------------------------------------------------------- Similarity
class Similarity:
    def __init__(self, a, b, tx, ty):
        self.a, self.b, self.tx, self.ty = a, b, tx, ty

    def apply(self, p):
        return (self.a * p[0] - self.b * p[1] + self.tx, self.b * p[0] + self.a * p[1] + self.ty)

    def invert(self, p):
        qx, qy = p[0] - self.tx, p[1] - self.ty
        d = self.a ** 2 + self.b ** 2
        return ((self.a * qx + self.b * qy) / d, (-self.b * qx + self.a * qy) / d)

    @staticmethod
    def fit(src, dst):
        n = len(src)
        fx = sum(p[0] for p in src) / n; fy = sum(p[1] for p in src) / n
        gx = sum(p[0] for p in dst) / n; gy = sum(p[1] for p in dst) / n
        sxx = syy = cxx = cyy = cxy = cyx = 0.0
        for (x, y), (u, v) in zip(src, dst):
            xc, yc, xt, yt = x - fx, y - fy, u - gx, v - gy
            sxx += xc * xc; syy += yc * yc
            cxx += xc * xt; cyy += yc * yt; cxy += xc * yt; cyx += yc * xt
        d = sxx + syy
        if d < 1e-9:
            return None
        a = (cxx + cyy) / d
        b = (cxy - cyx) / d
        return Similarity(a, b, gx - (a * fx - b * fy), gy - (b * fx + a * fy))


# -------------------------------------------------------------- MouthTracker
class MouthTracker:
    def __init__(self):
        self.history = []

    def detect(self, w, h, lm):
        def pts(ids):
            return [(lm[i].x * w, lm[i].y * h) for i in ids]

        def mean(ps):
            return (sum(p[0] for p in ps) / len(ps), sum(p[1] for p in ps) / len(ps))

        outer, inner = pts(OUTER), pts(INNER)
        left, right = mean(pts(EYE_A)), mean(pts(EYE_B))
        mouth = mean(outer + inner)
        cross = (right[0] - left[0]) * (mouth[1] - left[1]) - (right[1] - left[1]) * (mouth[0] - left[0])
        if cross < 0:
            left, right = right, left
        if not (0 <= mouth[0] <= w and 0 <= mouth[1] <= h):
            return None
        if math.hypot(right[0] - left[0], right[1] - left[1]) < 1.0:
            return None
        return [left, right, mouth], inner, outer

    def frame(self, gray, lm, t):
        h, w = gray.shape
        face = self.detect(w, h, lm)
        if face is None:
            self.history.clear()
            return None
        anchors, inner, outer = face
        if self.history:
            last = self.history[-1][0]
            if t <= last or t - last > MAX_GAP:
                self.history.clear()
        self.history.append((t, anchors))
        while self.history and t - self.history[0][0] > WINDOW:
            self.history.pop(0)

        n = len(self.history)
        sums = [(sum(a[i][0] for _, a in self.history), sum(a[i][1] for _, a in self.history)) for i in range(3)]
        cur_x = sum(p[0] for p in anchors) / 3; cur_y = sum(p[1] for p in anchors) / 3
        hist_x = sum(s[0] for s in sums) / (3 * n); hist_y = sum(s[1] for s in sums) / (3 * n)
        sx, sy = cur_x - hist_x, cur_y - hist_y
        smoothed = [(s[0] / n + sx, s[1] / n + sy) for s in sums]

        tr = Similarity.fit(smoothed, REFERENCE)
        if tr is None:
            return None
        center = tr.apply(smoothed[2])
        pixels = self.crop(gray, tr, center)
        ti = [tr.apply(p) for p in inner]
        to = [tr.apply(p) for p in outer]
        width = max(p[0] for p in to) - min(p[0] for p in to)
        if width <= 0:
            return None
        openness = (max(p[1] for p in ti) - min(p[1] for p in ti)) / width
        return (t, pixels, openness)

    @staticmethod
    def crop(gray, tr, center):
        h, w = gray.shape
        g = gray.astype(np.float32)
        ox, oy = center[0] - SIDE / 2, center[1] - SIDE / 2
        out = np.zeros((SIDE, SIDE), np.uint8)

        def val(x, y):
            return 0.0 if (x < 0 or y < 0 or x >= w or y >= h) else g[y, x]

        for row in range(SIDE):
            for col in range(SIDE):
                px, py = tr.invert((ox + col + 0.5, oy + row + 0.5))
                sx, sy = px - 0.5, py - 0.5
                x0, y0 = math.floor(sx), math.floor(sy)
                fx, fy = sx - x0, sy - y0
                top = val(x0, y0) * (1 - fx) + val(x0 + 1, y0) * fx
                bot = val(x0, y0 + 1) * (1 - fx) + val(x0 + 1, y0 + 1) * fx
                out[row, col] = min(255, max(0, round(top * (1 - fy) + bot * fy)))
        return out


# ----------------------------------------------------------------- Recording
class Recording:
    def __init__(self):
        self.ready, self.frames = [], []
        self.previous, self.next_time, self.last_motion, self.last_read = None, 0.0, 0, 0

    def append(self, f):
        try:
            prev = self.previous
            if prev is None or f[0] <= prev[0] or f[0] - prev[0] >= 0.32:
                self.end_utterance()
                self.sample(f)
                self.next_time = f[0] + 0.04
                return
            while self.next_time <= f[0] + 0.0001:
                self.sample(prev if self.next_time - prev[0] < f[0] - self.next_time else f)
                self.next_time += 0.04
        finally:
            self.previous = f

    def sample(self, f):
        self.frames.append(f)
        if len(self.frames) < 6:
            return
        gaps = sorted(x[2] for x in self.frames[-6:])
        if gaps[4] - gaps[1] > (0.043 if self.last_motion == 0 else 0.020):
            self.last_motion = len(self.frames)
        if self.last_motion == 0:
            if len(self.frames) >= 10:
                self.frames.pop(0)
        elif len(self.frames) - self.last_motion >= 15:
            self.finish()
        elif len(self.frames) >= 230:
            cut = min(range(190, 206), key=lambda i: self.frames[i][2])
            self.ready.append((self.frames[:cut], True))
            del self.frames[:cut]
            self.last_motion -= cut
            self.last_read = 0

    def end_utterance(self):
        self.finish()
        self.previous = None

    def finish(self):
        if self.last_motion > 0 and len(self.frames) >= 10:
            self.ready.append((self.frames[:min(self.last_motion + 4, len(self.frames))], True))
        self.frames, self.last_motion, self.last_read = [], 0, 0

    def has_update(self):
        if self.ready:
            return True
        n = len(self.frames)
        return 20 <= n <= 190 and n // 10 > self.last_read // 10 and self.last_motion > self.last_read + 3

    def next(self):
        if self.ready:
            return self.ready.pop(0)
        if not self.has_update():
            return None
        self.last_read = len(self.frames)
        return (list(self.frames), False)


# ------------------------------------------------------------- Engine + Vocab
LANG = os.environ.get("LANG_CODE", "en")
VOCAB = {"en": "unigram5000_units.txt", "zh": "char_units.txt"}[LANG]


def load_vocab():
    units = {}
    with open(os.path.join(ASSETS, VOCAB), encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            piece, idx = line.rsplit(" ", 1)
            units[int(idx)] = piece
    table = [""] * (max(units) + 1)
    for i, p in units.items():
        table[i] = p
    return table


def fmt(raw):
    words = [w.lower() for w in raw.split()]
    if not words:
        return ""
    words = [w.replace("i", "I", 1) if (w == "i" or w.startswith("i'")) else w for w in words]
    text = " ".join(words)
    return text[0].upper() + text[1:]


def decode_greedy(logits, units):
    out, prev = [], -1
    for best in logits.argmax(-1):
        best = int(best)
        if best == prev:
            continue
        prev = best
        if best <= 0 or best >= len(units) or units[best] in ("", "<unk>"):
            continue
        tok = units[best]
        out.append(" " + tok[1:] if tok.startswith("\u2581") else tok)
    joined = "".join(out)
    return fmt(joined) if LANG == "en" else "".join(joined.split())


def transcribe(sess, units, frames):
    x = np.stack([f[1] for f in frames]).astype(np.float32)
    x = ((x / 255.0 - 0.421) / 0.165)[None]
    logits = sess.run(None, {"pixels": x})[0][0]
    return decode_greedy(logits, units)


# --------------------------------------------------------------------- main
def main():
    clip, model = sys.argv[1], sys.argv[2]
    units = load_vocab()
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    lmk = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(ASSETS, "face_landmarker.task")),
        running_mode=RunningMode.VIDEO, num_faces=1))

    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tracker, rec = MouthTracker(), Recording()
    all_frames, idx, faces = [], 0, 0
    finals, drafts = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = idx / fps
        idx += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
        if len(res.face_landmarks) != 1:
            tracker.history.clear()
            continue
        f = tracker.frame(gray, res.face_landmarks[0], t)
        if f is None:
            continue
        faces += 1
        all_frames.append(f)
        rec.append(f)
        while (w := rec.next()) is not None:
            text = transcribe(sess, units, w[0])
            if w[1]:
                finals.append(text)
                print(f"  final  [{len(w[0]):3d} fr] {text}")
            else:
                drafts += 1
                print(f"  draft  [{len(w[0]):3d} fr] {text}")
    rec.end_utterance()
    while (w := rec.next()) is not None:
        text = transcribe(sess, units, w[0])
        finals.append(text)
        print(f"  final  [{len(w[0]):3d} fr] {text}")

    print(f"\nvideo frames={idx} fps={fps:.2f} tracked={faces}")
    cv2.imwrite(os.path.join(ROOT, "fixtures/crop_sample.png"),
                np.hstack([all_frames[i][1] for i in range(0, len(all_frames), max(1, len(all_frames) // 8))][:8]))

    # Whole clip resampled to 25 fps in one window (upper bound for greedy CTC).
    grid, t, j = [], all_frames[0][0], 0
    while t <= all_frames[-1][0] + 1e-4:
        while j + 1 < len(all_frames) and abs(all_frames[j + 1][0] - t) < abs(all_frames[j][0] - t):
            j += 1
        grid.append(all_frames[j]); t += 0.04
    whole = transcribe(sess, units, grid)
    live = " ".join(x for x in finals if x)
    print(f"WHOLE: {whole}")
    print(f"LIVE : {live}")
    if LANG == "en":
        ok = all(p in (whole + " " + live).lower() for p in ("paradise papers", "this weekend"))
        print("E2E", "PASS" if ok else "CHECK")
    elif len(sys.argv) > 3:
        from zh_model_test import cer
        for name, hyp in (("WHOLE", whole), ("LIVE", live)):
            c, n = cer(sys.argv[3], hyp)
            print(f"{name} CER={c:.1%} over {n} chars")


if __name__ == "__main__":
    main()
