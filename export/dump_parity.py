#!/usr/bin/env python3
"""Dump a parity fixture so the real Kotlin classes can be checked against the
Python reference on identical inputs.

    LANG_CODE=en ./export-venv/bin/python export/dump_parity.py fixtures/en.mp4 export/vsr_en_q8mm.onnx parity/en

Writes (little-endian):
  frames.bin   int32 n, then per frame: float64 t, int32 w, int32 h,
               float32[478*3] landmarks, uint8[w*h] gray
  crops.bin    per frame: uint8 has, then (if has) float64 openness, uint8[88*88]
  windows.txt  one line per window: "<final 0/1> <frame indices comma-separated>"
  logits.bin   per window: int32 T, int32 V, float32[T*V]
  texts.txt    greedy text per window (UTF-8, one per line)
"""
import os
import struct
import sys

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2e_test import ASSETS, MouthTracker, Recording, decode_greedy, load_vocab  # noqa: E402
from mediapipe.tasks.python import BaseOptions  # noqa: E402
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode  # noqa: E402


def main():
    clip, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    units = load_vocab()
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    lmk = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(ASSETS, "face_landmarker.task")),
        running_mode=RunningMode.VIDEO, num_faces=1))
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tracker, rec = MouthTracker(), Recording()

    ff = open(os.path.join(out, "frames.bin"), "wb")
    cf = open(os.path.join(out, "crops.bin"), "wb")
    frames, idx = [], 0
    windows = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = idx / fps
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
        h, w = gray.shape
        lm = np.zeros(478 * 3, np.float32)
        if len(res.face_landmarks) == 1:
            for i, p in enumerate(res.face_landmarks[0][:478]):
                lm[i * 3:i * 3 + 3] = (p.x, p.y, p.z)
        ff.write(struct.pack("<dii", t, w, h) + lm.tobytes() + gray.tobytes())
        f = tracker.frame(gray, res.face_landmarks[0], t) if len(res.face_landmarks) == 1 else None
        if f is None:
            cf.write(b"\x00")
        else:
            cf.write(b"\x01" + struct.pack("<d", f[2]) + f[1].tobytes())
            frames.append((idx, f))
            rec.append(f)
            while (wd := rec.next()) is not None:
                windows.append(wd)
        idx += 1
    rec.end_utterance()
    while (wd := rec.next()) is not None:
        windows.append(wd)
    ff.close(); cf.close()
    open(os.path.join(out, "count.txt"), "w").write(str(idx))

    # Map window frames back to source frame indices via the time stamp.
    by_time = {f[0]: i for i, f in frames}
    with open(os.path.join(out, "windows.txt"), "w") as wf, \
            open(os.path.join(out, "logits.bin"), "wb") as lf, \
            open(os.path.join(out, "texts.txt"), "w", encoding="utf-8") as tf:
        for fr, final in windows:
            ids = [by_time[x[0]] for x in fr]
            wf.write(f"{int(final)} {','.join(map(str, ids))}\n")
            x = np.stack([x[1] for x in fr]).astype(np.float32)
            x = ((x / 255.0 - 0.421) / 0.165)[None]
            lo = sess.run(None, {"pixels": x})[0][0].astype(np.float32)
            lf.write(struct.pack("<ii", *lo.shape) + lo.tobytes())
            tf.write(decode_greedy(lo, units) + "\n")
    print(f"frames={idx} tracked={len(frames)} windows={len(windows)} -> {out}")


if __name__ == "__main__":
    main()
