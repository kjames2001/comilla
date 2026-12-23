#!/usr/bin/env python3
"""Diagnose why VALLR stage-1 output is garbage: crop geometry, roll
correction, and input scaling variants, with per-step confidence."""
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/root/work/VALLR")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vallr_probe import VOCAB, REV, build_model, make_cropper  # noqa: E402

CLIP = "/root/work/comilla-android/fixtures/en.mp4"
CKPT = "/root/work/vallr/vallr_model.pth"

# Legacy FaceMesh eye-corner indices (valid in the first 468 of the 478 model).
R_EYE = 33
L_EYE = 263


def roll_correct(rgb, pts_xy):
    """Rotate so the eye line is horizontal, around the eye midpoint."""
    (rx, ry), (lx, ly) = pts_xy
    ang = np.degrees(np.arctan2(ly - ry, lx - rx))
    cx, cy = (rx + lx) / 2, (ry + ly) / 2
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    return cv2.warpAffine(rgb, M, (rgb.shape[1], rgb.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def crop_frame(rgb, lm_xy, roll):
    if roll:
        (rx, ry), (lx, ly) = lm_xy[R_EYE], lm_xy[L_EYE]
        rgb = roll_correct(rgb, [(rx, ry), (lx, ly)])
    xs = [p[0] for p in lm_xy]
    ys = [p[1] for p in lm_xy]
    h, w = rgb.shape[:2]
    x0, x1 = max(0, int(min(xs))), min(w, int(max(xs)) + 1)
    y0, y1 = max(0, int(min(ys))), min(h, int(max(ys)) + 1)
    face = rgb[y0:y1, x0:x1]
    if face.size == 0:
        return None
    return cv2.resize(face, (224, 224), interpolation=cv2.INTER_AREA)


def main():
    model, version = build_model(CKPT, "V1")
    model.eval()
    print(f"model={version}")

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker, FaceLandmarkerOptions, RunningMode,
    )
    asset = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "android", "app", "src", "main", "assets", "face_landmarker.task")
    lm = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=asset),
        running_mode=RunningMode.IMAGE, num_faces=1))

    cap = cv2.VideoCapture(CLIP)
    raw = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            continue
        pts = res.face_landmarks[0]
        h, w = rgb.shape[:2]
        xy = [(p.x * w, p.y * h) for p in pts]
        raw.append((rgb, xy))
    cap.release()
    print(f"frames with face: {len(raw)}")

    def run(tag, frames, scale):
        seqs = []
        confs = []
        with torch.no_grad():
            for start in range(0, max(1, len(frames) - 15), 8):
                chunk = frames[start:start + 16]
                if len(chunk) < 16:
                    break
                a = np.stack(chunk).astype(np.float32)
                if scale == 255:
                    pass
                else:
                    a = a / 255.0
                x = torch.from_numpy(a).permute(0, 3, 1, 2).unsqueeze(0)
                logits, _ = model(x)
                probs = torch.softmax(logits[0], -1)
                confs.append(float(probs.max(-1).values.mean()))
                idx = logits.argmax(-1)[0].tolist()
                out = []
                for i in idx:
                    if i == 0 or (out and out[-1] == i):
                        continue
                    out.append(REV.get(i, "?"))
                seqs.append(" ".join(out))
        print(f"--- {tag}: mean top1 conf={np.mean(confs):.3f}")
        for s in seqs[:6]:
            print("   ", s)

    # A: landmark bbox, no roll, 0-255
    fa = [crop_frame(rgb, xy, roll=False) for rgb, xy in raw]
    fa = [f for f in fa if f is not None]
    run("A bbox/0-255", fa, 255)

    # B: roll-corrected, 0-255
    fb = [crop_frame(rgb, xy, roll=True) for rgb, xy in raw]
    fb = [f for f in fb if f is not None]
    run("B roll/0-255", fb, 255)

    # C: roll-corrected, /255
    run("C roll/255", fb, 1)


if __name__ == "__main__":
    main()
