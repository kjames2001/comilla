#!/usr/bin/env python3
"""Print per-frame mouth openness and the motion metric used by Recording."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

from e2e_test import ASSETS, MouthTracker

lmk = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(ASSETS, "face_landmarker.task")),
    running_mode=RunningMode.VIDEO, num_faces=1))
cap = cv2.VideoCapture(sys.argv[1])
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
tr, opens, i = MouthTracker(), [], 0
while True:
    ok, bgr = cap.read()
    if not ok:
        break
    t = i / fps
    i += 1
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
    f = tr.frame(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), res.face_landmarks[0], t)
    opens.append(f[2])
for k, o in enumerate(opens):
    m = ""
    if k >= 5:
        g = sorted(opens[k - 5:k + 1])
        m = f"{g[4] - g[1]:.3f}"
    print(f"{k:3d} {o:.3f} {m:>6} {'#' * int(o * 100)}")
