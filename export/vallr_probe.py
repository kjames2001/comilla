#!/usr/bin/env python3
"""Stage-1-only probe of VALLR: does the video->phoneme model read our clips
better than the Auto-AVSR CTC model we ship?

    ./export-venv/bin/python export/vallr_probe.py <ckpt> <clip.mp4> [--version V1|V2]

Preprocessing follows the training code: MediaPipe face crop (their
face_cropper.py), resize to 224x224, raw 0-255 floats (no normalisation),
16 frames per window. Two sampling modes:
  whole  - 16 frames evenly across the clip (their inference convention)
  window - sliding 16-frame windows, stride 8, phonemes concatenated
"""
import os
import sys

import cv2
import numpy as np
import torch

REPO = "/root/work/VALLR"
sys.path.insert(0, REPO)
ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "android", "app", "src", "main", "assets", "face_landmarker.task")

VOCAB = {
    "<pad>": 0, "AA": 1, "AE": 2, "AH": 3, "AO": 4, "AW": 5, "AY": 6, "B": 7,
    "CH": 8, "D": 9, "DH": 10, "EH": 11, "ER": 12, "EY": 13, "F": 14, "G": 15,
    "HH": 16, "IH": 17, "IY": 18, "JH": 19, "K": 20, "L": 21, "M": 22, "N": 23,
    "NG": 24, "OW": 25, "OY": 26, "P": 27, "R": 28, "S": 29, "SH": 30, "T": 31,
    "TH": 32, "UH": 33, "UW": 34, "V": 35, "W": 36, "Y": 37, "Z": 38, "ZH": 39,
}
REV = {v: k for k, v in VOCAB.items() if k != "<pad>"}


def build_model(ckpt_path, version):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    keys = list(sd.keys())
    print(f"checkpoint: {len(keys)} keys; first: {keys[0]}; last: {keys[-1]}")
    if version == "V2" or any(k.startswith("backbone.") for k in keys):
        from Models.ML_VALLR import ML_VALLR
        model = ML_VALLR(adapter_dim=256, num_classes=40)
        model.load_state_dict(sd, strict=False)
        return model, "V2"
    from Models.VALLR import VALLR
    from transformers import VideoMAEConfig, Wav2Vec2Config
    cfg = VideoMAEConfig()
    w2v = Wav2Vec2Config()
    w2v.vocab_size = 40
    model = VALLR(videomae_config=cfg, wav2vec_config=w2v, adapter_dim=256)
    model.load_state_dict(sd, strict=False)
    return model, "V1"


def make_cropper():
    """Landmark-spanning face crop, mirroring face_cropper.py step 4, on the
    tasks API (mediapipe 1.x dropped the legacy solutions module)."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker, FaceLandmarkerOptions, RunningMode,
    )
    lm = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ASSET),
        running_mode=RunningMode.IMAGE, num_faces=1))

    def crop(frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        pts = res.face_landmarks[0]
        h, w = rgb.shape[:2]
        xs = [p.x * w for p in pts]
        ys = [p.y * h for p in pts]
        x0, x1 = max(0, int(min(xs))), min(w, int(max(xs)) + 1)
        y0, y1 = max(0, int(min(ys))), min(h, int(max(ys)) + 1)
        face = rgb[y0:y1, x0:x1]
        if face.size == 0:
            return None
        return cv2.resize(face, (224, 224), interpolation=cv2.INTER_AREA)

    return crop


def to_tensor(frames16):
    """(16,224,224,3) uint8 RGB -> (1,16,3,224,224) float 0-255, matching training."""
    a = np.stack(frames16).astype(np.float32)          # 0-255, no normalisation
    t = torch.from_numpy(a).permute(0, 3, 1, 2)        # (T,C,H,W)
    return t.unsqueeze(0)


def greedy_phonemes(logits):
    idx = logits.argmax(-1)[0].tolist()
    out = []
    for i in idx:
        if i == 0:
            continue
        if out and out[-1] == i:
            continue
        out.append(i)
    return [REV.get(i, "?") for i in out]


def main():
    ckpt, clip = sys.argv[1], sys.argv[2]
    model, version = build_model(ckpt, "V2" if "--version" in sys.argv and sys.argv[sys.argv.index("--version") + 1] == "V2" else "V1")
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={version} params={n_params/1e6:.1f}M")

    crop = make_cropper()

    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        c = crop(bgr)
        frames.append(c)
    cap.release()
    n = len(frames)
    print(f"clip: {n} frames @ {fps:.1f}fps, faces detected in {sum(f is not None for f in frames)}/{n}")
    good = [f for f in frames if f is not None]
    if len(good) < 16:
        print("not enough face frames; abort")
        return
    frames = good

    with torch.no_grad():
        # Mode 1: whole clip, 16 frames (their convention).
        idx = np.linspace(0, len(frames) - 1, 16).astype(int)
        x = to_tensor([frames[i] for i in idx])
        logits, _ = model(x)
        print("WHOLE  :", " ".join(greedy_phonemes(logits)))

        # Mode 2: sliding windows of 16 consecutive frames, stride 8.
        seq = []
        for start in range(0, max(1, len(frames) - 15), 8):
            x = to_tensor(frames[start:start + 16])
            logits, _ = model(x)
            ph = greedy_phonemes(logits)
            seq.extend([p for p in ph if p not in seq[-2:]])
        print("WINDOWED:", " ".join(seq))


if __name__ == "__main__":
    main()
