#!/usr/bin/env python3
"""Measure joint CTC/attention beam search (authors' decoder) vs greedy CTC
on the Chinese-LiPS clips, using the CNVSRC2025 baseline's own code.

    ./export-venv/bin/python export/zh_beam_test.py fixtures_zh [beam]
"""
import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "cnvsrc2025", "VSR"))
sys.path.insert(0, HERE)

import cv2
import numpy as np
import torch

from espnet.nets.batch_beam_search import BatchBeamSearch
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from espnet.nets.scorers.length_bonus import LengthBonus
from zh_model_test import cer, load_units

VB = dict(
    adim=768, aheads=12, eunits=3072, elayers=12, transformer_input_layer="conv3d",
    dropout_rate=0.1, transformer_attn_dropout_rate=0.1,
    transformer_encoder_attn_layer_type="rel_mha", macaron_style=True, use_cnn_module=True,
    cnn_module_kernel=31, zero_triu=False, a_upsample_ratio=1, relu_type="swish",
    ddim=768, dheads=12, dunits=3072, dlayers=6, r_dlayers=3, lsm_weight=0.1,
    transformer_length_normalized_loss=False, mtlalpha=0.1, mtlbeta=0.3,
    ctc_type="builtin", rel_pos_type="latest",
)


def main():
    folder = sys.argv[1]
    beams = [int(b) for b in sys.argv[2:]] or [10, 40]
    units = load_units()
    token_list = ["<blank>"] + units[1:] + ["<eos>"]
    odim = len(token_list)
    model = E2E(odim, argparse.Namespace(**VB))
    raw = torch.load(os.path.join(ROOT, "models_zh/model_zh.pth"), map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)
    if any(k.startswith("model.") for k in sd):
        sd = {k[6:]: v for k, v in sd.items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing:", missing[:4], "unexpected:", unexpected[:4])
    model.eval()
    torch.set_num_threads(8)

    refs = {r["ID"]: r["TEXT"] for r in csv.DictReader(open(os.path.join(folder, "meta_valid.csv"), encoding="utf-8"))}
    clips = sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".mp4"))
    totals = {b: [0.0, 0] for b in beams}
    for cid in clips:
        cap = cv2.VideoCapture(os.path.join(folder, cid + ".mp4"))
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            y0, x0 = (g.shape[0] - 88) // 2, (g.shape[1] - 88) // 2
            frames.append(g[y0:y0 + 88, x0:x0 + 88])
        x = torch.from_numpy(((np.stack(frames).astype(np.float32) / 255.0 - 0.421) / 0.165)).unsqueeze(1)
        with torch.no_grad():
            enc, _ = model.encoder(x.unsqueeze(0), None)
            enc = enc.squeeze(0)
            print(f"{cid}\n  REF : {refs[cid]}")
            for b in beams:
                scorers = model.scorers()
                scorers["length_bonus"] = LengthBonus(odim)
                bs = BatchBeamSearch(
                    beam_size=b, vocab_size=odim,
                    weights={"decoder": 0.9, "ctc": 0.1, "length_bonus": 0.0},
                    scorers=scorers, sos=odim - 1, eos=odim - 1, token_list=token_list,
                    pre_beam_score_key="decoder",
                )
                t0 = time.time()
                hyp = bs(enc)[0]
                dt = time.time() - t0
                ids = [int(i) for i in hyp.yseq[1:-1]]
                text = "".join(token_list[i] for i in ids if 0 < i < odim - 1 and token_list[i] != "<unk>")
                c, n = cer(refs[cid], text)
                totals[b][0] += c * n
                totals[b][1] += n
                print(f"  B{b:<3}: {text}   CER={c:.1%} ({dt:.1f}s)")
    for b, (e, n) in totals.items():
        print(f"OVERALL beam={b}: CER {e / n:.1%} over {n} chars")


if __name__ == "__main__":
    main()
