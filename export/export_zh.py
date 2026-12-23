#!/usr/bin/env python3
"""Export the CNVSRC2025 Chinese VSR baseline (encoder + CTC) to ONNX.

Uses the baseline repo's own Encoder class (liu12366262626/CNVSRC2025, VSR/),
so the graph is the authors' architecture, not a re-implementation.

    ./export-venv/bin/python export/export_zh.py
Outputs export/vsr_zh_fp32.onnx, export/vsr_zh_int8.onnx and
android assets-compatible vocab at models_zh/char_units.txt.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "cnvsrc2025", "VSR")
sys.path.insert(0, SRC)

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from espnet.nets.pytorch_backend.transformer.encoder import Encoder

CKPT = os.path.join(ROOT, "models_zh", "model_zh.pth")
UNITS = os.path.join(SRC, "datamodule", "char_units.txt")


class Wrapper(nn.Module):
    """Normalised float (B, T, 88, 88) -> CTC logits (B, T, odim)."""

    def __init__(self, encoder, ctc_lo):
        super().__init__()
        self.encoder = encoder
        self.ctc_lo = ctc_lo

    def forward(self, x):
        x = x.unsqueeze(2)                    # (B, T, 1, 88, 88)
        x, _ = self.encoder(x, None)          # (B, T, 768)
        return self.ctc_lo(x)


def main():
    n_units = sum(1 for line in open(UNITS, encoding="utf-8") if line.strip())
    odim = n_units + 2  # <blank> + units + <eos>
    print("units:", n_units, "odim:", odim)

    raw = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    # Lightning checkpoints prefix the module with "model."
    if any(k.startswith("model.") for k in sd):
        sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    print("tensors:", len(sd), "sample:", list(sd)[:3])

    encoder = Encoder(
        idim=80, attention_dim=768, attention_heads=12, linear_units=3072,
        num_blocks=12, input_layer="conv3d", dropout_rate=0.1,
        positional_dropout_rate=0.1, attention_dropout_rate=0.1,
        encoder_attn_layer_type="rel_mha", macaron_style=True,
        use_cnn_module=True, cnn_module_kernel=31, zero_triu=False,
        a_upsample_ratio=1, relu_type="swish",
    )
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    missing, unexpected = encoder.load_state_dict(enc, strict=False)
    missing = [m for m in missing if "num_batches_tracked" not in m]
    print("encoder missing:", missing[:5], "unexpected:", list(unexpected)[:5])
    if missing:
        raise SystemExit("encoder weights incomplete")

    w = sd["ctc.ctc_lo.weight"]
    if w.shape[0] != odim:
        raise SystemExit(f"CTC head {tuple(w.shape)} does not match vocab odim {odim}")
    ctc_lo = nn.Linear(w.shape[1], w.shape[0])
    ctc_lo.load_state_dict({"weight": w, "bias": sd["ctc.ctc_lo.bias"]})

    model = Wrapper(encoder, ctc_lo).eval()

    tmp = os.path.join(HERE, "vsr_zh_tmp.onnx")
    fp32 = os.path.join(HERE, "vsr_zh_fp32.onnx")
    int8 = os.path.join(HERE, "vsr_zh_int8.onnx")
    with torch.no_grad():
        torch.onnx.export(
            model, (torch.randn(1, 20, 88, 88),), tmp,
            input_names=["pixels"], output_names=["logits"],
            dynamic_axes={"pixels": {1: "T"}, "logits": {1: "T"}},
            opset_version=17,
        )
    m = onnx.load(tmp, load_external_data=True)
    onnx.save_model(m, fp32, save_as_external_data=False)
    del m
    for f in (tmp, tmp + ".data"):
        if os.path.exists(f):
            os.remove(f)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
    print("fp32:", os.path.getsize(fp32) >> 20, "MiB  int8:", os.path.getsize(int8) >> 20, "MiB")

    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    s32 = ort.InferenceSession(fp32, so, providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(int8, so, providers=["CPUExecutionProvider"])
    ok = True
    for T in (13, 50, 250):
        x = torch.randn(1, T, 88, 88)
        with torch.no_grad():
            ref = model(x).numpy()
        a = s32.run(None, {"pixels": x.numpy()})[0]
        b = s8.run(None, {"pixels": x.numpy()})[0]
        d = float(np.abs(ref - a).max())
        agree32 = float((ref.argmax(-1) == a.argmax(-1)).mean())
        agree8 = float((ref.argmax(-1) == b.argmax(-1)).mean())
        print(f"  T={T}: fp32 maxdiff={d:.5f} agree={agree32:.4f}  int8 agree={agree8:.4f}")
        ok &= d < 0.05 and agree32 > 0.999
    os.makedirs(os.path.join(ROOT, "models_zh"), exist_ok=True)
    shutil.copy(UNITS, os.path.join(ROOT, "models_zh", "char_units.txt"))
    print("VERIFY", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
