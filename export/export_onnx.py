#!/usr/bin/env python3
"""Export Auto-AVSR visual encoder + CTC head to ONNX for Android.

Run on env LXC:
    cd /root/work/comilla-android
    ./export-venv/bin/python export/export_onnx.py

Inputs:
    models/model.safetensors   (HF checkpoint, vsr.* prefixed keys, F32)
Output:
    export/vsr_ctc.onnx        (dynamic T, uint8 pixel input)
"""
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "auto_avsr_src"))

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file

from espnet.nets.pytorch_backend.frontend.resnet import video_resnet
from espnet.nets.pytorch_backend.encoder.conformer_encoder import ConformerEncoder

ODIM = 5049


def build_and_load():
    sd = load_file(os.path.join(ROOT, "models", "model.safetensors"))
    sd = {k[4:]: v for k, v in sd.items() if k.startswith("vsr.")}

    frontend = video_resnet()
    proj = nn.Linear(512, 768)
    encoder = ConformerEncoder(
        attention_dim=768, attention_heads=12, linear_units=3072,
        num_blocks=12, cnn_module_kernel=31,
    )
    lo = nn.Linear(768, ODIM)

    # frontend.* <- vsr.encoder.frontend.*
    fe = {k[len("encoder.frontend."):]: v for k, v in sd.items()
          if k.startswith("encoder.frontend.")}
    frontend.load_state_dict(fe, strict=True)

    # proj (512->768) <- vsr.encoder.embed.0.*
    proj.load_state_dict({
        "weight": sd["encoder.embed.0.weight"],
        "bias": sd["encoder.embed.0.bias"],
    }, strict=True)

    # encoder encoders/after_norm <- vsr.encoder.{encoders,after_norm}.*
    enc = {k[len("encoder."):]: v for k, v in sd.items()
           if k.startswith("encoder.encoders.") or k.startswith("encoder.after_norm.")}
    missing, unexpected = encoder.load_state_dict(enc, strict=False)
    # RelPositionalEncoding carries no parameters, so its keys are expected absent.
    real_missing = [m for m in missing if "embed" not in m]
    if real_missing or unexpected:
        raise RuntimeError(f"encoder load mismatch: missing={real_missing[:5]} unexpected={list(unexpected)[:5]}")

    # ctc head <- vsr.ctc.ctc_lo.*
    lo.load_state_dict({
        "weight": sd["ctc.ctc_lo.weight"],
        "bias": sd["ctc.ctc_lo.bias"],
    }, strict=True)

    for m in (frontend, proj, encoder, lo):
        m.eval()
    return frontend, proj, encoder, lo


class Wrapper(nn.Module):
    """Normalized float (B, T, 88, 88) -> CTC logits (B, T, 5049).

    The Kotlin side passes (pixel/255 - 0.421) / 0.165 directly.
    """

    def __init__(self, frontend, proj, encoder, lo):
        super().__init__()
        self.frontend = frontend
        self.proj = proj
        self.encoder = encoder
        self.lo = lo

    def forward(self, x):
        x = x.unsqueeze(2)                     # (B, T, 1, 88, 88)
        x = self.frontend(x)                   # (B, T, 512)
        x = self.proj(x)                       # (B, T, 768)
        x, _ = self.encoder(x, None)           # (B, T, 768)
        return self.lo(x)                      # (B, T, 5049)


def main():
    frontend, proj, encoder, lo = build_and_load()
    print("weights loaded")
    model = Wrapper(frontend, proj, encoder, lo)

    # --- numerical check vs torch eager at several lengths ---
    import onnxruntime as ort
    with torch.no_grad():
        for T in (13, 50, 250):
            x = (torch.rand(1, T, 88, 88) - 0.5) / 0.2
            ref = model(x).numpy()
            print(f"  eager T={T}: {ref.shape} range [{ref.min():.3f}, {ref.max():.3f}]")

    # --- export ---
    dummy = (torch.rand(1, 20, 88, 88) - 0.5) / 0.2
    out_path = os.path.join(HERE, "vsr_ctc.onnx")
    torch.onnx.export(
        model, dummy, out_path,
        input_names=["pixels"], output_names=["logits"],
        dynamic_axes={"pixels": {1: "T"}, "logits": {1: "T"}},
        opset_version=17,
    )
    print("exported", out_path, os.path.getsize(out_path) // (1024 * 1024), "MiB")

    # --- verify ONNX matches eager for several lengths ---
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    ok = True
    for T in (13, 50, 250):
        x = (torch.rand(1, T, 88, 88) - 0.5) / 0.2
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run(None, {"pixels": x.numpy()})[0]
        diff = np.abs(ref - got).max()
        agree = (ref.argmax(-1) == got.argmax(-1)).mean()
        print(f"  T={T}: maxdiff={diff:.5f} argmax_agree={agree:.6f}")
        if diff > 0.05 or agree < 0.999:
            ok = False
    print("VERIFY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())