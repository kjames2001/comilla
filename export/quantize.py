#!/usr/bin/env python3
"""Dynamic int8 quantization of the exported VSR ONNX, with accuracy check.

Run on env LXC:
    cd /root/work/comilla-android
    ./export-venv/bin/python export/quantize.py
"""
import os
import sys
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "vsr_ctc.onnx")
DST = os.path.join(HERE, "vsr_ctc.int8.onnx")


def main():
    print("quantizing…")
    quantize_dynamic(SRC, DST, weight_type=QuantType.QInt8)
    print("size:", os.path.getsize(DST) // (1024 * 1024), "MiB")

    base = ort.InferenceSession(SRC, providers=["CPUExecutionProvider"])
    q = ort.InferenceSession(DST, providers=["CPUExecutionProvider"])

    import time
    rng = np.random.default_rng(0)
    agree_total = 0
    count = 0
    for T in (25, 75, 150):
        x = (rng.random((1, T, 88, 88), dtype=np.float32) - 0.5) / 0.2
        t0 = time.time()
        ref = base.run(None, {"pixels": x})[0]
        t_ref = time.time() - t0
        t0 = time.time()
        got = q.run(None, {"pixels": x})[0]
        t_q = time.time() - t0
        agree = float((ref.argmax(-1) == got.argmax(-1)).mean())
        agree_total += agree * T
        count += T
        print(f"  T={T}: argmax agree={agree:.4f}  fp32={t_ref:.2f}s  int8={t_q:.2f}s")
    print(f"overall argmax agreement: {agree_total / count:.4f}")
    print("QUANT_DONE")


if __name__ == "__main__":
    sys.exit(main())