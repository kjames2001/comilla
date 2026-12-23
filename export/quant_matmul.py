#!/usr/bin/env python3
"""Re-quantize with MatMul/Gemm only (keep the ResNet convolutions fp32) and
compare size, speed and agreement against fp32 and the all-op int8 build.

    ./export-venv/bin/python export/quant_matmul.py en|zh
"""
import os
import sys
import time

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

HERE = os.path.dirname(os.path.abspath(__file__))
lang = sys.argv[1]
fp32 = os.path.join(HERE, "vsr_fp32.onnx" if lang == "en" else "vsr_zh_fp32.onnx")
old = os.path.join(HERE, "vsr_int8.onnx" if lang == "en" else "vsr_zh_int8.onnx")
new = os.path.join(HERE, f"vsr_{lang}_q8mm.onnx")

quantize_dynamic(fp32, new, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])


def sess(p, threads=4):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(p, o, providers=["CPUExecutionProvider"])


S = {"fp32": sess(fp32), "int8-all": sess(old), "int8-matmul": sess(new)}
for k, p in (("fp32", fp32), ("int8-all", old), ("int8-matmul", new)):
    print(f"{k:12s} {os.path.getsize(p) >> 20:4d} MiB")
rng = np.random.default_rng(1)
for T in (50, 150):
    x = ((rng.random((1, T, 88, 88), dtype=np.float32) - 0.5) / 0.2).astype(np.float32)
    ref = None
    for k, s in S.items():
        s.run(None, {"pixels": x})  # warm-up
        t0 = time.time()
        for _ in range(3):
            y = s.run(None, {"pixels": x})[0]
        dt = (time.time() - t0) / 3
        if ref is None:
            ref = y
        agree = float((ref.argmax(-1) == y.argmax(-1)).mean())
        print(f"  T={T:3d} {k:12s} {dt:.3f}s agree={agree:.4f}")
