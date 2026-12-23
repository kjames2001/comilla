#!/usr/bin/env python3
"""Merge external-data ONNX into a single self-contained file, then int8-quantize
and compare against fp32. Run on env:
    ./export-venv/bin/python export/finalize.py
"""
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "vsr_ctc.onnx")
FP32 = os.path.join(HERE, "vsr_fp32.onnx")
INT8 = os.path.join(HERE, "vsr_int8.onnx")


def session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 8
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def main():
    m = onnx.load(SRC, load_external_data=True)
    onnx.save_model(m, FP32, save_as_external_data=False)
    del m
    print("fp32 single file:", os.path.getsize(FP32) // (1 << 20), "MiB", flush=True)

    quantize_dynamic(FP32, INT8, weight_type=QuantType.QInt8)
    print("int8:", os.path.getsize(INT8) // (1 << 20), "MiB", flush=True)

    a, b = session(FP32), session(INT8)
    rng = np.random.default_rng(0)
    for T in (25, 75, 150):
        x = ((rng.random((1, T, 88, 88), dtype=np.float32) - 0.5) / 0.2).astype(np.float32)
        t0 = time.time(); ra = a.run(None, {"pixels": x})[0]; ta = time.time() - t0
        t0 = time.time(); rb = b.run(None, {"pixels": x})[0]; tb = time.time() - t0
        agree = float((ra.argmax(-1) == rb.argmax(-1)).mean())
        print(f"  T={T}: argmax agree={agree:.4f} fp32={ta:.2f}s int8={tb:.2f}s", flush=True)
    print("FINALIZE_DONE")


if __name__ == "__main__":
    sys.exit(main())
