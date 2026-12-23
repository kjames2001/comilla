#!/bin/bash
# Export environment setup for Comilla Android port (runs on env LXC)
set -e
mkdir -p /root/work/comilla-android/models /root/work/comilla-android/export
cd /root/work/comilla-android
python3 -m venv export-venv
./export-venv/bin/pip install --upgrade pip -q
./export-venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
./export-venv/bin/pip install -q "transformers==4.47.1" safetensors onnx onnxruntime numpy opencv-python-headless pillow
echo EXPORT_ENV_OK