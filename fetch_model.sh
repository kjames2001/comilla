#!/bin/bash
cd /root/projects/comilla-android/models
for i in $(seq 1 80); do
  curl -sL -C - --speed-limit 50000 --speed-time 25 --retry 2 \
    -o model.safetensors \
    "https://huggingface.co/nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base/resolve/main/model.safetensors" \
    && { echo MODEL_OK; break; }
  echo "retry $i"; sleep 2
done
ls -la model.safetensors
