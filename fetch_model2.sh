#!/bin/bash
cd /root/projects/comilla-android/models
wget -c --tries=80 --timeout=25 --waitretry=3 -O model.safetensors \
  "https://huggingface.co/nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base/resolve/main/model.safetensors"
echo "WGET_MODEL_EXIT=$?"
ls -la model.safetensors
