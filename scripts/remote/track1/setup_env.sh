#!/usr/bin/env bash
# Track 1 env on the H200 (user space only). Run after scripts/remote/bootstrap_h200.sh.
set -euo pipefail
TB=/home/higgs/turntable-vton-bench
cd "$TB"; set -a; . ./.env; set +a
FASHN=194a30deb69ebf9acc445a13a8695a0d85aa16ea
[[ -d src/fashn-vton-1.5 ]] || git clone https://github.com/fashn-AI/fashn-vton-1.5.git src/fashn-vton-1.5
git -C src/fashn-vton-1.5 checkout -q "$FASHN"
[[ -x envs/track1/bin/python ]] || uv venv --python 3.12 envs/track1
P=envs/track1/bin/python
uv pip install --python $P --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0
uv pip install --python $P -e src/fashn-vton-1.5
uv pip install --python $P diffusers==0.44.0 transformers==5.27.1 accelerate==1.16.0 peft==0.22.0 ftfy sentencepiece protobuf imageio psutil scipy
# the server has no libGL: FASHN pulls opencv-python, which cannot be imported there
uv pip uninstall --python $P opencv-python opencv-python-headless
uv pip install --python $P opencv-python-headless==5.1.0.95
# Caches the non-commercial fashn-human-parser weights too; the pipeline never loads them.
$P src/fashn-vton-1.5/scripts/download_weights.py --weights-dir cache/fashn_vton
$P - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("Wan-AI/Wan2.2-I2V-A14B-Diffusers", revision="596658fd9ca6b7b71d5057529bbf319ecbc61d74")
for n in ("high", "low"):  # previews only
    hf_hub_download("lightx2v/Wan2.2-Distill-Loras", f"wan2.2_i2v_A14b_{n}_noise_lora_rank64_lightx2v_4step_1022.safetensors")
PY
