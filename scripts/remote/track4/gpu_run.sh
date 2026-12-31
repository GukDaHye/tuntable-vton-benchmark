#!/usr/bin/env bash
# Usage: gpu_run.sh <vram.json> <script.py> [args...]  - GPU lock + VRAM monitor + shared track1 env (read-only use)
set -euo pipefail
TB=/home/higgs/turntable-vton-bench
cd "$TB/worktrees/track_4"
mkdir -p "$(dirname "$1")"
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
OUT=$1; shift
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec bash "$TB/repo/scripts/gpu_lock_turntable.sh" "$TB/envs/track1/bin/python" "$TB/repo/scripts/remote/vram_monitor_turntable.py" \
  --out-json "$OUT" --label "track_4_$(basename "$1" .py)" -- "$TB/envs/track1/bin/python" "$@"
