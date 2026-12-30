#!/usr/bin/env bash
# Track 2 end to end on H200. Each GPU stage takes the shared lock and the VRAM monitor.
# Usage: run_track2.sh [vton|lhm|assemble|all] [extra args for the stage]
set -euo pipefail
TB=/home/higgs/turntable-vton-bench
WT=$TB/worktrees/track_2
OUT=${T2_OUT:-$WT/outputs/track_2}  # T2_OUT: separate folder for experiments
S=$WT/scripts/remote/track_2
set -a; . "$TB/.env"; set +a
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p "$OUT"; cd "$WT"
gpu() { local label=$1; shift; bash "$TB/repo/scripts/gpu_lock_turntable.sh" python3 "$TB/repo/scripts/remote/vram_monitor_turntable.py" \
  --out-json "$OUT/vram_$label.json" --label "track2_$label" --timeout-sec 1800 -- "$@"; }
vton() { gpu vton "$TB/envs/track2_vton/bin/python" "$S/vton_swap.py" --assets "$WT/assets/preprocessed" \
  --weights "$TB/third_party/fashn_weights" --out "$OUT/vton_2d" "$@"; }
lhm() { gpu lhm "$TB/envs/track2/bin/python" "$S/lhm_turntable.py" --lhm-root "$TB/third_party/LHM" \
  --weights "$TB/third_party/lhm_weights/LHM-1B" --person "$WT/assets/preprocessed/user_fullbody_clean.png" \
  --vton-dir "$WT/outputs/track_2/vton_2d" --out "$OUT" "$@"; }
assemble() { "$TB/envs/track2/bin/python" "$S/assemble.py" --out "$OUT" --notes "$S/observed_defects.json" "$@"; }
stage=${1:-all}; shift || true
case $stage in
  all) vton; lhm; assemble ;;
  vton|lhm|assemble) "$stage" "$@" ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
