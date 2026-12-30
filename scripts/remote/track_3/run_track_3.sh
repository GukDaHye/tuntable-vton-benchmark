#!/usr/bin/env bash
# Full Track 3 run on H200: run_track_3.sh [stage ...]   stages: avatar tee stripe sweatshirt cardigan (default: all). Each stage takes the lock on its own.
set -euo pipefail
R=/home/higgs/turntable-vton-bench; T=$R/worktrees/track_3; O=$T/outputs/track_3; cd $R; mkdir -p $O/logs
export GPU_LOCK_TIMEOUT=14400
for s in "${@:-avatar tee stripe sweatshirt cardigan}"; do for k in $s; do
  a=(swap --id "$k"); [[ $k == avatar ]] && a=(avatar)
  bash $T/scripts/gpu_lock_turntable.sh python3 $T/scripts/remote/vram_monitor_turntable.py --out-json $O/logs/vram_$k.json --label track3_$k -- python3 $T/scripts/remote/track_3/stage.py "${a[@]}"
done; done
echo RUN_OK
