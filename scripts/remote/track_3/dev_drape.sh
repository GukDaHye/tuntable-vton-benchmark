#!/usr/bin/env bash
# One GPU-lock hold, several garments: dev_drape.sh <build dir> <out prefix> "<ids>" [extra garment.py args]
set -uo pipefail
cd /home/higgs/turntable-vton-bench; set -a; . ./.env; set +a
export D=$1 O=$2 IDS=$3; shift 3; export X="$*"
bash worktrees/track_3/scripts/gpu_lock_turntable.sh bash -c '
for g in $IDS; do envs/track3_sim/bin/python worktrees/track_3/scripts/remote/track_3/garment.py --id $g --build $D --assets worktrees/track_3/assets --out ${O}_$g $X 2>&1 | grep -v "^Module" | tail -6; done'
