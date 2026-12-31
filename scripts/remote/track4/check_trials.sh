#!/usr/bin/env bash
# Usage (local): check_trials.sh <probe dir name> [clip-name filter] - fetch contact sheets and print measured rotation per trial
set -euo pipefail
R=/home/higgs/turntable-vton-bench/worktrees/track_4
mkdir -p "outputs/track_4/dev/$1"
rsync -a -e "ssh -o BatchMode=yes" --include='*.png' --exclude='*' "higgs@172.30.1.212:$R/outputs/track_4/dev/$1/" "outputs/track_4/dev/$1/"
ssh -o BatchMode=yes higgs@172.30.1.212 "cd $R; set -a; . ../../.env; set +a; PYTHONDONTWRITEBYTECODE=1 ../../envs/track1/bin/python scripts/remote/track4/angles.py outputs/track_4/dev/$1/*${2:-}*.npy"
