#!/usr/bin/env bash
# Remote, CPU: finalize + inspection crops. Usage: post.sh
set -euo pipefail
cd /home/higgs/turntable-vton-bench/worktrees/track_4
set -a; . ../../.env; set +a
export PYTHONDONTWRITEBYTECODE=1
../../envs/track1/bin/python scripts/remote/track4/finalize.py --reverse
../../envs/track1/bin/python scripts/remote/track4/zoom.py
