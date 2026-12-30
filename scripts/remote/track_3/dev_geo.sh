#!/usr/bin/env bash
# Geometry build in one go: body, then outfit and hair in parallel. Usage: dev_geo.sh <dir with gnm_head_params.npz>
set -euo pipefail
cd /home/higgs/turntable-vton-bench; set -a; . ./.env; set +a
H=worktrees/track_3/scripts/remote/track_3; PY=envs/preprocess/bin/python; IMG=worktrees/track_3/assets/preprocessed/user_fullbody_clean.png; D=$1
$PY $H/fit_body.py --head "$D/gnm_head_params.npz" --out "$D"
$PY $H/outfit.py --dir "$D" & p1=$!
$PY $H/hair.py --dir "$D" --photo $IMG & p2=$!
wait $p1; wait $p2
