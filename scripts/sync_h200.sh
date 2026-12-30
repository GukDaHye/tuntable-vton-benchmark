#!/usr/bin/env bash
# Sync local repo scripts/specs/assets to H200 /home/higgs/turntable-vton-bench/repo
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_SUB="${1:-repo}"
ssh -o BatchMode=yes higgs@172.30.1.212 "mkdir -p /home/higgs/turntable-vton-bench/$REMOTE_SUB"
rsync -az --delete \
  -e "ssh -o BatchMode=yes" \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.DS_Store' \
  --exclude 'outputs/' \
  --exclude 'deliverables/' \
  --exclude 'tmp/' \
  "$ROOT/" "higgs@172.30.1.212:/home/higgs/turntable-vton-bench/$REMOTE_SUB/"
echo "[sync_h200] synced $ROOT -> higgs@172.30.1.212:/home/higgs/turntable-vton-bench/$REMOTE_SUB"
