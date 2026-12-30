#!/usr/bin/env bash
# Code-only sync for Track 3 (a second or two). Assets are copied server-side from repo/, never re-uploaded.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
rsync -az --delete --timeout=30 -e "ssh -o BatchMode=yes" --exclude '__pycache__' \
  "$ROOT/scripts/" "higgs@172.30.1.212:/home/higgs/turntable-vton-bench/worktrees/track_3/scripts/"
