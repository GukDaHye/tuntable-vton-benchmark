#!/usr/bin/env bash
# Acquire exclusive GPU lock for turntable-vton-benchmark and source isolated .env.
# Usage: bash scripts/gpu_lock_turntable.sh <command> [args...]
set -euo pipefail

LOCK=/tmp/gpu_turntable.lock
ENV_FILE=/home/higgs/turntable-vton-bench/.env
[[ $# -gt 0 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }
[[ -r "$ENV_FILE" ]] || { echo "missing $ENV_FILE: run bootstrap_h200.sh on H200 first" >&2; exit 2; }
set -a; . "$ENV_FILE"; set +a

[[ -e "$LOCK" ]] || (umask 000; set -o noclobber; : > "$LOCK") 2>/dev/null || true
exec 9<"$LOCK"
if ! flock -x -n 9; then
  echo "[gpu_lock_turntable] waiting for $LOCK" >&2
  flock -x -w "${GPU_LOCK_TIMEOUT:-7200}" 9 || { echo "[gpu_lock_turntable] timed out" >&2; exit 75; }
fi
echo "[gpu_lock_turntable] acquired $LOCK pid=$$" >&2
export GPU_TURNTABLE_LOCK_HELD=$$
exec "$@"
