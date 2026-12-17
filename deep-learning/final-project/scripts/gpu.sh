#!/usr/bin/env bash
# Run a command while holding the GPU lock, so only one job uses the GPU at a time.
# Later jobs wait until the lock is free.
# Usage: scripts/gpu.sh <command> [args...]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/outputs"
echo "[gpu.sh] $(date +%H:%M:%S) waiting for GPU lock: $*" >&2
exec flock "$ROOT/outputs/.gpu.lock" "$@"
