#!/usr/bin/env bash
# Show the Colab balance and burn rate, the live sessions, and for every Colab job
# under outputs/logs/: whether its local supervisor runs, its last supervisor lines,
# and the per-class results mirrored so far. Reads local files only (no ssh), so it
# never competes with a supervisor for the VM.
# Usage: scripts/colab_status.sh [LINES]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
# shellcheck source=scripts/colab_lib.sh
source "$ROOT/scripts/colab_lib.sh"
LINES=${1:-3}

cli 120 usage || true
cli 120 sessions || true
for DIR in outputs/logs/colab-*/; do
  [ -d "$DIR" ] || continue
  JOB=$(basename "$DIR")
  JOB=${JOB#colab-}
  STATE="supervisor not running"
  if [ -e "$DIR/supervisor.pid" ] && kill -0 "$(cat "$DIR/supervisor.pid")" 2>/dev/null; then
    STATE="supervisor running (pid $(cat "$DIR/supervisor.pid"))"
  fi
  echo
  echo "== $JOB: $STATE"
  tail -n "$LINES" "outputs/logs/colab-$JOB.log" 2>/dev/null || true
  if [ -e "$DIR/classes.tsv" ]; then
    column -t -s $'\t' "$DIR/classes.tsv"
  fi
done
