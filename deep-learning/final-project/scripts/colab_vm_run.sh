#!/usr/bin/env bash
# Runs on a Colab VM (started detached by scripts/colab_job.sh). Runs one job command
# with a wall-clock cap, polls GPU memory every 2 s, and releases the runtime when the
# job is over, so that no session outlives its job even if the local supervisor died.
#
# Files in outputs/logs/colab-<job>/ on the VM:
#   started     epoch seconds and time when the command started
#   run.log     stdout and stderr of the command
#   gpu.csv     epoch_seconds, memory.used MiB, utilization %
#   exit_code   written when the command ends (124 = hit the cap)
#   ack         written by the local supervisor after its final mirror
#   release.log what the release steps did
#
# Release: after exit_code exists, wait for `ack` (at most GRACE_SECONDS), then
# unassign the VM with scripts/colab_vm_release.sh. The watchdog armed at session
# creation covers the case where this script itself dies.
# Usage: scripts/colab_vm_run.sh JOB MAX_SECONDS GRACE_SECONDS COMMAND [ARGS...]
set -euo pipefail

JOB=$1
MAX_SECONDS=$2
GRACE_SECONDS=$3
shift 3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=$ROOT/outputs/logs/colab-$JOB
cd "$ROOT"
mkdir -p "$DIR"

export PATH=$HOME/.local/bin:$PATH
export UV_PYTHON_PREFERENCE=only-managed
export HF_HUB_OFFLINE=1
export COLAB_JOB_DIR=$DIR

(
  while true; do
    echo "$(date +%s),$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
    sleep 2
  done
) >>"$DIR/gpu.csv" 2>/dev/null &
POLL_PID=$!

echo "$(date +%s) $(date '+%F %T')" >"$DIR/started"
set +e
timeout "$MAX_SECONDS" "$@" >>"$DIR/run.log" 2>&1 </dev/null
STATUS=$?
set -e
kill "$POLL_PID" 2>/dev/null || true
echo "$(date '+%F %T') command exited with status $STATUS" >>"$DIR/run.log"
echo "$STATUS" >"$DIR/exit_code"

for ((WAITED = 0; WAITED < GRACE_SECONDS; WAITED += 5)); do
  if [ -e "$DIR/ack" ]; then
    break
  fi
  sleep 5
done
REASON="no ack after ${GRACE_SECONDS}s"
if [ -e "$DIR/ack" ]; then
  REASON="supervisor ack"
fi
scripts/colab_vm_release.sh "job end, $REASON" >>"$DIR/release.log" 2>&1
