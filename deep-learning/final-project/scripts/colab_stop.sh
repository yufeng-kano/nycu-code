#!/usr/bin/env bash
# Stop Colab jobs started by scripts/colab_job.sh: send SIGTERM to the local supervisor
# (its exit handler stops the session), wait for it, then stop the session directly if
# it is still listed. Only sessions named after these jobs are touched.
# Usage: scripts/colab_stop.sh [JOB...]   (no JOB: every job under outputs/logs/)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
# shellcheck source=scripts/colab_lib.sh
source "$ROOT/scripts/colab_lib.sh"

JOBS=("$@")
if [ ${#JOBS[@]} -eq 0 ]; then
  for DIR in outputs/logs/colab-*/; do
    [ -d "$DIR" ] || continue
    JOB=$(basename "$DIR")
    JOBS+=("${JOB#colab-}")
  done
fi

for JOB in "${JOBS[@]}"; do
  PID_FILE=outputs/logs/colab-$JOB/supervisor.pid
  if [ -e "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    PID=$(cat "$PID_FILE")
    log "$JOB: sending SIGTERM to supervisor $PID"
    kill -TERM "$PID"
    for ((WAITED = 0; WAITED < 240; WAITED += 5)); do
      kill -0 "$PID" 2>/dev/null || break
      sleep 5
    done
    if kill -0 "$PID" 2>/dev/null; then
      log "$JOB: supervisor $PID still alive after 240 s, killing it"
      kill -KILL "$PID" || true
    fi
  fi
  if session_alive "$JOB"; then
    log "$JOB: stopping session"
    retry 3 cli 180 stop -s "$JOB" || true
  fi
  if session_alive "$JOB"; then
    log "ERROR: session $JOB is still alive"
  else
    log "$JOB: no session left"
  fi
done
cli 120 sessions || true
log "usage: $(usage_line)"
