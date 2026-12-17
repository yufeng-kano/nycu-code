#!/usr/bin/env bash
# Runs on a Colab VM as the command of scripts/colab_vm_run.sh. Runs our distillation
# entry point once for all classes of the job, e.g.
#   scripts/colab_vm_dermadrift.sh scripts/run.sh dermadrift.distill \
#     --config configs/dermamnist_dinov3.args configs/dermamnist_siglip2.args --classes 5 0 1
# The entry point skips finished classes, resumes a class from its checkpoint.pt and writes
# its run-*.json record at the out_dir root after every class.
#
# Writes to $COLAB_JOB_DIR (set by colab_vm_run.sh):
#   distill.log   timestamped output of the command
#   classes.tsv   one row per class from the run record: class, status, wall seconds,
#                 peak MiB (torch.cuda.max_memory_allocated), s/100 steps (1000-1500), GPU
#   speed_gate    written when the gate stops the job
# Speed gate: when the first distilled class is slower than GATE seconds per 100 steps
# (steps 1000 to 1500), the command is stopped as soon as that class has its run record,
# and this script exits with status 3; the classes left are named in speed_gate
# (env COLAB_GATE_SECONDS_PER_100, default 12.5 = 1.3 x the local RTX 3090 Ti).
# Usage: scripts/colab_vm_dermadrift.sh COMMAND [ARGS...]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${COLAB_JOB_DIR:?run this through scripts/colab_vm_run.sh}
GATE=${COLAB_GATE_SECONDS_PER_100:-12.5}
LOG=$DIR/distill.log
cd "$ROOT"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
GPU=${GPU:-none}
if [ ! -e "$DIR/classes.tsv" ]; then
  printf 'class\tstatus\twall_seconds\ttorch_peak_mib\tseconds_per_100_steps\tgpu\n' >"$DIR/classes.tsv"
fi
echo "repo snapshot $(git rev-parse HEAD): $(git log -1 --format=%s)"
echo "repo status (empty = clean): $(git status --porcelain | tr '\n' ' ')"
echo "upstream_commit=$(git -C src/drifting-distillation rev-parse HEAD) gpu=$GPU gate=${GATE}s/100 steps"
echo "command: $*"

# Own session and process group, so that the gate and SIGTERM stop uv, python and the
# timestamper together. setsid does not fork here (a background job of a non-interactive
# shell is not a group leader), so $! is the group id.
setsid bash -c '"$@" 2>&1 </dev/null |
  while IFS= read -r LINE; do printf "%s %s\n" "$(date "+%F %T.%3N")" "$LINE"; done >>"$0"
exit "${PIPESTATUS[0]}"' "$LOG" "$@" &
PID=$!
# Whatever ends this script also ends the command, so no orphan outlives the job.
trap 'kill -TERM -- "-$PID" 2>/dev/null || true' EXIT
trap 'echo "signal received, stopping the command"; exit 143' TERM INT HUP

# class_speed CLASS: seconds per 100 steps between steps 1000 and 1500 of CLASS, or empty.
class_speed() {
  local a b
  a=$(grep -m1 -E "\[class $1\] step +1000/" "$LOG" | cut -d' ' -f1,2 || true)
  b=$(grep -m1 -E "\[class $1\] step +1500/" "$LOG" | cut -d' ' -f1,2 || true)
  if [ -n "$a" ] && [ -n "$b" ]; then
    awk -v a="$(date -d "$a" +%s.%N)" -v b="$(date -d "$b" +%s.%N)" 'BEGIN { printf "%.2f", (b - a) / 5 }'
  fi
}

# tabulate: one classes.tsv row for every new "[class N] run record: PATH" line.
declare -A TABULATED=()
tabulate() {
  local class path row speed
  while read -r class path; do
    if [ -n "${TABULATED[$class]:-}" ]; then
      continue
    fi
    row=$(python3 - "$path" "$class" <<'EOF'
import json
import sys

record = json.load(open(sys.argv[1]))
entry = [c for c in record["classes"] if c["class_idx"] == int(sys.argv[2])][-1]
status = "skipped" if entry["skipped_already_done"] else "ok"
print(f"{status}\t{entry['wall_seconds']:.0f}\t{entry['peak_memory_mib']:.0f}")
EOF
    ) || continue
    speed=$(class_speed "$class")
    printf '%s\t%s\t%s\t%s\n' "$class" "$row" "${speed:-NA}" "$GPU" >>"$DIR/classes.tsv"
    echo "class $class: $(tr '\t' ' ' <<<"$row") (status, wall s, torch peak MiB), ${speed:-NA} s/100 steps"
    TABULATED[$class]=1
  done < <(sed -nE 's/^.* \[class ([0-9]+)\] run record: (.*)$/\1 \2/p' "$LOG" 2>/dev/null)
}

FIRST=""
SPEED=""
GATED=0
while kill -0 "$PID" 2>/dev/null; do
  sleep 10 &
  wait $!
  tabulate
  if [ -z "$FIRST" ]; then
    FIRST=$(sed -nE 's/^.* \[class ([0-9]+)\] step +[0-9]+\/.*$/\1/p' "$LOG" 2>/dev/null | head -1) || true
  fi
  if [ -n "$FIRST" ] && [ -z "$SPEED" ]; then
    SPEED=$(class_speed "$FIRST")
    if [ -n "$SPEED" ]; then
      echo "speed of class $FIRST, steps 1000 to 1500: $SPEED s/100 steps (gate $GATE)"
    fi
  fi
  if [ -n "$SPEED" ] && awk -v s="$SPEED" -v g="$GATE" 'BEGIN { exit !(s > g) }' &&
    grep -qE " \[class $FIRST\] run record: " "$LOG"; then
    GATED=1
    kill -TERM -- "-$PID" 2>/dev/null || true
    break
  fi
done
set +e
wait "$PID"
STATUS=$?
set -e
tabulate
if [ "$GATED" -eq 1 ]; then
  echo "speed gate: class $FIRST took $SPEED s/100 steps > $GATE; stopped after its run record;" \
    "classes with a row in classes.tsv: ${!TABULATED[*]}" | tee "$DIR/speed_gate"
  exit 3
fi
echo "command exited with status $STATUS"
exit "$STATUS"
