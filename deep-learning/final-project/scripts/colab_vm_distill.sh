#!/usr/bin/env bash
# Runs on a Colab VM as the command of scripts/colab_vm_run.sh. Distills ImageNette
# classes with the official recipe (DINOv3, cls_grid, noise init, IPC 10, torch.compile
# on), one process per class, so each class gets its own wall time and GPU memory peak.
# Finished classes are skipped; an interrupted class resumes from its checkpoint.pt.
#
# Writes to $COLAB_JOB_DIR (set by colab_vm_run.sh):
#   class_NNNN.log  timestamped output of the class
#   classes.tsv     class, status, wall seconds, peak MiB, s/100 steps (1000-1500), GPU
#   speed_gate      written when the gate stops the job: speed and the classes left
# Speed gate: a class slower than GATE seconds per 100 steps (steps 1000 to 1500) is
# finished, then the job stops with status 3 and leaves the other classes to the local
# GPU (env COLAB_GATE_SECONDS_PER_100, default 12.5 = 1.3 x the local RTX 3090 Ti).
# Usage: scripts/colab_vm_distill.sh OUT_DIR STEPS CLASS [CLASS...]
set -euo pipefail

OUT_DIR=$1
STEPS=$2
shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR=${COLAB_JOB_DIR:?run this through scripts/colab_vm_run.sh}
GATE=${COLAB_GATE_SECONDS_PER_100:-12.5}
cd "$ROOT"

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [ ! -e "$DIR/classes.tsv" ]; then
  printf 'class\tstatus\twall_seconds\tpeak_mib\tseconds_per_100_steps\tgpu\n' >"$DIR/classes.tsv"
fi
echo "upstream_commit=$(git -C src/drifting-distillation rev-parse HEAD) gpu=$GPU out_dir=$OUT_DIR steps=$STEPS"

FAILED=0
LEFT=("$@")
for CLASS in "$@"; do
  LEFT=("${LEFT[@]:1}")
  NAME=$(printf '%04d' "$CLASS")
  if [ -e "$OUT_DIR/$NAME/done" ]; then
    echo "class $CLASS already done, skipping"
    continue
  fi
  CLASS_LOG=$DIR/class_$NAME.log
  START=$(date +%s.%N)
  set +e
  scripts/run.sh src.distillation.optimize_image \
    --data_dir data/imagenette2/train \
    --out_dir "$OUT_DIR" \
    --classes "$CLASS" \
    --num_images 10 \
    --backbone dinov3 \
    --mode cls_grid \
    --init noise \
    --steps "$STEPS" 2>&1 |
    while IFS= read -r LINE; do printf '%s %s\n' "$(date '+%F %T.%3N')" "$LINE"; done |
    tee -a "$CLASS_LOG"
  STATUS=${PIPESTATUS[0]}
  set -e
  END=$(date +%s.%N)

  WALL=$(awk -v s="$START" -v e="$END" 'BEGIN { printf "%.0f", e - s }')
  PEAK=$(awk -F, -v s="$START" -v e="$END" '$1 >= s - 2 && $1 <= e + 2 && $2 > m { m = $2 } END { print m + 0 }' "$DIR/gpu.csv")
  T1000=$(grep -m1 -E "step +1000/" "$CLASS_LOG" | cut -d' ' -f1,2 || true)
  T1500=$(grep -m1 -E "step +1500/" "$CLASS_LOG" | cut -d' ' -f1,2 || true)
  SPEED=NA
  if [ -n "$T1000" ] && [ -n "$T1500" ]; then
    SPEED=$(awk -v a="$(date -d "$T1000" +%s.%N)" -v b="$(date -d "$T1500" +%s.%N)" 'BEGIN { printf "%.2f", (b - a) / 5 }')
  fi
  RESULT=ok
  if [ "$STATUS" -ne 0 ] || [ ! -e "$OUT_DIR/$NAME/done" ]; then
    RESULT=failed_$STATUS
    FAILED=1
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$CLASS" "$RESULT" "$WALL" "$PEAK" "$SPEED" "$GPU" >>"$DIR/classes.tsv"
  echo "class $CLASS: $RESULT, wall ${WALL}s, peak ${PEAK} MiB, ${SPEED} s/100 steps (1000-1500)"
  if [ "$FAILED" -ne 0 ]; then
    exit 1
  fi
  if [ "$SPEED" != NA ] && awk -v s="$SPEED" -v g="$GATE" 'BEGIN { exit !(s > g) }'; then
    echo "speed gate: $SPEED s/100 steps > $GATE; classes left for the local GPU: ${LEFT[*]:-none}" |
      tee "$DIR/speed_gate"
    exit 3
  fi
done
