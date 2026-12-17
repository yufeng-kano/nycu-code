#!/usr/bin/env bash
# Distill ImageNette class 0 with the official defaults (DINOv3, cls_grid, IPC 10,
# 10000 steps, noise init) and record wall time and peak GPU memory.
# The distilled images land in outputs/imagenette/dinov3_noise_ipc10, so a later
# full run reuses them (the official code skips finished classes).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/outputs/imagenette/dinov3_noise_ipc10
LOG_DIR=$ROOT/outputs/measurements/imagenette_class0_$(date +%Y%m%d-%H%M%S)

if [ -e "$OUT/0000/done" ] || [ -e "$OUT/0000/checkpoint.pt" ]; then
  echo "error: $OUT/0000 already has a finished or partial run; the timing would be wrong" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"

# nvidia-smi reports memory for the whole GPU, so nothing else should be running on it.
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 >"$LOG_DIR/gpu.csv" &
POLL_PID=$!
trap 'kill "$POLL_PID" 2>/dev/null || true' EXIT

cd "$ROOT"
START=$(date +%s)
scripts/run.sh src.distillation.optimize_image \
  --data_dir "$ROOT/data/imagenette2/train" \
  --out_dir "$OUT" \
  --classes 0 \
  --num_images 10 \
  --backbone dinov3 \
  --mode cls_grid \
  --init noise \
  --steps 10000 2>&1 |
  while IFS= read -r line; do printf '%s %s\n' "$(date +%H:%M:%S)" "$line"; done |
  tee "$LOG_DIR/distill.log"
END=$(date +%s)

kill "$POLL_PID" 2>/dev/null || true
PEAK_MIB=$(awk -F', ' '$2 > m { m = $2 } END { print m }' "$LOG_DIR/gpu.csv")
{
  echo "upstream_commit=$(git -C "$ROOT/src/drifting-distillation" rev-parse HEAD)"
  echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
  echo "wall_seconds=$((END - START))"
  echo "peak_gpu_memory_mib=$PEAK_MIB"
} | tee "$LOG_DIR/summary.txt"
