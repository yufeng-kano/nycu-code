#!/usr/bin/env bash
# Evaluate a distilled ImageNette set with the official hard-label protocol
# (src.evaluation.train_dc, ResNet-18, seeds 42 43 44). One GPU job per seed;
# seeds that already have a result are skipped.
# Usage: scripts/eval_imagenette.sh <distilled dir> <name>
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
SET=$1
NAME=$2
OUT=outputs/eval/imagenette/$NAME
mkdir -p "$OUT" outputs/logs

for SEED in 42 43 44; do
  if [ -e "$OUT/hard_seed$SEED.json" ]; then
    echo "seed $SEED: result exists, skipped"
    continue
  fi
  scripts/gpu.sh scripts/run.sh src.evaluation.train_dc \
    --data "$SET" --dataset imagenette --data_root data \
    --out "$OUT/hard_seed$SEED.json" --seed "$SEED" \
    > "outputs/logs/eval-imagenette-$NAME-seed$SEED.log" 2>&1
  echo "seed $SEED: done"
done
