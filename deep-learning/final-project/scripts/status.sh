#!/usr/bin/env bash
# One compact screen with the state of every machine and every result so far.
# Read-only: it starts, stops and copies nothing.
# Usage: scripts/status.sh
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

echo "== $(date '+%m-%d %H:%M:%S') local GPU: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null)"
echo "lock holder: $(pgrep -af "^flock $ROOT/outputs/.gpu.lock" | cut -d' ' -f4- | cut -c1-150)"
for LOG in outputs/logs/local-queue-*.log; do
  [ -e "$LOG" ] || continue
  echo "$(basename "$LOG"): $(tr '\n' ';' <"$LOG" | cut -c1-300)"
done
NEWEST=$(find outputs/logs -maxdepth 1 -name '*.log' -newermt '-3 minutes' ! -name 'local-queue-*' ! -name 'colab-*' ! -name 'nptu-*' 2>/dev/null | head -3)
for LOG in $NEWEST; do
  echo "$(basename "$LOG"): $(tr '\r' '\n' <"$LOG" | grep -a . | tail -n 1 | cut -c1-140)"
done

echo "== finished classes"
for RUN in outputs/imagenette/* outputs/dermamnist/*; do
  [ -d "$RUN" ] || continue
  echo "$RUN: $(find "$RUN" -mindepth 2 -maxdepth 2 -name done | sed 's|.*/\([0-9]*\)/done|\1|' | sort | tr '\n' ' ')"
done

echo "== evaluation (test, percent)"
uv run --quiet python - <<'EOF'
import glob
import json
import statistics

for path in sorted(glob.glob("outputs/eval/dermamnist/*/summary.json")):
    r = json.load(open(path))
    bal, acc = r["test"]["balanced_accuracy"], r["test"]["accuracy"]
    print(f"{r['name']}: balanced {bal['mean']:.2f} +- {bal['std'] or 0:.2f}, accuracy {acc['mean']:.2f}, seeds {r['num_seeds']}")
for run in sorted(glob.glob("outputs/eval/imagenette/*")):
    values = [json.load(open(p))["final_top1"] for p in sorted(glob.glob(f"{run}/hard_seed*.json"))]
    if values:
        spread = statistics.stdev(values) if len(values) > 1 else 0.0
        print(f"{run.split('/')[-1]}: top-1 {statistics.mean(values):.2f} +- {spread:.2f}, seeds {len(values)}")
EOF

echo "== Colab: $(timeout 60 colab usage </dev/null 2>&1 | tail -n 3 | tr '\n' ' ')"
timeout 60 colab sessions </dev/null 2>&1 | tail -n 3 | cut -c1-120
for PID_FILE in outputs/logs/colab-*/supervisor.pid; do
  [ -e "$PID_FILE" ] || continue
  kill -0 "$(cat "$PID_FILE")" 2>/dev/null || continue
  JOB=$(basename "$(dirname "$PID_FILE")")
  echo "$JOB: $(tail -n 1 "outputs/logs/$JOB.log" | cut -c1-170)"
done

echo "== nptu"
timeout 60 scripts/remote_run.sh nptu --status 2>&1 | grep -a -E "running|waiting|final-project" | cut -c1-140 | tail -n 8
