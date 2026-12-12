#!/bin/bash
# Run training scripts one after the other (one GPU job at a time). Each argument is a run name under scripts/train/,
# or "sample:ARGS" to call scripts/tools/sample_latent.py with ARGS (comma-separated, output appended to logs/samples.log).
# Usage: setsid nohup scripts/tools/run_queue.sh WAIT_FOR_RUN RUN [RUN ...] > logs/queue.log 2>&1 &
# The queue starts when logs/WAIT_FOR_RUN.log contains "done in" (use "-" to start at once) and stops at the first failure.
cd "$(dirname "$0")/../.." || exit 1
PYTHON=/app/.venv/bin/python
if [ "$1" != "-" ]; then
    until grep -q '^done in' "logs/$1.log" 2>/dev/null; do sleep 20; done
fi
shift
for item in "$@"; do
    echo "$(date -u +%FT%TZ) start $item"
    if [[ "$item" == sample:* ]]; then
        IFS=',' read -r -a arguments <<< "${item#sample:}"
        $PYTHON scripts/tools/sample_latent.py "${arguments[@]}" 2>> logs/samples.err | grep --line-buffered gFID >> logs/samples.log
        status=${PIPESTATUS[0]}
    else
        $PYTHON "scripts/train/$item.py" > "logs/$item.log" 2> "logs/$item.err"
        status=$?
    fi
    echo "$(date -u +%FT%TZ) end $item exit $status"
    if [ "$status" -ne 0 ]; then exit "$status"; fi
done
echo "$(date -u +%FT%TZ) queue finished"
