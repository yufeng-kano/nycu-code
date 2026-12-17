#!/usr/bin/env bash
# Runs on a Colab VM. Waits DELAY_SECONDS, then asks the Colab runtime service to
# unassign this VM: the same POST that google.colab.runtime.unassign() sends. The
# session then ends and stops burning compute units, even if no local driver is left.
# Used as the watchdog armed right after session creation (scripts/colab_job.sh) and
# as the release at the end of a job (scripts/colab_vm_run.sh).
# Usage: scripts/colab_vm_release.sh REASON [DELAY_SECONDS]
set -euo pipefail

REASON=$1
DELAY=${2:-0}
sleep "$DELAY"
# The ssh shell does not see the runtime service address; PID 1 has it.
ADDR=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^TBE_RUNTIME_ADDR=//p')
echo "$(date '+%F %T') release ($REASON): POST http://$ADDR/unassign"
CODE=$(curl -sS -m 60 -o /dev/null -w '%{http_code}' -X POST "http://$ADDR/unassign" || true)
echo "$(date '+%F %T') release ($REASON): HTTP ${CODE:-none}"
