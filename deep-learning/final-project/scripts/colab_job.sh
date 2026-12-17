#!/usr/bin/env bash
# Run one job on a fresh Colab session, from creation to stop, under a detached local
# supervisor that survives the shell that started it.
#
# Steps: create the session (named after the job; GPU may be a fallback list), check
# the hardware, upload the code, arm a VM-side watchdog that releases the VM after a
# hard cap, build the environment on the VM with scripts/colab_vm_setup.sh while the
# DINOv3 weights upload (40 MB chunks, md5 checked), start COMMAND detached through
# scripts/colab_vm_run.sh, then poll every COLAB_POLL_SECONDS (default 120): log
# progress, speed and the unit burn, mirror finished class folders into the local
# MIRROR_DIR (never overwriting a local class), mirror the job logs into
# outputs/logs/colab-JOB/, and stop the session when the command ends. Every exit
# path, including errors and SIGTERM, stops the session; the VM also releases itself
# when the job ends (after the supervisor's ack, or after COLAB_GRACE_SECONDS).
#
# Usage: scripts/colab_job.sh JOB GPU [--mirror MIRROR_DIR] [--max-hours HOURS] [--no-setup] -- COMMAND [ARGS...]
#   GPU is a `colab new --gpu` type (A100, H100, G4) or CPU for a dry run, or a comma
#   list such as H100,G4,A100: each type is tried once, the last one is retried for
#   COLAB_NEW_RETRY_SECONDS (default 600) while Colab refuses it.
#   --max-hours caps the command on the VM (default 2.5).
#   --no-setup skips the environment build and the weights (driver tests only).
#   COMMAND runs on the VM from the project root, e.g.
#   scripts/colab_job.sh inet-a A100 --mirror outputs/imagenette/dinov3_noise_ipc10 \
#     --max-hours 2.25 -- scripts/colab_vm_distill.sh outputs/imagenette/dinov3_noise_ipc10 10000 1 2 3 4 5
#   Test knobs (env): COLAB_GRACE_SECONDS (default 900), COLAB_WATCHDOG_SECONDS.
# Supervisor log: outputs/logs/colab-JOB.log. Status: scripts/colab_status.sh.
# Stop: scripts/colab_stop.sh JOB.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
# shellcheck source=scripts/colab_lib.sh
source "$ROOT/scripts/colab_lib.sh"

if [ $# -lt 4 ]; then
  awk 'NR > 1 && !/^#/ { exit } NR > 1 { print }' "$0" >&2
  exit 2
fi
JOB=$1
GPU=$2
shift 2
MIRROR=""
MAX_HOURS=2.5
SETUP=1
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case $1 in
    --mirror) MIRROR=${2%/} && shift 2 ;;
    --max-hours) MAX_HOURS=$2 && shift 2 ;;
    --no-setup) SETUP=0 && shift ;;
    *) echo "error: unknown option $1" >&2 && exit 2 ;;
  esac
done
if [ "${1:-}" != "--" ] || [ $# -lt 2 ]; then
  echo "error: missing -- COMMAND" >&2
  exit 2
fi
shift
COMMAND=("$@")
LOCAL_DIR=outputs/logs/colab-$JOB
SUPERVISOR_LOG=outputs/logs/colab-$JOB.log
PID_FILE=$LOCAL_DIR/supervisor.pid

# Detach: rerun this script in its own session with nohup, then return at once.
if [ -z "${COLAB_JOB_DETACHED:-}" ]; then
  mkdir -p "$LOCAL_DIR"
  if [ -e "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "error: a supervisor for $JOB is already running (pid $(cat "$PID_FILE"))" >&2
    exit 1
  fi
  NO_SETUP=()
  if [ "$SETUP" -eq 0 ]; then
    NO_SETUP=(--no-setup)
  fi
  COLAB_JOB_DETACHED=1 setsid nohup "$0" "$JOB" "$GPU" ${MIRROR:+--mirror "$MIRROR"} \
    --max-hours "$MAX_HOURS" "${NO_SETUP[@]}" -- "${COMMAND[@]}" >>"$SUPERVISOR_LOG" 2>&1 </dev/null &
  echo "supervisor for $JOB started (pid $!), log: $SUPERVISOR_LOG"
  exit 0
fi

echo $$ >"$PID_FILE"
SESSION=$JOB
MAX_SECONDS=$(awk -v h="$MAX_HOURS" 'BEGIN { printf "%d", h * 3600 }')
GRACE_SECONDS=${COLAB_GRACE_SECONDS:-900}
SETUP_SECONDS=2400
NEW_RETRY_SECONDS=${COLAB_NEW_RETRY_SECONDS:-600}
# VM watchdog: release after setup, the cap, the grace and a margin, whatever happens.
WATCHDOG_SECONDS=${COLAB_WATCHDOG_SECONDS:-$((SETUP_SECONDS + MAX_SECONDS + GRACE_SECONDS + 600))}
POLL_SECONDS=${COLAB_POLL_SECONDS:-120}
VM_JOB_DIR=$VM_ROOT/outputs/logs/colab-$JOB
VM_TZ=$(timedatectl show -p Timezone --value 2>/dev/null || echo UTC)
STAGE=$ROOT/$LOCAL_DIR/staging
WORK=$(mktemp -d)
CREATED=0

cleanup() {
  local status=$?
  trap - EXIT INT TERM HUP
  if [ "$CREATED" -eq 1 ]; then
    log "stopping session $SESSION"
    if session_alive "$SESSION"; then
      retry 3 cli 180 stop -s "$SESSION" || true
    fi
    if session_alive "$SESSION"; then
      log "ERROR: session $SESSION is STILL ALIVE after stop; run: $COLAB stop -s $SESSION"
    else
      log "session $SESSION stopped"
    fi
  fi
  log "usage after: $(usage_line)"
  rm -rf "$WORK" "$STAGE"
  rm -f "$PID_FILE"
  log "supervisor exits with status $status"
}
trap cleanup EXIT
trap 'log "signal received, shutting down"; exit 130' INT TERM HUP

log "job $JOB: gpu $GPU, max $MAX_HOURS h, grace ${GRACE_SECONDS}s, watchdog ${WATCHDOG_SECONDS}s," \
  "setup $SETUP, mirror '${MIRROR:-none}', command: ${COMMAND[*]}"
log "usage before: $(usage_line)"

# --- session --------------------------------------------------------------------
if session_alive "$SESSION"; then
  log "error: a session named $SESSION already exists; not touching it"
  exit 1
fi

# try_new TYPE: one `colab new`; true when the session is listed afterwards.
try_new() {
  local flag=(--gpu "$1")
  if [ "$1" = CPU ]; then
    flag=()
  fi
  set +e
  cli 600 new -s "$SESSION" "${flag[@]}" 2>&1 | sed "s/^/  colab new $1: /"
  set -e
  if session_alive "$SESSION"; then
    CREATED=1
    return 0
  fi
  return 1
}

IFS=, read -r -a GPUS <<<"$GPU"
GOT=""
for ((I = 0; I < ${#GPUS[@]}; I++)); do
  TRY_START=$(date +%s)
  while true; do
    if try_new "${GPUS[$I]}"; then
      GOT=${GPUS[$I]}
      break 2
    fi
    if ((I < ${#GPUS[@]} - 1)) || (($(date +%s) - TRY_START >= NEW_RETRY_SECONDS)); then
      log "no ${GPUS[$I]} session"
      break
    fi
    sleep 30
  done
done
if [ -z "$GOT" ]; then
  log "error: could not create a session of any type in '$GPU'"
  exit 3
fi
CREATED_AT=$(date +%s)
log "session created ($GOT): $(cli 120 sessions 2>&1 | grep "^\[$SESSION\] " || true)"
# The first command after creation often fails with "Connection was lost".
GPU_INFO=$(retry 4 vm "$SESSION" 120 bash -c \
  'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "no GPU"')
log "VM GPU: $GPU_INFO"
case $GOT in
  CPU) EXPECTED="no GPU" ;;
  G4) EXPECTED="RTX PRO 6000" ;;
  *) EXPECTED=$GOT ;;
esac
if [[ "$GPU_INFO" != *"$EXPECTED"* ]]; then
  log "error: asked for $GOT but the VM reports '$GPU_INFO'"
  exit 3
fi
DEVICE=cuda
if [ "$GOT" = CPU ]; then
  DEVICE=cpu
fi
log "usage with the session up: $(usage_line)"

# --- code, watchdog, setup ----------------------------------------------------------
tar -czf "$WORK/code.tgz" --exclude=__pycache__ --exclude='*.pyc' \
  scripts configs src/dermadrift pyproject.toml uv.lock
retry 2 upload_file "$SESSION" "$WORK/code.tgz" "$VM_XFER/code.tgz"
rm -f "$WORK/code.tgz"
vm "$SESSION" 300 bash -c "mkdir -p $VM_ROOT $VM_JOB_DIR && tar -xzf $VM_XFER/code.tgz -C $VM_ROOT && rm $VM_XFER/code.tgz"
log "code unpacked in $VM_ROOT"

# Each launch is one simple command line: a backgrounded `a && b &` list would keep
# the ssh channel open until the job ends.
grep -q armed <<<"$(printf 'cd %q\nsetsid nohup scripts/colab_vm_release.sh watchdog %q >>%q 2>&1 </dev/null &\necho armed\n' \
  "$VM_ROOT" "$WATCHDOG_SECONDS" "$VM_JOB_DIR/release.log" | vm_script "$SESSION" 60)"
log "VM watchdog armed: release in ${WATCHDOG_SECONDS}s at the latest"

if [ "$SETUP" -eq 1 ]; then
  UV_VERSION=$(uv --version | cut -d' ' -f2)
  grep -q launched <<<"$(printf 'cd %q\nTZ=%q setsid nohup bash -c %q >/dev/null 2>&1 </dev/null &\necho launched\n' \
    "$VM_ROOT" "$VM_TZ" \
    "scripts/colab_vm_setup.sh $UV_VERSION $VM_XFER/dinov3.tar $DEVICE >$VM_JOB_DIR/setup.log 2>&1; echo \$? >$VM_JOB_DIR/setup.exit" |
    vm_script "$SESSION" 60)"
  log "setup started on the VM (uv $UV_VERSION); uploading the DINOv3 weights meanwhile"
  tar -cf "$WORK/dinov3.tar" -C "$HOME/.cache/huggingface/hub" models--facebook--dinov3-vitb16-pretrain-lvd1689m
  retry 2 upload_file "$SESSION" "$WORK/dinov3.tar" "$VM_XFER/dinov3.tar"
  rm -f "$WORK/dinov3.tar"
  vm "$SESSION" 60 touch "$VM_XFER/dinov3.tar.ok"
  SETUP_EXIT=""
  for ((WAITED = 0; WAITED < SETUP_SECONDS; WAITED += 20)); do
    sleep 20
    SETUP_EXIT=$(vm "$SESSION" 60 cat "$VM_JOB_DIR/setup.exit" 2>/dev/null || true)
    if [ -n "$SETUP_EXIT" ]; then
      break
    fi
  done
  vm "$SESSION" 120 cat "$VM_JOB_DIR/setup.log" >"$LOCAL_DIR/setup.log" 2>&1 || true
  grep -E "^(uv:|python|GPU OK|imagenette|weights OK|setup OK|upstream OK|environment|official|error|20[0-9-]+ [0-9:]+ )" \
    "$LOCAL_DIR/setup.log" | sed 's/^/  setup: /' || true
  if [ "$SETUP_EXIT" != "0" ]; then
    log "error: VM setup failed (exit '${SETUP_EXIT:-timeout}'), see $LOCAL_DIR/setup.log"
    tail -20 "$LOCAL_DIR/setup.log" | sed 's/^/  setup: /'
    exit 4
  fi
  log "setup done, $(((($(date +%s) - CREATED_AT) + 30) / 60)) min after session creation; usage: $(usage_line)"
fi

# --- start ----------------------------------------------------------------------
grep -q launched <<<"$(printf 'cd %q\nTZ=%q setsid nohup scripts/colab_vm_run.sh %q %q %q %s >/dev/null 2>&1 </dev/null &\necho launched\n' \
  "$VM_ROOT" "$VM_TZ" "$JOB" "$MAX_SECONDS" "$GRACE_SECONDS" "$(printf '%q ' "${COMMAND[@]}")" |
  vm_script "$SESSION" 60)"
sleep 10
STARTED=$(retry 3 vm "$SESSION" 60 cat "$VM_JOB_DIR/started" 2>/dev/null || true)
if [ -z "$STARTED" ]; then
  log "error: the job did not start on the VM"
  exit 5
fi
log "job started on the VM at ${STARTED#* }, $(((${STARTED%% *} - CREATED_AT + 30) / 60)) min after session creation"

# --- supervise ------------------------------------------------------------------
mirror_logs() {
  if vm "$SESSION" 300 tar -czf - -C "$VM_ROOT/outputs/logs" "colab-$JOB" >"$WORK/logs.tgz" 2>/dev/null &&
    tar -xzf "$WORK/logs.tgz" -C outputs/logs; then
    return 0
  fi
  log "warning: log mirror failed"
  return 1
}

declare -A MIRRORED=()
mirror_class() {
  local name=$1 dest=$ROOT/$MIRROR/$1 tar_name="$JOB-$1.tar" remote_md5 count
  if [ -e "$dest" ]; then
    log "local $MIRROR/$name already exists, left untouched"
    MIRRORED[$name]=1
    return 0
  fi
  remote_md5=$(printf 'mkdir -p %q && tar -cf %q -C %q --exclude=checkpoint.pt %q && md5sum %q | cut -d" " -f1\n' \
    "$VM_XFER" "$VM_XFER/$tar_name" "$VM_ROOT/$MIRROR" "$name" "$VM_XFER/$tar_name" | vm_script "$SESSION" 120) || return 1
  mkdir -p "$STAGE"
  retry 3 cli 600 download -s "$SESSION" "$VM_XFER/$tar_name" "$STAGE/$tar_name" >/dev/null || return 1
  if [ "$(md5sum "$STAGE/$tar_name" | cut -d' ' -f1)" != "$remote_md5" ]; then
    log "warning: md5 mismatch for class $name, retrying next cycle"
    return 1
  fi
  rm -rf "${STAGE:?}/$name"
  tar -xf "$STAGE/$tar_name" -C "$STAGE"
  count=$(find "$STAGE/$name" -name '*.png' | wc -l)
  if [ ! -e "$STAGE/$name/done" ] || [ "$count" -eq 0 ] ||
    [ -n "$(find "$STAGE/$name" -type f ! -name '*.png' ! -name 'done')" ]; then
    log "warning: class $name tarball is incomplete or has extra files, retrying next cycle"
    return 1
  fi
  mkdir -p "$ROOT/$MIRROR"
  if [ -e "$dest" ]; then
    log "local $MIRROR/$name appeared meanwhile, left untouched"
  else
    mv "$STAGE/$name" "$dest"
    log "mirrored class $name ($count PNG + done) to $MIRROR/$name"
  fi
  rm -f "$STAGE/$tar_name"
  MIRRORED[$name]=1
}

FAILURES=0
VM_STATE=""
FIRST_LOGGED=0
SPEED_LOGGED=0
ROWS_LOGGED=1
while true; do
  # sleep in the background so that SIGTERM is handled at once
  sleep "$POLL_SECONDS" &
  wait $!
  if (($(date +%s) - CREATED_AT > SETUP_SECONDS + MAX_SECONDS + GRACE_SECONDS + 900)); then
    log "error: local deadline passed, stopping the session"
    exit 6
  fi
  # The VM logs are stamped in VM_TZ; parse them in the same zone.
  if ! VM_STATE=$(printf 'D=%q; M=%q; export TZ=%q\n%s\n' "$VM_JOB_DIR" "$MIRROR" "$VM_TZ" '
cd /content/final-project
if [ -e "$D/exit_code" ]; then echo "EXIT $(cat "$D/exit_code")"; else echo RUNNING; fi
F=$(ls "$D"/class_*.log 2>/dev/null | head -1)
L=$(ls "$D"/class_*.log 2>/dev/null | tail -1)
if [ -n "$L" ]; then echo "LAST $(grep -E "step +[0-9]+/" "$L" | tail -1)"; fi
if [ -n "$F" ]; then
  S0=$(grep -m1 -E "step +0/" "$F" | cut -d" " -f1,2)
  if [ -n "$S0" ]; then echo "FIRST $(date -d "$S0" +%s)"; fi
  A=$(grep -m1 -E "step +1000/" "$F" | cut -d" " -f1,2)
  B=$(grep -m1 -E "step +1500/" "$F" | cut -d" " -f1,2)
  if [ -n "$A" ] && [ -n "$B" ]; then
    echo "SPEED $(awk -v a="$(date -d "$A" +%s.%N)" -v b="$(date -d "$B" +%s.%N)" "BEGIN { printf \"%.2f\", (b - a) / 5 }")"
  fi
fi
echo "GPU $(tail -1 "$D/gpu.csv" 2>/dev/null)"
if [ -e "$D/speed_gate" ]; then echo "GATE $(cat "$D/speed_gate")"; fi
if [ -n "$M" ] && [ -d "$M" ]; then
  for C in "$M"/[0-9][0-9][0-9][0-9]; do if [ -e "$C/done" ]; then echo "DONE ${C##*/}"; fi; done
fi' | vm_script "$SESSION" 120 2>/dev/null) || [ -z "$VM_STATE" ]; then
    FAILURES=$((FAILURES + 1))
    log "warning: status check failed ($FAILURES in a row)"
    if ! session_alive "$SESSION"; then
      CREATED=0
      log "ERROR: SESSION LOST: $SESSION is no longer listed by Colab (reclaimed or released)."
      log "ERROR: mirrored classes: ${!MIRRORED[*]}; any other class of this job is gone and must be redone."
      exit 7
    fi
    if [ "$FAILURES" -ge 6 ]; then
      log "error: 6 status checks failed in a row, giving up and stopping the session"
      exit 8
    fi
    continue
  fi
  FAILURES=0
  # Kernel activity, so the backend does not treat the runtime as idle.
  echo 'pass' | timeout 120 "$COLAB" exec -s "$SESSION" --timeout 60 >/dev/null 2>&1 || log "warning: keepalive exec failed"
  log "$(grep -E '^(RUNNING|EXIT)' <<<"$VM_STATE") | $(grep '^LAST' <<<"$VM_STATE" | cut -c6- | cut -d'|' -f1,2) | gpu $(grep '^GPU' <<<"$VM_STATE" | cut -c5-) | $(usage_line)"
  FIRST=$(grep '^FIRST' <<<"$VM_STATE" | cut -d' ' -f2 || true)
  if [ "$FIRST_LOGGED" -eq 0 ] && [ -n "$FIRST" ]; then
    log "first optimization step at $(date -d "@$FIRST" '+%F %T'), $(((FIRST - CREATED_AT + 30) / 60)) min after session creation"
    FIRST_LOGGED=1
  fi
  SPEED=$(grep '^SPEED' <<<"$VM_STATE" | cut -d' ' -f2 || true)
  if [ "$SPEED_LOGGED" -eq 0 ] && [ -n "$SPEED" ]; then
    log "speed of the first class, steps 1000 to 1500: $SPEED s per 100 steps (local RTX 3090 Ti: 16.3, gate 12.5)"
    SPEED_LOGGED=1
  fi
  if [ -n "$MIRROR" ]; then
    while read -r NAME; do
      if [ -n "$NAME" ] && [ -z "${MIRRORED[$NAME]:-}" ]; then
        mirror_class "$NAME" || log "warning: mirror of class $NAME failed, will retry"
      fi
    done < <(grep '^DONE' <<<"$VM_STATE" | cut -d' ' -f2)
  fi
  if mirror_logs && [ -e "$LOCAL_DIR/classes.tsv" ]; then
    while (($(wc -l <"$LOCAL_DIR/classes.tsv") > ROWS_LOGGED)); do
      ROWS_LOGGED=$((ROWS_LOGGED + 1))
      log "class result (class, status, wall s, peak MiB, s/100 steps, gpu): $(sed -n "${ROWS_LOGGED}p" "$LOCAL_DIR/classes.tsv" | tr '\t' ' ')"
    done
  fi
  if grep -q '^EXIT' <<<"$VM_STATE"; then
    break
  fi
done

JOB_EXIT=$(grep '^EXIT' <<<"$VM_STATE" | cut -d' ' -f2)
log "job finished on the VM with status $JOB_EXIT"
if grep -q '^GATE' <<<"$VM_STATE"; then
  log "SPEED GATE: $(grep '^GATE' <<<"$VM_STATE" | cut -c6-)"
fi
if [ -n "$MIRROR" ]; then
  for NAME in $(grep '^DONE' <<<"$VM_STATE" | cut -d' ' -f2); do
    if [ -z "${MIRRORED[$NAME]:-}" ]; then
      retry 3 mirror_class "$NAME" || log "ERROR: class $NAME could not be mirrored"
    fi
  done
fi
mirror_logs || true
if vm "$SESSION" 60 touch "$VM_JOB_DIR/ack"; then
  log "ack sent; waiting for the VM to release itself"
  sleep 45
  if session_alive "$SESSION"; then
    log "the VM has not released itself 45 s after the ack; stopping it from here"
  else
    CREATED=0
    log "the VM released itself after the ack (session gone)"
  fi
fi
exit $((JOB_EXIT == 0 ? 0 : 1))
