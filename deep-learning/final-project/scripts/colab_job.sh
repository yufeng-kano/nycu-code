#!/usr/bin/env bash
# Run one job on a fresh Colab session, from creation to stop, under a detached local
# supervisor that survives the shell that started it.
#
# Steps: create the session (named after the job; GPU may be a fallback list), check
# the hardware, arm a VM-side watchdog that releases the VM after a hard cap, upload the
# code and commit it on the VM as a snapshot git repository (the run records of
# dermadrift.distill name that commit; its message names the local commit and the
# uncommitted local paths), build the environment on the VM with
# scripts/colab_vm_setup.sh while the data and weights upload (40 MB chunks, md5
# checked), start COMMAND detached through scripts/colab_vm_run.sh, then poll every
# COLAB_POLL_SECONDS (default 120): log progress, speed and the unit burn, mirror
# finished class folders (PNG files and the done marker, never checkpoint.pt) into the
# local MIRROR_DIR (never overwriting a local class), mirror the run-*.json records at
# the MIRROR_DIR root (never overwriting a record that existed locally before the job)
# and the job logs into outputs/logs/colab-JOB/, and stop the session when the command
# ends. Every exit path, including errors and SIGTERM, stops the session; the VM also
# releases itself when the job ends (after the supervisor's ack, or after
# COLAB_GRACE_SECONDS). A failed `colab sessions` call never counts as a lost session.
#
# Usage: scripts/colab_job.sh JOB GPU [--mirror MIRROR_DIR] [--max-hours HOURS]
#          [--needs LIST] [--upload PATH]... [--no-setup] -- COMMAND [ARGS...]
#   GPU is a `colab new --gpu` type (A100, H100, G4) or CPU for a dry run, or a comma
#   list such as H100,G4,A100: each type is tried once, the last one is retried for
#   COLAB_NEW_RETRY_SECONDS (default 600) while Colab refuses it.
#   --max-hours caps the command on the VM (default 2.5).
#   --max-units lowers that cap so that the session costs at most UNITS: the session's
#     burn rate is the account rate after creation minus the rate before, and 10 minutes
#     of setup are counted in.
#   --needs is what the VM setup prepares, a comma list of imagenette, dermamnist (the
#     local train split and classes.json, uploaded), dinov3 (weights uploaded from the
#     local cache), siglip2 and mocov3 (downloaded on the VM), eg2 (the EmbeddingGemma 2
#     environment envs/eg2 and its weights, for scripts/run_eg2.sh); default imagenette,dinov3.
#   --upload uploads a local file or folder under data/ to the same path on the VM
#     (e.g. text features for the text term).
#   --no-setup skips the environment build, the data and the weights (driver tests only).
#   COMMAND runs on the VM from the project root. ImageNette with the official module:
#   scripts/colab_job.sh inet-a A100 --mirror outputs/imagenette/dinov3_noise_ipc10 \
#     --max-hours 2.25 -- scripts/colab_vm_distill.sh outputs/imagenette/dinov3_noise_ipc10 10000 1 2 3 4 5
#   DermaMNIST with our entry point (all classes in one process):
#   scripts/colab_job.sh derma-siglip2 H100,G4,A100 --mirror outputs/dermamnist/siglip2_noise_ipc10 \
#     --max-hours 2.25 --needs dermamnist,siglip2 -- scripts/colab_vm_dermadrift.sh \
#     scripts/run.sh dermadrift.distill --config configs/dermamnist_dinov3.args configs/dermamnist_siglip2.args \
#     --classes 5 0 1 2 3 4 6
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
MAX_UNITS=""
SETUP=1
NEEDS=imagenette,dinov3
UPLOADS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  case $1 in
    --mirror) MIRROR=${2%/} && shift 2 ;;
    --max-hours) MAX_HOURS=$2 && shift 2 ;;
    --max-units) MAX_UNITS=$2 && shift 2 ;;
    --needs) NEEDS=$2 && shift 2 ;;
    --upload) UPLOADS+=("${2%/}") && shift 2 ;;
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
IFS=, read -r -a NEED_LIST <<<"$NEEDS"
for NEED in "${NEED_LIST[@]}"; do
  case $NEED in
    imagenette | dermamnist | dinov3 | siglip2 | mocov3 | eg2) ;;
    *) echo "error: unknown --needs item '$NEED'" >&2 && exit 2 ;;
  esac
done
for UPLOAD in "${UPLOADS[@]}"; do
  if [[ "$UPLOAD" != data/* || "$UPLOAD" == *..* || ! -e "$UPLOAD" ]]; then
    echo "error: --upload $UPLOAD must be an existing path under data/" >&2
    exit 2
  fi
done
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
  OPTIONS=(--max-hours "$MAX_HOURS" --needs "$NEEDS")
  if [ -n "$MAX_UNITS" ]; then
    OPTIONS+=(--max-units "$MAX_UNITS")
  fi
  if [ -n "$MIRROR" ]; then
    OPTIONS+=(--mirror "$MIRROR")
  fi
  for UPLOAD in "${UPLOADS[@]}"; do
    OPTIONS+=(--upload "$UPLOAD")
  done
  if [ "$SETUP" -eq 0 ]; then
    OPTIONS+=(--no-setup)
  fi
  COLAB_JOB_DETACHED=1 setsid nohup "$0" "$JOB" "$GPU" "${OPTIONS[@]}" -- "${COMMAND[@]}" \
    >>"$SUPERVISOR_LOG" 2>&1 </dev/null &
  echo "supervisor for $JOB started (pid $!), log: $SUPERVISOR_LOG"
  exit 0
fi

echo $$ >"$PID_FILE"
# fd 3 is the supervisor log. A signal can arrive inside a function call with its own
# redirection (mirror_logs writes `vm ... >logs.tgz 2>/dev/null`); the handlers then
# write to that file unless they switch back to fd 3 first.
exec 3>&1
SESSION=$JOB
ENDPOINT=""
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
# Set once we know no session had this name before us: from then on any session with
# this name is ours, also one that `colab new` allocated while a signal was pending.
OURS=0
# Run records that existed locally before this job; they are never overwritten.
declare -A LOCAL_RECORDS=()
if [ -n "$MIRROR" ]; then
  for RECORD in "$ROOT/$MIRROR"/run-*.json; do
    if [ -e "$RECORD" ]; then
      LOCAL_RECORDS[$(basename "$RECORD")]=1
    fi
  done
fi

# shellcheck disable=SC2329  # called by the EXIT trap
cleanup() {
  local status=$? state=""
  trap - EXIT INT TERM HUP
  exec 1>&3 2>&3
  if [ "$OURS" -eq 1 ] && [ "$CREATED" -eq 0 ]; then
    # `colab new` may have allocated the session after all; stop it unless it is
    # verifiably absent.
    state=$(session_state "$SESSION" "$ENDPOINT")
    if [ "$state" != absent ]; then
      log "session $SESSION is $state after an unfinished creation; stopping it"
      CREATED=1
    fi
  fi
  if [ "$CREATED" -eq 1 ] && [ "$(session_state "$SESSION" "$ENDPOINT")" = absent ]; then
    log "session $SESSION is already gone, nothing to stop"
  elif [ "$CREATED" -eq 1 ]; then
    log "stopping session $SESSION"
    retry 3 cli 180 stop -s "$SESSION" || true
    state=$(session_state "$SESSION" "$ENDPOINT")
    case $state in
      absent) log "session $SESSION stopped" ;;
      listed) log "ERROR: session $SESSION is STILL ALIVE after stop; run: $COLAB stop -s $SESSION" ;;
      *) log "ERROR: cannot verify that session $SESSION stopped (colab sessions fails); run: $COLAB sessions" ;;
    esac
  fi
  log "usage after: $(usage_line)"
  rm -rf "$WORK" "$STAGE"
  rm -f "$PID_FILE"
  log "supervisor exits with status $status"
}
trap cleanup EXIT
trap 'exec 1>&3 2>&3; log "signal received, shutting down"; exit 130' INT TERM HUP

log "job $JOB: gpu $GPU, max $MAX_HOURS h, max units ${MAX_UNITS:-none}, grace ${GRACE_SECONDS}s, watchdog ${WATCHDOG_SECONDS}s," \
  "setup $SETUP, needs $NEEDS, uploads '${UPLOADS[*]}', mirror '${MIRROR:-none}', command: ${COMMAND[*]}"
USAGE_BEFORE=$(usage_line) || true
log "usage before: $USAGE_BEFORE"

# --- session --------------------------------------------------------------------
STATE=$(session_state "$SESSION")
if [ "$STATE" != absent ]; then
  log "error: session $SESSION is $STATE before creation (a session with this name exists, or Colab is unreachable); not touching it"
  exit 1
fi
OURS=1

# try_new TYPE: one `colab new`; true when the session is listed afterwards.
try_new() {
  local flag=(--gpu "$1") state
  if [ "$1" = CPU ]; then
    flag=()
  fi
  # The account burn rate right before this attempt, for --max-units.
  USAGE_BEFORE=$(usage_line) || true
  set +e
  cli 600 new -s "$SESSION" "${flag[@]}" 2>&1 | sed "s/^/  colab new $1: /"
  set -e
  state=$(session_state "$SESSION")
  # A network blip must not end a long queue: wait (without another `colab new`) until
  # Colab answers again, at most COLAB_NEW_RETRY_SECONDS.
  local since
  since=$(date +%s)
  while [ "$state" = unknown ] && (($(date +%s) - since < NEW_RETRY_SECONDS)); do
    log "warning: cannot tell whether colab new created $SESSION (colab sessions fails); asking again"
    sleep 30
    state=$(session_state "$SESSION")
  done
  case $state in
    listed)
      CREATED=1
      return 0
      ;;
    absent) return 1 ;;
    *)
      log "error: cannot tell whether colab new created $SESSION (colab sessions fails)"
      exit 3
      ;;
  esac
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
SESSION_LINE=$(cli 120 sessions 2>&1 | grep -F "[$SESSION] " || true)
ENDPOINT=$(awk '{ print $2 }' <<<"$SESSION_LINE")
log "session created ($GOT): $SESSION_LINE"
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
USAGE_UP=$(usage_line) || true
log "usage with the session up: $USAGE_UP"
if [ -n "$MAX_UNITS" ]; then
  RATE=$(awk -v a="$(sed -nE 's/.*Usage rate: ([0-9.]+)\/hr.*/\1/p' <<<"$USAGE_BEFORE")" \
    -v b="$(sed -nE 's/.*Usage rate: ([0-9.]+)\/hr.*/\1/p' <<<"$USAGE_UP")" 'BEGIN { printf "%.2f", b - a }')
  if awk -v r="$RATE" 'BEGIN { exit !(r > 0) }'; then
    UNIT_SECONDS=$(awk -v u="$MAX_UNITS" -v r="$RATE" 'BEGIN { printf "%d", u / r * 3600 - 600 }')
    if ((UNIT_SECONDS < MAX_SECONDS)); then
      MAX_SECONDS=$UNIT_SECONDS
      WATCHDOG_SECONDS=${COLAB_WATCHDOG_SECONDS:-$((SETUP_SECONDS + MAX_SECONDS + GRACE_SECONDS + 600))}
    fi
    log "session burn rate $RATE units/h; cap of the command ${MAX_SECONDS}s, at most $MAX_UNITS units with 10 min of setup"
  else
    log "warning: cannot read the session burn rate ('$RATE'); keeping the cap of ${MAX_SECONDS}s"
  fi
fi

# --- watchdog, code, snapshot, setup --------------------------------------------------
# The watchdog is armed before any upload, from the local copy of the release script.
# Each launch is one simple command line: a backgrounded `a && b &` list would keep
# the ssh channel open until the job ends.
# shellcheck disable=SC2329  # called through retry
arm_watchdog() {
  grep -q armed <<<"$(printf 'mkdir -p %q\nsetsid nohup bash -c %q colab_vm_release.sh watchdog %q >>%q 2>&1 </dev/null &\necho armed\n' \
    "$VM_JOB_DIR" "$(cat scripts/colab_vm_release.sh)" "$WATCHDOG_SECONDS" "$VM_JOB_DIR/release.log" |
    vm_script "$SESSION" 60)"
}
retry 3 arm_watchdog
log "VM watchdog armed: release in ${WATCHDOG_SECONDS}s at the latest"

LOCAL_HEAD=$(git rev-parse HEAD)
LOCAL_STATUS=$(git status --porcelain -- .)
tar -czf "$WORK/code.tgz" --exclude=__pycache__ --exclude='*.pyc' --exclude=.ruff_cache \
  scripts configs src/dermadrift docs pyproject.toml uv.lock .gitignore \
  envs/eg2/pyproject.toml envs/eg2/uv.lock
retry 2 upload_file "$SESSION" "$WORK/code.tgz" "$VM_XFER/code.tgz"
rm -f "$WORK/code.tgz"
vm "$SESSION" 300 bash -c "mkdir -p $VM_ROOT $VM_JOB_DIR && tar -xzf $VM_XFER/code.tgz -C $VM_ROOT && rm $VM_XFER/code.tgz"
log "code unpacked in $VM_ROOT"

# The same snapshot idea as scripts/remote_sync.sh: dermadrift.distill records the
# commit and diff of the project, so the VM copy is a git repository of its own.
SNAPSHOT_MESSAGE="snapshot of $LOCAL_HEAD plus $(grep -c . <<<"$LOCAL_STATUS" || true) uncommitted local paths, uploaded from $(hostname) at $(date '+%F %T %z')

git status --porcelain of the local project at upload:
${LOCAL_STATUS:-(clean)}"
SNAPSHOT=$(
  {
    printf 'cd %q\nMESSAGE=%q\n' "$VM_ROOT" "$SNAPSHOT_MESSAGE"
    cat <<'EOF'
set -euo pipefail
git init -q
# Runtime files that the project .gitignore leaves to the global ignore file.
printf '%s\n' __pycache__/ '*.pyc' .ruff_cache/ .venv/ >.git/info/exclude
git add -A
git -c user.name=colab_job -c user.email=colab_job@localhost commit -q -m "$MESSAGE"
if [ -n "$(git status --porcelain)" ]; then
  echo "error: files outside the snapshot:" >&2
  git status --short >&2
  exit 1
fi
echo "$(git rev-parse HEAD) $(git log -1 --format=%s)"
EOF
  } | vm_script "$SESSION" 120
)
log "VM snapshot repository: $SNAPSHOT"

if [ "$SETUP" -eq 1 ]; then
  UV_VERSION=$(uv --version | cut -d' ' -f2)
  SETUP_NEEDS=$NEEDS
  if [ ${#UPLOADS[@]} -gt 0 ]; then
    SETUP_NEEDS+=,upload
  fi
  grep -q launched <<<"$(printf 'cd %q\nTZ=%q setsid nohup bash -c %q >/dev/null 2>&1 </dev/null &\necho launched\n' \
    "$VM_ROOT" "$VM_TZ" \
    "scripts/colab_vm_setup.sh $UV_VERSION $DEVICE $VM_XFER $SETUP_NEEDS >$VM_JOB_DIR/setup.log 2>&1; echo \$? >$VM_JOB_DIR/setup.exit" |
    vm_script "$SESSION" 60)"
  log "setup started on the VM (uv $UV_VERSION, needs $SETUP_NEEDS); uploading meanwhile"
  # upload_tar NAME TAR_ARGS...: build NAME.tar locally, upload it, mark it complete.
  upload_tar() {
    local name=$1
    shift
    tar -cf "$WORK/$name.tar" "$@"
    retry 2 upload_file "$SESSION" "$WORK/$name.tar" "$VM_XFER/$name.tar"
    rm -f "$WORK/$name.tar"
    retry 3 vm "$SESSION" 60 touch "$VM_XFER/$name.tar.ok"
  }
  if [[ ",$NEEDS," == *,dermamnist,* ]]; then
    upload_tar dermamnist data/dermamnist/train data/dermamnist/classes.json
  fi
  if [[ ",$NEEDS," == *,dinov3,* ]]; then
    upload_tar dinov3 -C "$HOME/.cache/huggingface/hub" models--facebook--dinov3-vitb16-pretrain-lvd1689m
  fi
  if [ ${#UPLOADS[@]} -gt 0 ]; then
    upload_tar upload "${UPLOADS[@]}"
  fi
  SETUP_EXIT=""
  for ((WAITED = 0; WAITED < SETUP_SECONDS; WAITED += 20)); do
    sleep 20
    SETUP_EXIT=$(vm "$SESSION" 60 cat "$VM_JOB_DIR/setup.exit" 2>/dev/null || true)
    if [ -n "$SETUP_EXIT" ]; then
      break
    fi
  done
  vm "$SESSION" 120 cat "$VM_JOB_DIR/setup.log" >"$LOCAL_DIR/setup.log" 2>&1 || true
  grep -E "^(uv:|python|GPU OK|imagenette|dermamnist|unpacked|  upload:|siglip2 snapshot|mocov3 snapshot|weights OK|setup OK|upstream OK|environment|official|error|Traceback|20[0-9-]+ [0-9:]+ )" \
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

# mirror_records: copy the run-*.json records at the VM out_dir root into MIRROR_DIR.
# They are rewritten after every class, so a record of this job is replaced each time;
# a record that existed locally before the job is never touched.
declare -A RECORDS_SEEN=()
mirror_records() {
  local record name
  rm -rf "$WORK/records"
  mkdir -p "$WORK/records"
  if ! vm "$SESSION" 120 bash -c "cd $VM_ROOT/$MIRROR 2>/dev/null && ls run-*.json >/dev/null 2>&1 && tar -cf - run-*.json || true" \
    >"$WORK/records.tar" 2>/dev/null; then
    log "warning: run record mirror failed"
    return 1
  fi
  if [ ! -s "$WORK/records.tar" ]; then
    return 0
  fi
  if ! tar -xf "$WORK/records.tar" -C "$WORK/records"; then
    log "warning: run record tarball is damaged, retrying next cycle"
    return 1
  fi
  mkdir -p "$ROOT/$MIRROR"
  for record in "$WORK/records"/run-*.json; do
    name=$(basename "$record")
    if [ -n "${LOCAL_RECORDS[$name]:-}" ]; then
      continue
    fi
    if ! jq empty "$record" 2>/dev/null; then
      log "warning: run record $name is not valid JSON, retrying next cycle"
      continue
    fi
    if ! cmp -s "$record" "$ROOT/$MIRROR/$name"; then
      mv -f "$record" "$ROOT/$MIRROR/$name"
      if [ -z "${RECORDS_SEEN[$name]:-}" ]; then
        log "mirrored run record $MIRROR/$name"
        RECORDS_SEEN[$name]=1
      fi
    fi
  done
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
  # The step lines of the official module (scripts/colab_vm_distill.sh: class_*.log) and
  # of our entry point (scripts/colab_vm_dermadrift.sh: distill.log) have the same form.
  # shellcheck disable=SC2016  # expanded on the VM
  if ! VM_STATE=$(printf 'D=%q; M=%q\n%s\n' "$VM_JOB_DIR" "$MIRROR" '
cd /content/final-project
if [ -e "$D/exit_code" ]; then echo "EXIT $(cat "$D/exit_code")"; else echo RUNNING; fi
F=$(ls "$D"/class_*.log "$D"/distill.log 2>/dev/null | head -1)
L=$(ls "$D"/class_*.log "$D"/distill.log 2>/dev/null | tail -1)
if [ -n "$L" ]; then echo "LAST $(grep -E "step +[0-9]+/" "$L" | tail -1)"; fi
if [ -n "$F" ]; then
  S0=$(grep -m1 -E "step +0/" "$F" | cut -d" " -f1,2)
  if [ -n "$S0" ]; then echo "FIRST $S0"; fi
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
    STATE=$(session_state "$SESSION" "$ENDPOINT")
    if [ "$STATE" = absent ]; then
      # Confirm once more before declaring the session lost.
      sleep 30
      STATE=$(session_state "$SESSION" "$ENDPOINT")
    fi
    case $STATE in
      absent)
        log "ERROR: SESSION LOST: $SESSION is no longer listed by Colab (reclaimed or released)."
        log "ERROR: mirrored classes: ${!MIRRORED[*]}; any other class of this job is gone and must be redone."
        exit 7
        ;;
      listed)
        FAILURES=$((FAILURES + 1))
        log "warning: status check failed while the session is listed ($FAILURES in a row)"
        if [ "$FAILURES" -ge 6 ]; then
          log "error: 6 status checks failed in a row, giving up and stopping the session"
          exit 8
        fi
        ;;
      *) log "warning: status check failed and colab sessions fails too (network?); session state unknown, polling on" ;;
    esac
    continue
  fi
  FAILURES=0
  # Kernel activity, so the backend does not treat the runtime as idle.
  echo 'pass' | timeout 120 "$COLAB" exec -s "$SESSION" --timeout 60 >/dev/null 2>&1 || log "warning: keepalive exec failed"
  log "$(grep -E '^(RUNNING|EXIT)' <<<"$VM_STATE") | $(grep '^LAST' <<<"$VM_STATE" | cut -c6- | cut -d'|' -f1,2) | gpu $(grep '^GPU' <<<"$VM_STATE" | cut -c5-) | $(usage_line)"
  # The VM stamps its logs in VM_TZ, the same zone as this machine.
  FIRST=$(grep '^FIRST' <<<"$VM_STATE" | cut -d' ' -f2,3 || true)
  if [ "$FIRST_LOGGED" -eq 0 ] && [ -n "$FIRST" ]; then
    log "first optimization step at $FIRST, $((($(date -d "$FIRST" +%s) - CREATED_AT + 30) / 60)) min after session creation"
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
    mirror_records || true
  fi
  if mirror_logs && [ -e "$LOCAL_DIR/classes.tsv" ]; then
    while (($(wc -l <"$LOCAL_DIR/classes.tsv") > ROWS_LOGGED)); do
      ROWS_LOGGED=$((ROWS_LOGGED + 1))
      log "class result ($(head -1 "$LOCAL_DIR/classes.tsv" | tr '\t' ' ')): $(sed -n "${ROWS_LOGGED}p" "$LOCAL_DIR/classes.tsv" | tr '\t' ' ')"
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
  while read -r NAME; do
    if [ -n "$NAME" ] && [ -z "${MIRRORED[$NAME]:-}" ]; then
      retry 3 mirror_class "$NAME" || log "ERROR: class $NAME could not be mirrored"
    fi
  done < <(grep '^DONE' <<<"$VM_STATE" | cut -d' ' -f2)
  retry 3 mirror_records || log "ERROR: the run records could not be mirrored"
fi
mirror_logs || true
if vm "$SESSION" 60 touch "$VM_JOB_DIR/ack"; then
  log "ack sent; waiting for the VM to release itself"
  sleep 45
  if [ "$(session_state "$SESSION" "$ENDPOINT")" = absent ]; then
    CREATED=0
    log "the VM released itself after the ack (session gone)"
  else
    log "the VM has not released itself 45 s after the ack (or colab sessions fails); stopping it from here"
  fi
fi
exit $((JOB_EXIT == 0 ? 0 : 1))
