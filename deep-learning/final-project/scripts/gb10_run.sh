#!/usr/bin/env bash
# Run jobs on the NVIDIA GB10 host (default gb10c, override with GB10_HOST=...), detached from
# ssh. The host is ours alone while we use it, so there is no guard (unlike remote_run.sh on
# nptu); every job still runs under the host's scripts/gpu.sh, one job at a time.
#
#   scripts/gb10_run.sh NAME COMMAND [ARGS...]   start; prints the launcher PID
#   scripts/gb10_run.sh --status [NAME]          state and last log lines of one or all jobs
#   scripts/gb10_run.sh --logs NAME              copy the log to outputs/logs/gb10c-NAME.log
#   scripts/gb10_run.sh --fetch PATH             copy finished results under outputs/PATH
#   scripts/gb10_run.sh --stop NAME              SIGTERM to the job's process group
#
# COMMAND runs from ~/final-project on the host, e.g.
#   scripts/gb10_run.sh eg2-c4 scripts/run_eg2.sh dermadrift.distill --config configs/dermamnist_dinov3.args \
#     configs/dermamnist_mocov3.args configs/dermamnist_mocov3_text_eg2_desc.args --classes 4
# Files on the host, under ~/final-project/outputs/logs/: NAME.log (timestamped output of the
# command, plus an exit line), NAME.pid (launcher PID = its process group).
# --fetch PATH is the folder that holds the class folders (e.g. outputs/dermamnist/
# mocov3_text_eg2_desc); the `done` check looks only at the folders directly under PATH.
# --fetch copies a class folder only when it is finished (has `done`) and does not exist
# locally, never checkpoint.pt. Other files (run-*.json records) are copied when they do not
# exist locally or the remote copy is newer; local files are never replaced by older ones.
# The host's ~/.cache/huggingface/hub belongs to root (written by a container), so every job
# runs with HF_HOME=~/final-project/data/hf-home (data/ is git-ignored); weights are
# downloaded there by scripts/gb10_setup.sh. The host has no C compiler, which Triton needs
# for torch.compile: CC is scripts/gb10_cc.sh (zig cc). Triton, Inductor and temporary files
# also stay under data/ (TRITON_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, TMPDIR).
# Only processes started by this script are signalled: --stop checks that the PID still runs
# the gb10_run launcher before it signals the group.
# Bring-up of the host: scripts/gb10_sync.sh, then scripts/gb10_run.sh setup scripts/gb10_setup.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

if [ $# -lt 1 ]; then
  awk 'NR > 1 && !/^#/ { exit } NR > 1 { print }' "$0" >&2
  exit 2
fi
HOST=${GB10_HOST:-gb10c}
REMOTE_DIR=final-project
if [[ $1 == --stop || $1 == --logs || $1 == --fetch ]] && [ $# -lt 2 ]; then
  echo "error: $1 needs an argument (usage at the top of $0)" >&2
  exit 2
fi

# remote SCRIPT_PREFIX: run the prefix (variable assignments) and the script on stdin on HOST.
remote() {
  {
    printf 'set -euo pipefail\nexport PATH=$HOME/.local/bin:$PATH\ncd %q\nexport HF_HOME=$PWD/data/hf-home CC=$PWD/scripts/gb10_cc.sh TRITON_CACHE_DIR=$PWD/data/triton-cache TORCHINDUCTOR_CACHE_DIR=$PWD/data/inductor-cache TMPDIR=$PWD/data/tmp\nmkdir -p data/tmp\n' "$REMOTE_DIR"
    printf '%s\n' "$1"
    cat
  } | ssh -o BatchMode=yes "$HOST" bash -s
}

case $1 in
  --status)
    remote "$(printf 'NAMES=(%q)' "${2:-}")" <<'EOF'
if [ -z "${NAMES[0]}" ]; then
  NAMES=()
  for PID_FILE in outputs/logs/*.pid; do
    [ -e "$PID_FILE" ] && NAMES+=("$(basename "$PID_FILE" .pid)")
  done
fi
for NAME in "${NAMES[@]}"; do
  PID=$(cat "outputs/logs/$NAME.pid")
  STATE=finished
  if kill -0 "$PID" 2>/dev/null && grep -qa gb10_run "/proc/$PID/cmdline" 2>/dev/null; then
    STATE=running
  fi
  echo "== $NAME: launcher $PID $STATE"
  tail -n 3 "outputs/logs/$NAME.log" 2>/dev/null | cut -c 1-200 | sed 's/^/  log: /' || true
done
echo "== GPU processes (pid, name)"
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
EOF
    ;;
  --stop)
    remote "$(printf 'NAME=%q' "$2")" <<'EOF'
PID=$(cat "outputs/logs/$NAME.pid")
# A finished launcher's PID can be reused: signal it only if it still runs our launcher.
if ! kill -0 "$PID" 2>/dev/null || ! grep -qa gb10_run "/proc/$PID/cmdline" 2>/dev/null; then
  echo "$NAME is not running (launcher $PID)"
  exit 0
fi
# The launcher was started with setsid, so its PID is the process group of the job.
kill -TERM -- "-$PID"
# The launcher bash dies at once; wait until every process of the group (python) has exited.
for _ in $(seq 30); do
  kill -0 -- "-$PID" 2>/dev/null || break
  sleep 1
done
if kill -0 -- "-$PID" 2>/dev/null; then
  echo "error: process group $PID still has processes after 30 s:" >&2
  ps -o pid,args -g "$PID" >&2 || true
  exit 1
fi
echo "stopped $NAME"
EOF
    ;;
  --logs)
    NAME=$2
    mkdir -p outputs/logs
    ssh -o BatchMode=yes "$HOST" cat "$REMOTE_DIR/outputs/logs/$NAME.log" >"outputs/logs/$HOST-$NAME.log.tmp"
    mv "outputs/logs/$HOST-$NAME.log.tmp" "outputs/logs/$HOST-$NAME.log"
    echo "copied outputs/logs/$HOST-$NAME.log"
    ;;
  --fetch)
    FETCH_PATH=${2%/}
    if [[ $FETCH_PATH != outputs/* ]] || [[ $FETCH_PATH == *..* ]]; then
      echo "error: PATH must be inside outputs/" >&2
      exit 2
    fi
    STAGE=$(mktemp -d "$ROOT/outputs/.fetch.XXXXXX")
    trap 'rm -rf "$STAGE"' EXIT
    ssh -o BatchMode=yes "$HOST" tar -cf - -C "$REMOTE_DIR" --exclude=checkpoint.pt "$FETCH_PATH" |
      tar -xf - -C "$STAGE"
    mkdir -p "$FETCH_PATH"
    for ITEM in "$STAGE/$FETCH_PATH"/*; do
      DEST=$FETCH_PATH/$(basename "$ITEM")
      if [ -f "$ITEM" ] && [ -f "$DEST" ] && [ "$ITEM" -nt "$DEST" ]; then
        mv "$ITEM" "$DEST"
        echo "updated $DEST"
      elif [ -e "$DEST" ]; then
        echo "kept local $DEST"
      elif [ -d "$ITEM" ] && [[ $(basename "$ITEM") =~ ^[0-9]{4}$ ]] && [ ! -e "$ITEM/done" ]; then
        echo "skipped unfinished class $DEST"
      else
        mv "$ITEM" "$DEST"
        echo "fetched $DEST"
      fi
    done
    ;;
  -*)
    echo "error: unknown option $1" >&2
    exit 2
    ;;
  *)
    NAME=$1
    shift
    if [[ ! $NAME =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || [ $# -eq 0 ]; then
      echo "error: usage: scripts/gb10_run.sh NAME COMMAND [ARGS...]" >&2
      exit 2
    fi
    remote "$(printf 'NAME=%q\nCOMMAND=(' "$NAME"; printf '%q ' "$@"; printf ')')" <<'EOF'
mkdir -p outputs/logs
PID_FILE=outputs/logs/$NAME.pid
if [ -e "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null && grep -qa gb10_run "/proc/$(cat "$PID_FILE")/cmdline" 2>/dev/null; then
  echo "error: $NAME is already running (launcher $(cat "$PID_FILE"))" >&2
  exit 1
fi
# setsid makes the launcher the leader of its own session and process group, so it
# survives the ssh disconnect and --stop can signal exactly this group. Its $0 is
# gb10_run, which --status, --stop and gb10_sync.sh look for in /proc/PID/cmdline.
setsid nohup bash -c '
  NAME=$1
  shift
  printf "%(%F %T)T [gb10_run] start: %s\n" -1 "$*" >>"outputs/logs/$NAME.log"
  scripts/gpu.sh "$@" 2>&1 |
    while IFS= read -r LINE; do printf "%(%F %T)T %s\n" -1 "$LINE"; done >>"outputs/logs/$NAME.log"
  CODE=${PIPESTATUS[0]}
  printf "%(%F %T)T [gb10_run] exit %s\n" -1 "$CODE" >>"outputs/logs/$NAME.log"
  exit "$CODE"
' gb10_run "$NAME" "${COMMAND[@]}" </dev/null >/dev/null 2>&1 &
echo $! >"$PID_FILE"
sleep 1
echo "started $NAME on $(hostname): launcher PID $(cat "$PID_FILE")"
ps -o pid,pgid,sid,args --sid "$(cat "$PID_FILE")" || true
EOF
    ;;
esac
