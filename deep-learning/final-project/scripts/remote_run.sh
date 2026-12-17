#!/usr/bin/env bash
# Run GPU jobs on another machine whose GPU is shared with production services (nptu).
# Every job runs under the host's scripts/gpu.sh (one job at a time) and
# scripts/guard_shared_gpu.py (killed the moment a service uses the GPU, restarted after
# 15 quiet minutes, so the command must be resumable), detached from ssh.
#
#   scripts/remote_run.sh HOST NAME COMMAND [ARGS...]   start; prints the launcher PID
#   scripts/remote_run.sh HOST NAME --each-class "C1 C2 ..." COMMAND [ARGS...]
#                                                       one job per class, in the given order:
#                                                       COMMAND [ARGS...] --classes C, each under
#                                                       its own gpu.sh and guard; a class that
#                                                       exits non-zero stops the chain
#   scripts/remote_run.sh HOST --status [NAME]          state of one or all jobs, GPU processes
#   scripts/remote_run.sh HOST --stop NAME              SIGTERM to the job's launcher group;
#                                                       the guard kills the job's session first
#   scripts/remote_run.sh HOST --logs NAME              copy the job and guard logs to
#                                                       outputs/logs/HOST-NAME.log, HOST-NAME.guard.log
#   scripts/remote_run.sh HOST --fetch PATH             copy finished results under outputs/PATH
#
# COMMAND runs from ~/final-project on HOST, e.g.
#   scripts/remote_run.sh nptu smoke scripts/run.sh dermadrift.distill \
#     --config configs/smoke_imagenette.args --out_dir outputs/smoke/nptu --gpu_memory_fraction 0.67
# Files on HOST, under ~/final-project/outputs/logs/: NAME.log (timestamped output of the
# command), NAME.guard.log (guard decisions), NAME.pid (launcher PID = its process group).
# --fetch copies a class folder only when it is finished (has `done`) and does not exist
# locally, never checkpoint.pt. Other files (run-*.json records, rewritten after every
# class) are copied when they do not exist locally or the remote copy is newer.
#
# Bring-up of a new host: scripts/remote_sync.sh HOST, then on HOST
#   cd ~/final-project && CUDA_VISIBLE_DEVICES= scripts/setup_env.sh && scripts/download_imagenette.sh
# DINOv3 is gated: HOST needs its own Hugging Face login (uv run hf auth login on HOST).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

if [ $# -lt 2 ]; then
  awk 'NR > 1 && !/^#/ { exit } NR > 1 { print }' "$0" >&2
  exit 2
fi
HOST=$1
shift
REMOTE_DIR=final-project

# remote SCRIPT_PREFIX: run the prefix (variable assignments) and the script on stdin on HOST.
remote() {
  {
    printf 'set -euo pipefail\nexport PATH=$HOME/.local/bin:$PATH\ncd %q\n' "$REMOTE_DIR"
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
  if kill -0 "$PID" 2>/dev/null && grep -qa guard_shared_gpu.py "/proc/$PID/cmdline" 2>/dev/null; then
    STATE=running
  fi
  echo "== $NAME: launcher $PID $STATE"
  tail -n 2 "outputs/logs/$NAME.guard.log" 2>/dev/null | sed 's/^/  guard: /' || true
  tail -n 2 "outputs/logs/$NAME.log" 2>/dev/null | sed 's/^/  log:   /' || true
done
echo "== GPU processes (pid, MiB, name)"
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
EOF
    ;;
  --stop)
    remote "$(printf 'NAME=%q' "$2")" <<'EOF'
PID=$(cat "outputs/logs/$NAME.pid")
# A finished launcher's PID can be reused: signal it only if it still runs our guard.
if ! kill -0 "$PID" 2>/dev/null || ! grep -qa guard_shared_gpu.py "/proc/$PID/cmdline" 2>/dev/null; then
  echo "$NAME is not running (launcher $PID)"
  exit 0
fi
# The launcher was started with setsid, so its PID is the process group of the queue,
# uv and guard processes; the guard kills the job's own session on SIGTERM.
kill -TERM -- "-$PID"
for _ in $(seq 30); do
  kill -0 "$PID" 2>/dev/null || break
  sleep 1
done
tail -n 2 "outputs/logs/$NAME.guard.log" 2>/dev/null || true
if kill -0 "$PID" 2>/dev/null; then
  echo "error: launcher $PID still alive after 30 s" >&2
  exit 1
fi
echo "stopped $NAME"
EOF
    ;;
  --logs)
    NAME=$2
    mkdir -p outputs/logs
    ssh -o BatchMode=yes "$HOST" cat "$REMOTE_DIR/outputs/logs/$NAME.log" >"outputs/logs/$HOST-$NAME.log"
    ssh -o BatchMode=yes "$HOST" cat "$REMOTE_DIR/outputs/logs/$NAME.guard.log" >"outputs/logs/$HOST-$NAME.guard.log"
    echo "copied outputs/logs/$HOST-$NAME.log and outputs/logs/$HOST-$NAME.guard.log"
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
    EACH_CLASS=""
    if [ "${1:-}" = --each-class ]; then
      EACH_CLASS=${2:-}
      shift 2 || true
      if [[ ! $EACH_CLASS =~ ^[0-9]+( [0-9]+)*$ ]]; then
        echo "error: --each-class needs class indices separated by spaces, e.g. \"4 2 1\"" >&2
        exit 2
      fi
      if [[ " $* " == *" --classes "* ]]; then
        echo "error: with --each-class, COMMAND must not set --classes itself" >&2
        exit 2
      fi
    fi
    if [[ ! $NAME =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || [ $# -eq 0 ]; then
      echo "error: usage: scripts/remote_run.sh HOST NAME [--each-class \"C ...\"] COMMAND [ARGS...]" >&2
      exit 2
    fi
    # The shared GPU allows our job only part of its memory (0.67 of 16 GB on nptu).
    if [[ " $* " == *" dermadrift.distill "* ]] && [[ " $* " != *" --gpu_memory_fraction"* ]]; then
      echo "error: dermadrift.distill on a shared GPU needs --gpu_memory_fraction (0.67 on nptu)" >&2
      exit 2
    fi
    remote "$(printf 'NAME=%q\nEACH_CLASS=%q\nCOMMAND=(' "$NAME" "$EACH_CLASS"; printf '%q ' "$@"; printf ')')" <<'EOF'
mkdir -p outputs/logs
PID_FILE=outputs/logs/$NAME.pid
if [ -e "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "error: $NAME is already running (launcher $(cat "$PID_FILE"))" >&2
  exit 1
fi
# setsid makes the launcher the leader of its own session and process group, so it
# survives the ssh disconnect and --stop can signal exactly this group.
# Without --each-class the loop runs once with no extra arguments. With it, every class is
# its own guarded job: the GPU lock is released between classes and a killed or failed
# class stops the chain, so the remaining classes never run unwatched or out of order.
setsid nohup bash -c '
  NAME=$1
  read -ra CLASSES <<<"$2"
  shift 2
  [ ${#CLASSES[@]} -gt 0 ] || CLASSES=("")
  for C in "${CLASSES[@]}"; do
    EXTRA=()
    if [ -n "$C" ]; then
      EXTRA=(--classes "$C")
      printf "%(%F %T)T [remote_run] class %s: queued\n" -1 "$C" >>"outputs/logs/$NAME.log"
    fi
    scripts/gpu.sh uv run python scripts/guard_shared_gpu.py --log "outputs/logs/$NAME.guard.log" -- "$@" "${EXTRA[@]}" 2>&1 |
      while IFS= read -r LINE; do printf "%(%F %T)T %s\n" -1 "$LINE"; done >>"outputs/logs/$NAME.log"
    CODE=${PIPESTATUS[0]}
    if [ "$CODE" -ne 0 ]; then
      printf "%(%F %T)T [remote_run] exit %s, chain stopped\n" -1 "$CODE" >>"outputs/logs/$NAME.log"
      exit "$CODE"
    fi
  done
  printf "%(%F %T)T [remote_run] all done\n" -1 >>"outputs/logs/$NAME.log"
' remote_run "$NAME" "$EACH_CLASS" "${COMMAND[@]}" </dev/null >/dev/null 2>&1 &
echo $! >"$PID_FILE"
sleep 1
echo "started $NAME on $(hostname): launcher PID $(cat "$PID_FILE")"
ps -o pid,pgid,sid,args --sid "$(cat "$PID_FILE")" || true
EOF
    ;;
esac
