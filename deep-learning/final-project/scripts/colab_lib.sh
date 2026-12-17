#!/usr/bin/env bash
# Shared helpers for the local Colab driver scripts. Source it, do not run it.
# Every Colab CLI call goes through cli() so that it is bounded by a timeout.
# shellcheck disable=SC2034  # the variables below are used by the scripts that source this

COLAB=${COLAB:-$HOME/.local/bin/colab}
# Project root on the VM; the same relative layout as the local project.
VM_ROOT=/content/final-project
# Scratch folder on the VM for uploaded chunks and outgoing tarballs.
VM_XFER=/content/xfer
CHUNK_BYTES=40M

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*"
}

# cli TIMEOUT_SECONDS ARGS...: one Colab CLI call with a timeout; stdin is closed.
cli() {
  local limit=$1
  shift
  timeout "$limit" "$COLAB" "$@" </dev/null
}

# vm_script SESSION TIMEOUT_SECONDS < script: run a bash script on the VM over ssh.
vm_script() {
  timeout "$2" "$COLAB" ssh -s "$1" -- bash
}

# vm SESSION TIMEOUT_SECONDS ARGS...: run one command (exact argv) on the VM.
vm() {
  local session=$1 limit=$2
  shift 2
  timeout "$limit" "$COLAB" ssh -s "$session" -- "$@" </dev/null
}

# retry ATTEMPTS COMMAND...: rerun a command until it succeeds, 15 s apart.
retry() {
  local attempts=$1 i
  shift
  for ((i = 1; i <= attempts; i++)); do
    if "$@"; then
      return 0
    fi
    log "attempt $i/$attempts failed: $*" >&2
    if ((i < attempts)); then
      sleep 15
    fi
  done
  return 1
}

# usage_line: the account balance and burn rate on one line.
usage_line() {
  cli 120 usage 2>&1 | tr '\n' ' '
}

# session_state SESSION [ENDPOINT]: prints `listed`, `absent` or `unknown`.
# `absent` only when `colab sessions` succeeded and printed a well-formed answer (session
# lines or the "no sessions" message) without SESSION; a failed or timed-out call, or an
# answer of any other form, is retried 3 times, 20 s apart, and then `unknown`: a network
# blip never reads as a lost session. With ENDPOINT (the VM name `colab sessions` shows
# after the session name) a line with that endpoint also counts, in case the local
# session store lost the name.
session_state() {
  local out i
  for ((i = 1; i <= 3; i++)); do
    if out=$(cli 120 sessions 2>&1) &&
      grep -qE '^\[[^]]+\] [^ ]+ \| Hardware: |No active sessions found on server' <<<"$out"; then
      if grep -qF "[$1] " <<<"$out" || { [ -n "${2:-}" ] && grep -qF " $2 | " <<<"$out"; }; then
        echo listed
      else
        echo absent
      fi
      return 0
    fi
    if ((i < 3)); then
      sleep 20
    fi
  done
  echo unknown
}

# upload_file SESSION LOCAL REMOTE: upload in 40 MB chunks, retry each chunk,
# reassemble on the VM and compare md5. The chunk folder is cleared first so that
# chunks of an earlier attempt are never concatenated in.
upload_file() {
  local session=$1 local_file=$2 remote=$3
  local name chunk_dir md5 remote_md5 chunk
  name=$(basename "$local_file")
  chunk_dir=$(mktemp -d)
  md5=$(md5sum "$local_file" | cut -d' ' -f1)
  split -b "$CHUNK_BYTES" -d -a 3 "$local_file" "$chunk_dir/$name.part"
  vm "$session" 120 rm -rf "$VM_XFER/$name.d"
  vm "$session" 120 mkdir -p "$VM_XFER/$name.d" "$(dirname "$remote")"
  for chunk in "$chunk_dir"/*; do
    retry 4 cli 600 upload -s "$session" "$chunk" "$VM_XFER/$name.d/$(basename "$chunk")" >/dev/null || {
      rm -rf "$chunk_dir"
      return 1
    }
  done
  rm -rf "$chunk_dir"
  remote_md5=$(printf 'cat %q/*.part* > %q && rm -rf %q && md5sum %q | cut -d" " -f1\n' \
    "$VM_XFER/$name.d" "$remote" "$VM_XFER/$name.d" "$remote" | vm_script "$session" 600)
  if [ "$remote_md5" != "$md5" ]; then
    log "md5 mismatch for $name: local $md5, VM '$remote_md5'"
    return 1
  fi
  log "uploaded $name ($(du -h "$local_file" | cut -f1), md5 $md5)"
}
