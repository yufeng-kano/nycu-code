#!/usr/bin/env bash
# Copy the code and the data that experiment 6 needs to ~/final-project on the NVIDIA GB10
# host (default gb10c) with tar over ssh (the host has no rsync), then check the copy.
# Safe to re-run. Refuses to run while a job started by scripts/gb10_run.sh is alive there,
# because `uv run` re-syncs the environment when the lock file changes.
#
# Code: scripts/, src/dermadrift/, configs/, docs/, .gitignore. These folders are replaced
# on the host. The host is aarch64 with a CUDA 13 driver, so its environments come from
# envs/gb10/: envs/gb10/main/{pyproject.toml,uv.lock} become pyproject.toml and uv.lock of
# ~/final-project, envs/gb10/eg2/{pyproject.toml,uv.lock} become envs/eg2/{pyproject.toml,uv.lock}.
# scripts/run.sh and scripts/run_eg2.sh then work there unchanged.
# dermadrift.distill records the git commit and diff of the project, so the host copy is its
# own git repository, as in scripts/remote_sync.sh: every sync that changes the code commits
# a snapshot whose message names the local commit it came from.
#
# Data: data/dermamnist/train/, data/dermamnist/classes.json, data/text/descriptions_eg2.pt,
# data/text/descriptions.pt. Sent only when the sha256 manifest of these paths on the host
# differs from the local one; after a transfer the manifests must be identical (same file
# list, same hashes). .env and tokens are never copied.
#
# Bring-up after the first sync: scripts/gb10_run.sh setup scripts/gb10_setup.sh
# Usage: scripts/gb10_sync.sh [HOST]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

HOST=${1:-gb10c}
REMOTE_DIR=final-project
CODE_PATHS=(scripts src/dermadrift configs docs .gitignore)
ENV_FILES=(envs/gb10/main/pyproject.toml envs/gb10/main/uv.lock envs/gb10/eg2/pyproject.toml envs/gb10/eg2/uv.lock)
DATA_PATHS=(data/dermamnist/train data/dermamnist/classes.json data/text/descriptions_eg2.pt data/text/descriptions.pt)

for LOCAL_PATH in "${DATA_PATHS[@]}" "${ENV_FILES[@]}"; do
  if [ ! -e "$LOCAL_PATH" ]; then
    echo "error: $LOCAL_PATH is missing" >&2
    exit 1
  fi
done

# A job started by gb10_run.sh has a live PID file whose process runs the gb10_run launcher.
ssh -o BatchMode=yes "$HOST" bash -s <<EOF
set -euo pipefail
mkdir -p $REMOTE_DIR
cd $REMOTE_DIR
for PID_FILE in outputs/logs/*.pid; do
  [ -e "\$PID_FILE" ] || continue
  PID=\$(cat "\$PID_FILE")
  if kill -0 "\$PID" 2>/dev/null && grep -qa gb10_run "/proc/\$PID/cmdline" 2>/dev/null; then
    echo "error: \$(basename "\$PID_FILE" .pid) is running on $HOST (launcher \$PID); sync after it ends" >&2
    exit 1
  fi
done
EOF

# Code: the listed folders are replaced; data/, outputs/, .venv/, envs/eg2/.venv and
# src/drifting-distillation/ on the host are never touched.
tar -cf - --exclude=__pycache__ --exclude='*.pyc' --exclude=.ruff_cache "${CODE_PATHS[@]}" |
  ssh -o BatchMode=yes "$HOST" "cd $REMOTE_DIR && rm -rf scripts src/dermadrift configs docs && tar -xf -"
tar -cf - --transform 's,^envs/gb10/main/,,' --transform 's,^envs/gb10/eg2/,envs/eg2/,' "${ENV_FILES[@]}" |
  ssh -o BatchMode=yes "$HOST" "cd $REMOTE_DIR && mkdir -p envs/eg2 && tar -xf -"
echo "code copied to $HOST:~/$REMOTE_DIR (environment files from envs/gb10/)"

# Data: compare sha256 manifests (path and hash of every file, sorted by path).
manifest_command="find ${DATA_PATHS[*]} -type f -print0 2>/dev/null | LC_ALL=C sort -z | xargs -0 -r sha256sum"
LOCAL_MANIFEST=$(bash -c "$manifest_command")
remote_manifest() {
  ssh -o BatchMode=yes "$HOST" "cd $REMOTE_DIR && $manifest_command" || true
}
if [ "$(remote_manifest)" = "$LOCAL_MANIFEST" ]; then
  echo "data: already identical on $HOST, nothing sent"
else
  echo "data: sending ${DATA_PATHS[*]}"
  tar -cf - "${DATA_PATHS[@]}" |
    ssh -o BatchMode=yes "$HOST" "cd $REMOTE_DIR && rm -rf data/dermamnist/train && tar -xf -"
  if [ "$(remote_manifest)" != "$LOCAL_MANIFEST" ]; then
    echo "error: data on $HOST differs from the local copy after the transfer:" >&2
    diff <(echo "$LOCAL_MANIFEST") <(remote_manifest) | head -20 >&2 || true
    exit 1
  fi
fi
echo "data checksums: $(echo "$LOCAL_MANIFEST" | wc -l) files on $HOST match the local sha256 manifest"

LOCAL_HEAD=$(git rev-parse HEAD)
LOCAL_CHANGES=$(git status --porcelain -- . | wc -l)
MESSAGE="snapshot of $LOCAL_HEAD plus $LOCAL_CHANGES uncommitted local paths, environment from envs/gb10, synced from $(hostname) at $(date '+%F %T %z')"
{
  printf 'cd %q\nMESSAGE=%q\n' "$REMOTE_DIR" "$MESSAGE"
  cat <<'EOF'
set -euo pipefail
if [ ! -d .git ]; then
  git init -q
fi
# Runtime files that the project .gitignore leaves to the global ignore file.
printf '%s\n' __pycache__/ '*.pyc' .ruff_cache/ .venv/ >.git/info/exclude
git add -A
if ! git diff --cached --quiet; then
  git -c user.name=gb10_sync -c user.email=gb10_sync@localhost commit -q -m "$MESSAGE"
fi
echo "remote snapshot: $(git rev-parse HEAD) $(git log -1 --format=%s)"
if [ -n "$(git status --porcelain)" ]; then
  echo "error: $PWD has files outside the snapshot:" >&2
  git status --short >&2
  exit 1
fi
EOF
} | ssh -o BatchMode=yes "$HOST" bash -s
echo "sync OK: $HOST:~/$REMOTE_DIR"
