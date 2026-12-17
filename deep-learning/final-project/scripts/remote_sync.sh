#!/usr/bin/env bash
# Copy the code needed to run (scripts/, src/dermadrift/, configs/, docs/, pyproject.toml,
# uv.lock, .gitignore) to ~/final-project on HOST with rsync over ssh. Safe to re-run.
# Only those paths are touched: remote data/, outputs/, .venv/ and src/drifting-distillation/
# are never deleted. .env is never copied.
#
# dermadrift.distill records the git commit, diff and untracked files of the project, so
# the remote copy is kept as its own git repository: every sync that changes the code
# commits a snapshot whose message names the local commit it came from. The run records
# on HOST then point at that snapshot (git -C ~/final-project show <repo_commit>).
#
# Then build the environment on HOST once: ssh HOST 'cd ~/final-project && scripts/setup_env.sh'
# (scripts/remote_run.sh documents the full bring-up).
# Usage: scripts/remote_sync.sh HOST
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

if [ $# -ne 1 ]; then
  awk 'NR > 1 && !/^#/ { exit } NR > 1 { print }' "$0" >&2
  exit 2
fi
HOST=$1
REMOTE_DIR=final-project

if ! ssh -o BatchMode=yes "$HOST" command -v rsync >/dev/null; then
  echo "error: rsync is not installed on $HOST" >&2
  exit 1
fi
ssh -o BatchMode=yes "$HOST" mkdir -p "$REMOTE_DIR"

# --relative keeps the paths as given; --delete only applies inside the listed directories.
rsync -a --relative --delete --itemize-changes \
  --exclude=__pycache__ --exclude='*.pyc' --exclude=.ruff_cache \
  scripts/ src/dermadrift/ configs/ docs/ pyproject.toml uv.lock .gitignore \
  "$HOST:$REMOTE_DIR/"

LOCAL_HEAD=$(git rev-parse HEAD)
LOCAL_CHANGES=$(git status --porcelain -- . | wc -l)
MESSAGE="snapshot of $LOCAL_HEAD plus $LOCAL_CHANGES uncommitted local paths, synced from $(hostname) at $(date '+%F %T %z')"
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
  git -c user.name=remote_sync -c user.email=remote_sync@localhost commit -q -m "$MESSAGE"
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
