#!/usr/bin/env bash
# Copy the DermaMNIST training images and data/dermamnist/classes.json from this machine
# to ~/final-project on HOST with rsync over ssh, then check the copy. Safe to re-run.
# Faster than downloading the npz from Zenodo again on HOST (about 24 minutes there).
# Only the training split is copied: distillation reads nothing else.
#
# Checks after the copy:
#   - an rsync dry run with --checksum finds no file that differs from the local copy
#   - the PNG count of every class folder on HOST equals counts.train in classes.json
#
# Run scripts/remote_sync.sh HOST first (it creates ~/final-project).
# Usage: scripts/remote_sync_dermamnist.sh HOST
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

if [ $# -ne 1 ]; then
  awk 'NR > 1 && !/^#/ { exit } NR > 1 { print }' "$0" >&2
  exit 2
fi
HOST=$1
REMOTE_DIR=final-project
PATHS=(data/dermamnist/train/ data/dermamnist/classes.json data/text/class_names.pt data/text/class_bank.pt data/text/descriptions.pt)

for LOCAL_PATH in "${PATHS[@]}"; do
  if [ ! -e "$LOCAL_PATH" ]; then
    echo "error: $LOCAL_PATH is missing; run scripts/prepare_dermamnist.sh and dermadrift.text_features first" >&2
    exit 1
  fi
done

# --relative keeps the paths as given; --delete only applies inside the train folder.
rsync -a --relative --delete --stats "${PATHS[@]}" "$HOST:$REMOTE_DIR/" |
  grep -E '^(Number of (regular )?files transferred|Total transferred file size)'

DIFFERENT=$(rsync -a --relative --delete --checksum --dry-run --itemize-changes \
  "${PATHS[@]}" "$HOST:$REMOTE_DIR/")
if [ -n "$DIFFERENT" ]; then
  echo "error: files on $HOST differ from the local copy:" >&2
  echo "$DIFFERENT" >&2
  exit 1
fi
echo "checksums: every file on $HOST matches the local copy"

EXPECTED=$(jq -r '.classes[] | "\(.folder) \(.counts.train)"' data/dermamnist/classes.json)
# The escaped \$ parts are expanded on HOST.
ACTUAL=$(ssh -o BatchMode=yes "$HOST" bash -s <<EOF
set -euo pipefail
cd $REMOTE_DIR/data/dermamnist/train
for DIR in */; do
  printf '%s %s\n' "\${DIR%/}" "\$(find "\$DIR" -maxdepth 1 -type f -name '*.png' | wc -l)"
done
EOF
)
if [ "$EXPECTED" != "$ACTUAL" ]; then
  echo "error: PNG counts on $HOST do not match classes.json" >&2
  diff <(echo "$EXPECTED") <(echo "$ACTUAL") >&2 || true
  exit 1
fi
echo "counts on $HOST (folder, PNGs) match counts.train in classes.json:"
echo "$ACTUAL" | sed 's/^/  /'
echo "sync OK: $HOST:~/$REMOTE_DIR/data/dermamnist"
