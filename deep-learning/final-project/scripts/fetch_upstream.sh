#!/usr/bin/env bash
# Clone the official drifting-distillation code at a pinned commit.
# Safe to re-run: an existing clone is only fetched and verified, never modified.
set -euo pipefail

URL=https://github.com/GeorgeCazenavette/drifting-distillation.git
COMMIT=9615f037562c2ea57cf163381d7103bd01a778a2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=$ROOT/src/drifting-distillation

if [ ! -d "$DEST/.git" ]; then
  git clone "$URL" "$DEST"
fi

if [ "$(git -C "$DEST" rev-parse HEAD)" != "$COMMIT" ]; then
  git -C "$DEST" fetch origin
  git -C "$DEST" checkout --detach "$COMMIT"
fi

if [ "$(git -C "$DEST" rev-parse HEAD)" != "$COMMIT" ]; then
  echo "error: $DEST is not at $COMMIT" >&2
  exit 1
fi
if [ -n "$(git -C "$DEST" status --porcelain)" ]; then
  echo "error: $DEST has local changes; upstream files must stay untouched" >&2
  git -C "$DEST" status --short >&2
  exit 1
fi
echo "upstream OK: $DEST at $COMMIT, working tree clean"
