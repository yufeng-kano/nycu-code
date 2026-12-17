#!/usr/bin/env bash
# Download DermaMNIST (224 px) into data/dermamnist/raw, convert it to
# data/dermamnist/{train,val,test}/<label>_<short_name>/, then check the counts.
# Safe to rerun: the download and existing PNGs are reused.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
scripts/run.sh dermadrift.dermamnist prepare
scripts/run.sh dermadrift.dermamnist check
