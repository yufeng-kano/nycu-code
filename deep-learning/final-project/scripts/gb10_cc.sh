#!/usr/bin/env bash
# C compiler for Triton on the GB10 host, which has no gcc, clang or libc headers (no sudo):
# `zig cc` from the ziglang wheel on PyPI (run from the uv cache), which brings its own libc
# headers. Triton compiles small CUDA launcher modules with $CC; scripts/gb10_run.sh sets
# CC to this script, and the zig caches go to data/zig-cache (data/ is git-ignored).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export ZIG_GLOBAL_CACHE_DIR=${ZIG_GLOBAL_CACHE_DIR:-$ROOT/data/zig-cache}
export ZIG_LOCAL_CACHE_DIR=${ZIG_LOCAL_CACHE_DIR:-$ROOT/data/zig-cache}
exec "$HOME/.local/bin/uvx" --from ziglang==0.17.1 python -m ziglang cc "$@"
