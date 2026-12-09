#!/usr/bin/env bash
# AR decode bench for a build snapshot dir. usage: ar_bench.sh <bindir> <tag>
set -euo pipefail
BIN="$1"; TAG="$2"
M="${MODEL:-$HOME/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf}"
export LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib:/opt/rocm/lib
export LD_LIBRARY_PATH="$BIN:$LD_LIBRARY_PATH"
"$BIN/llama-bench" -m "$M" -p 128 -n 128 -r 3 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on 2>/dev/null | tail -6
