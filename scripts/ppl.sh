#!/bin/bash
set -u
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
BINDIR=${1:-$ROOT/llama.cpp/build-hip/bin}
UB=${2:-1024}
export LD_LIBRARY_PATH=$BINDIR:/opt/rocm/core-10.1/lib:/opt/rocm/lib
for pair in "en /home/lide/qsa2b-data/wiki.test.raw" "zh /home/lide/qsa2b-data/zh.txt"; do
  set -- $pair
  "$BINDIR/llama-perplexity" -m /home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf -f "$2" \
     -c 16384 --chunks 8 -ngl 999 -t 8 -fa on -b 4096 -ub $UB 2>&1 | grep -E "Final estimate" | sed "s/^/   ub=$UB $1: /"
done
