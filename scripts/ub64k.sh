#!/bin/bash
set -u
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
BINDIR=$ROOT/llama.cpp/build-hip/bin
export LD_LIBRARY_PATH=$BINDIR:/opt/rocm/core-10.1/lib:/opt/rocm/lib
M=/home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf
run() { "$BINDIR/llama-bench" -m $M -p 65536 -n 0 -r 2 -ngl 999 -t 8 -b 4096 -ub $1 -fa on -o json 2>/dev/null | python3 -c "
import json,sys
for r in json.load(sys.stdin): print(f'ub=$1 p65536 {r[\"avg_ts\"]:.1f} +-{r[\"stddev_ts\"]:.1f}')"; }
run 1024; run 1536; run 1536; run 1024
