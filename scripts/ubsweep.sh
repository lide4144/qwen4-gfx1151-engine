#!/bin/bash
set -u
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
BINDIR=${1:-$ROOT/bench-v16/bin}
export LD_LIBRARY_PATH=$BINDIR:/opt/rocm/core-10.1/lib:/opt/rocm/lib
OUT=$ROOT/results/ubsweep-$(date +%H%M%S); mkdir -p "$OUT"
for pass in 1 2; do
for ub in 1024 1536 2048 3072; do
  "$BINDIR/llama-bench" -m /home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf -p 8192 -n 0 -r 3 \
    -ngl 999 -t 8 -b 4096 -ub $ub -fa on -o json 2>/dev/null \
    | python3 -c "
import json,sys
d=json.load(sys.stdin)
for r in d: print(f'pass=$pass ub=$ub {r[\"avg_ts\"]:.1f} +-{r[\"stddev_ts\"]:.1f}')
"
done
done
