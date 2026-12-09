#!/bin/bash
set -u
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
BINDIR=${1:-$ROOT/bench-v16/bin}
export LD_LIBRARY_PATH=$BINDIR:/opt/rocm/core-10.1/lib:/opt/rocm/lib
M=/home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf
run() { # ub prompt reps
  "$BINDIR/llama-bench" -m $M -p $2 -n 0 -r $3 -ngl 999 -t 8 -b 4096 -ub $1 -fa on -o json 2>/dev/null \
  | python3 -c "
import json,sys
d=json.load(sys.stdin)
for r in d: print(f'   ub=$1 p{r[\"n_prompt\"]} {r[\"avg_ts\"]:.1f} +-{r[\"stddev_ts\"]:.1f}')
"
}
for P in 8192 16384 32768; do
  echo "== p$P cycle1"; run 1024 $P 2; run 1536 $P 2
  echo "== p$P cycle2"; run 1536 $P 2; run 1024 $P 2
done
