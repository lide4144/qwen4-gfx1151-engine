#!/bin/bash
# usage: bencharm.sh <tag> <bin_dir_prefix> [prompts] [reps]
set -u
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
TAG=$1; BINDIR=$2; P=${3:-8192}; R=${4:-3}
export LD_LIBRARY_PATH=$BINDIR:/opt/rocm/core-10.1/lib:/opt/rocm/lib
OUT=$ROOT/results/ldsdown-$TAG-$(date +%H%M%S); mkdir -p "$OUT"
"$BINDIR/llama-bench" -m /home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  -p "$P" -n 0 -r "$R" -ngl 999 -t 8 -b 4096 -ub 1024 -fa on -o json > "$OUT/b.json" 2>"$OUT/b.err"
python3 - "$OUT" "$TAG" <<'PY'
import json,sys,os
d=sys.argv[1]; tag=sys.argv[2]
try: rows=json.load(open(d+"/b.json"))
except Exception as e:
    print("FAIL",e,open(d+"/b.err").read()[-2000:]); sys.exit(1)
for r in rows:
    print(f"{tag}: p{r['n_prompt']} {r['avg_ts']:.1f} +-{r['stddev_ts']:.1f} tok/s")
PY
