#!/bin/bash
# Counterbalanced A/B (ABBA x2) over pp prompts; medians printed at the end.
# usage: ab.sh <tag> <env-for-B> [prompts...]
set -u
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
BINDIR=$ROOT/llama.cpp/build-hip/bin
TAG=$1; ENVB=$2; shift 2
PROMPTS=${*:-"8192 16384 32768"}
export LD_LIBRARY_PATH=$BINDIR:/opt/rocm/core-10.1/lib:/opt/rocm/lib
MODEL=/home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf
OUT=$ROOT/results/ab-$TAG-$(date +%H%M%S); mkdir -p "$OUT"
run() {
  local lbl=$1 env=$2
  for p in $PROMPTS; do
    if [ -n "$env" ]; then
      j=$(env "$env" "$BINDIR/llama-bench" -m "$MODEL" -p "$p" -n 0 -r 3 -ngl 999 -t 8 -b 8192 -ub 1536 -fa on -o json 2>/dev/null)
    else
      j=$("$BINDIR/llama-bench" -m "$MODEL" -p "$p" -n 0 -r 3 -ngl 999 -t 8 -b 8192 -ub 1536 -fa on -o json 2>/dev/null)
    fi
    t=$(printf '%s' "$j" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("%.1f" % d[0]["avg_ts"])')
    echo "$lbl pp$p $t" | tee -a "$OUT/raw.txt"
  done
}
run A ""
run B "$ENVB"
run B "$ENVB"
run A ""
run A ""
run B "$ENVB"
run B "$ENVB"
run A ""
python3 - "$OUT" <<'PY'
import sys, collections
d = sys.argv[1]
vals = collections.defaultdict(list)
for line in open(d + "/raw.txt"):
    lbl, p, t = line.split()
    vals[(p, lbl)].append(float(t))
print("--- medians")
for p in dict.fromkeys(k[0] for k in vals):
    a = sorted(vals[(p, "A")]); b = sorted(vals[(p, "B")])
    ma = a[len(a)//2]; mb = b[len(b)//2]
    print("%s  A=%.1f  B=%.1f  delta=%+.1f (%+.2f%%)" % (p, ma, mb, mb - ma, 100.0 * (mb - ma) / ma))
PY
