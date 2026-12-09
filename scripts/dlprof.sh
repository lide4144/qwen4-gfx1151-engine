#!/bin/bash
# usage: dlprof.sh <tag> <prompt> <ub> [env...]
set -u
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
BINDIR=$ROOT/llama.cpp/build-hip/bin
TAG=$1; P=${2:-8192}; UB=${3:-1536}; shift 3
export LD_LIBRARY_PATH=$BINDIR:/opt/rocm/core-10.1/lib:/opt/rocm/lib
OUT=$ROOT/results/dlprof-$TAG-$(date +%H%M%S); mkdir -p "$OUT"; cd "$OUT"
env "$@" rocprofv3 --kernel-trace -f csv -d trace -- "$BINDIR/llama-bench" \
  -m /home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  -p "$P" -n 0 -r 1 -ngl 999 -t 8 -b 8192 -ub "$UB" -fa on > bench.out 2> bench.err
python3 - "$OUT" "$TAG" <<'PY'
import csv,collections,sys,glob
d=sys.argv[1]; tag=sys.argv[2]
fs=glob.glob(d+"/trace/*/*_kernel_trace.csv")+glob.glob(d+"/trace/*_kernel_trace.csv")
rows=list(csv.DictReader(open(fs[0])))
agg=collections.defaultdict(list)
for r in rows:
    agg[r["Kernel_Name"]].append((int(r["End_Timestamp"])-int(r["Start_Timestamp"]))/1e3)
tot=sum(sum(v) for v in agg.values())
print(f"== {tag}: kernel total {tot/1000:.1f} ms/pass")
print("top kernels by total:")
for n,v in sorted(agg.items(), key=lambda kv:-sum(kv[1]))[:12]:
    print(f"  {sum(v)/1000:8.1f} ms  n={len(v):5d}  avg={sum(v)/len(v):8.1f} us  {n[:80]}")
print("interesting:")
for n,v in sorted(agg.items()):
    if any(k in n for k in ("dense_lds","quantize_mmq","qwen4_attn_proj","mul_mat_q","mmq")):
        print(f"  {sum(v)/1000:8.1f} ms  n={len(v):5d}  avg={sum(v)/len(v):8.1f} us  min={min(v):.1f} max={max(v):.1f}  {n[:80]}")
PY
echo "$OUT"
