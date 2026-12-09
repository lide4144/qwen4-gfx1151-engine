#!/bin/bash
# usage: ldsprof3.sh <tag> <bin_dir> <prompt> <ub> [extra env via ENVX]
set -u
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
TAG=$1; BINDIR=$2; P=${3:-8192}; UB=${4:-1024}
export LD_LIBRARY_PATH=$BINDIR:/opt/rocm/core-10.1/lib:/opt/rocm/lib
OUT=$ROOT/results/ldsprof-$TAG-$(date +%H%M%S); mkdir -p "$OUT"; cd "$OUT"
rocprofv3 --kernel-trace -f csv -d trace -- "$BINDIR/llama-bench" -m /home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  -p "$P" -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub "$UB" -fa on > bench.out 2> bench.err
python3 - "$OUT" "$TAG" "$UB" <<'PY'
import csv,collections,sys,glob
d=sys.argv[1]; tag=sys.argv[2]; ub=sys.argv[3]
fs=glob.glob(d+"/trace/*/*_kernel_trace.csv")+glob.glob(d+"/trace/*_kernel_trace.csv")
rows=list(csv.DictReader(open(fs[0])))
agg=collections.defaultdict(list)
for r in rows:
    agg[r["Kernel_Name"]].append((int(r["End_Timestamp"])-int(r["Start_Timestamp"]))/1e3)
tot=sum(sum(v) for v in agg.values())
print(f"== {tag} ub{ub}: kernel total {tot/2000:.1f} ms/pass")
for pref in ["moe_lds_down","moe_lds_pair","moe_lds_reduce","moe_lds_shared_init"]:
    s=0.0;c=0;ds=[]
    for n,v in agg.items():
        if pref in n:
            s+=sum(v); c+=len(v); ds.append(sum(v)/len(v))
    if c: print(f"  {pref:18s} {s/2000:8.1f} ms/pass  n={c:5d}  per-launch={[f'{x:.0f}us' for x in ds]}")
PY
