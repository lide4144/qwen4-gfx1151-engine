#!/bin/bash
# usage: moe_arm.sh <tag> ; env: JUP JLOW BIN
set -e
ROOT=/home/lide/Projects/qwen4-gfx1151-engine
LCP=$ROOT/llama.cpp
BIN=${BIN:-$LCP/build-hip/bin}
OUT=$ROOT/results/arm-$1
rm -rf "$OUT"; mkdir -p "$OUT"
export LD_LIBRARY_PATH=$BIN:/opt/rocm/core-10.0/lib:/opt/rocm/lib
export GGML_CUDA_QWEN4_MOE_J_UP=${JUP:-0}
export GGML_CUDA_QWEN4_MOE_J_DOWN=${JLOW:-0}
cd "$OUT"
rocprofv3 --kernel-trace -f csv -d trace -- "$BIN/llama-bench" -m /home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf -p 8192 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on > bench.out 2> bench.err
python3 - "$OUT" <<"PY"
import csv,collections,sys,glob
d=sys.argv[1]
f=glob.glob(d+"/trace/*/*_kernel_trace.csv")+glob.glob(d+"/trace/*_kernel_trace.csv")
rows=list(csv.DictReader(open(f[0])))
agg=collections.defaultdict(lambda:[0,0.0])
for r in rows:
    n=r["Kernel_Name"]; t=(int(r["End_Timestamp"])-int(r["Start_Timestamp"]))/1e3
    a=agg[n]; a[0]+=1; a[1]+=t
tot=sum(v[1] for v in agg.values())
def sel(pref): return sum(v[1] for n,v in agg.items() if n.startswith(pref))
gu=sel("void mul_mat_q<(ggml_type)12, 32,") + sel("void mul_mat_q<(ggml_type)12, 16,")
dn=sel("void mul_mat_q<(ggml_type)14, 32,") + sel("void mul_mat_q<(ggml_type)14, 16,")
moecore=gu+dn
print(f"{d}: total {tot/1000:.1f}ms  gateup {gu/1000:.1f}  down {dn/1000:.1f}  sum {moecore/1000:.1f}")
for n,(c,t) in sorted(agg.items(),key=lambda kv:-kv[1][1]):
    if "mul_mat_q" in n and ("12," in n or "14," in n):
        print(f"   {t/1000:8.1f}ms n={c:5d} {n[:60]}")
PY
