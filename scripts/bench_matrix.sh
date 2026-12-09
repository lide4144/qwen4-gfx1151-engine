#!/usr/bin/env bash
# Reproducible benchmark matrix for the Qwen4 gfx1151 fork.
# Usage: bench_matrix.sh [MODEL] [OUTDIR]
set -euo pipefail
MODEL="${1:-/home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf}"
OUT="${2:-results/bench-$(date +%Y%m%d-%H%M)}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$OUT"
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:/opt/rocm/lib

bench() { # name binary
  local name="$1" bin="$2"
  echo "== $name ($bin)"
  "$bin" -m "$MODEL" -p 512,2048,8192,16384,65536 -n 128 -r 2 \
      -ngl 999 -t 8 -b 4096 -ub 1024 -fa on -o json > "$OUT/$name.json" 2>"$OUT/$name.err" || true
  python3 - "$OUT/$name.json" <<'PY'
import json,sys
try: d=json.load(open(sys.argv[1]))
except Exception: sys.exit(0)
for r in d: print(f"  {r['n_prompt']:>6}/{r['n_gen']:<4} {r['avg_ts']:8.2f} tok/s")
PY
}

bench baseline "$ROOT/llama.cpp-baseline/build-hip/bin/llama-bench"
bench fork     "$ROOT/llama.cpp/build-hip/bin/llama-bench"
bench fork-fallback "$ROOT/llama.cpp/build-hip/bin/llama-bench"   # with env below
echo "results in $OUT"
