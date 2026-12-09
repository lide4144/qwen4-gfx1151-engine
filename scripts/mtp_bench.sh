#!/usr/bin/env bash
# MTP decode bench: <bindir> <tag> <n_max> <port> <out.json>
set -euo pipefail
BIN="$1"; TAG="$2"; NMAX="$3"; PORT="$4"; OUT="$5"
M="${MODEL:-$HOME/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf}"
D="${MTP:-$HOME/Qwen4/models/mtp/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf}"
export LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib:/opt/rocm/lib
export LD_LIBRARY_PATH="$BIN:$LD_LIBRARY_PATH"
"$BIN/llama-server" -m "$M" -md "$D" --spec-type draft-mtp --spec-draft-n-max "$NMAX" \
  -ngl 999 -ngld 99 -t 8 -c 16384 -fa on -fit off --host 127.0.0.1 --port "$PORT" --alias qwen4-local \
  > "/tmp/mtp-${TAG}-n${NMAX}-${PORT}.log" 2>&1 &
SRV=$!
trap "kill $SRV 2>/dev/null || true" EXIT
for _ in $(seq 1 60); do sleep 2; code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "http://127.0.0.1:$PORT/health" || true); [ "$code" = "200" ] && break; done
python3 /tmp/decode_bench.py --base "http://127.0.0.1:$PORT/v1" --model qwen4-local \
  --prompt code_list --prompt en_prose --tokens 192 --reps 3 --label "$TAG-n$NMAX" --out "$OUT"
