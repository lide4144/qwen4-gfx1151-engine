#!/usr/bin/env bash
# Run the 32-case quality gate against the fork llama-server with optional MTP.
# Usage: quality_mtp.sh [--mtp] [PORT]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${MODEL:-$HOME/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf}"
MTP="${MTP:-$HOME/Qwen4/models/mtp/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf}"
QUALITY="${QUALITY:-$HOME/Projects/strix-halo-qwen4/quality/run_quality.py}"
PORT="${PORT:-18088}"
USE_MTP=0
[ "${1:-}" = "--mtp" ] && USE_MTP=1
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:/opt/rocm/lib

EXTRA=()
[ "$USE_MTP" = 1 ] && EXTRA=(-md "$MTP" --spec-type draft-mtp --spec-draft-n-max 2)

"$ROOT/llama.cpp/build-hip/bin/llama-server" -m "$MODEL" -ngl 999 -t 8 -c 131072 \
  --cache-type-k q8_0 --cache-type-v q8_0 -fa on --host 127.0.0.1 --port "$PORT" \
  --alias qwen4-local "${EXTRA[@]}" > "/tmp/fork-server-${PORT}.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for _ in $(seq 1 60); do sleep 5; code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 "http://127.0.0.1:$PORT/health" || true); [ "$code" = "200" ] && break; done
OUT="$ROOT/results-fork-quality$([ "$USE_MTP" = 1 ] && echo -mtp || true).json"
python3 "$QUALITY" --base "http://127.0.0.1:$PORT/v1" --model qwen4-local --out "$OUT" --timeout 600
echo "report: $OUT"
