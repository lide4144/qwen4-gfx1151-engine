#!/usr/bin/env bash
# Unified launcher for the Qwen4-35B-A3B engine.
#   scripts/serve.sh                     # agent/chat preset on :8080
#   scripts/serve.sh --profile long      # 256K context (more RAM)
#   scripts/serve.sh --profile lowmem    # 8K prefill ubatch, smaller KV
#   scripts/serve.sh --dashboard         # serve + start the web dashboard (:8090)
#   scripts/serve.sh --bench             # run llama-bench instead of the server
# Env overrides: MODEL=, MTP_MODEL=, PORT=, HOST=, BIN=, LLAMA_EXTRA_ARGS=
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf}"
MTP_MODEL="${MTP_MODEL:-/home/lide/Qwen4/models/mtp/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
DASH_PORT="${DASH_PORT:-8090}"
ALIAS="${ALIAS:-qwen4-local}"
API_KEY="${API_KEY:-}"
PROFILE="${PROFILE:-agent}"
BIN="${BIN:-$ROOT/build-hip/bin}"
DASHBOARD=0
BENCH=0
MTP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --host) HOST="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --dashboard) DASHBOARD=1; shift;;
    --bench) BENCH=1; shift;;
    --mtp) MTP=1; shift;;
    -h|--help) sed -n '2,12p' "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

if [[ ! -f "$MODEL" ]]; then
  echo "model not found: $MODEL (set MODEL=/path/to.gguf)" >&2; exit 1
fi
if [[ -x "$BIN/llama-server" ]]; then SERVER="$BIN/llama-server"; \
elif command -v llama-server >/dev/null; then SERVER="$(command -v llama-server)"; \
else echo "llama-server not found; build the fork or set BIN=/path/to/build/bin" >&2; exit 1; fi
BENCH_BIN="$(dirname "$SERVER")/llama-bench"
[[ -x "$BENCH_BIN" ]] || BENCH_BIN="$(command -v llama-bench || true)"

COMMON=(-m "$MODEL" -ngl 999 -fa on --jinja -t "$(nproc)" --host "$HOST" --port "$PORT" --alias "$ALIAS")
[[ -n "$API_KEY" ]] && COMMON+=(--api-key "$API_KEY")
case "$PROFILE" in
  agent)  DEF_CTX=131072; B=16384; UB=16384; KV=f16;;
  long)   DEF_CTX=262144; B=8192;  UB=4096;  KV=f16;;
  lowmem) DEF_CTX=65536;  B=8192;  UB=4096;  KV=q8_0;;
  tiny)   DEF_CTX=16384;  B=2048;  UB=512;   KV=q8_0;;
  *) echo "unknown profile: $PROFILE (agent|long|lowmem|tiny)" >&2; exit 2;;
esac
CTX="${CTX:-$DEF_CTX}"

if [[ $BENCH -eq 1 ]]; then
  [[ -x "$BENCH_BIN" ]] || { echo "llama-bench not found" >&2; exit 1; }
  exec "$BENCH_BIN" -m "$MODEL" -p 8192,32768,65536 -n 0 -r 1 -ngl 999 -fa on \
       -t "$(nproc)" -b "$B" -ub "$UB"
fi

ARGS=("${COMMON[@]}" -c "$CTX" -b "$B" -ub "$UB" -ctk "$KV" -ctv "$KV")
[[ -n "${LLAMA_EXTRA_ARGS:-}" ]] && ARGS+=(${LLAMA_EXTRA_ARGS})
if [[ $MTP -eq 1 ]]; then
  [[ -f "$MTP_MODEL" ]] && ARGS+=(--speculative --mtp-model "$MTP_MODEL" --speculative-n-max 2)
fi

if [[ $DASHBOARD -eq 1 ]]; then
  echo "starting dashboard on :$DASH_PORT (upstream http://$HOST:$PORT)" >&2
  LLAMA_URL="http://$HOST:$PORT" DASH_PORT="$DASH_PORT" \
    nohup python3 "$ROOT/scripts/dashboard.py" >/tmp/qwen4-dashboard.log 2>&1 &
  echo "dashboard pid $! (log /tmp/qwen4-dashboard.log)" >&2
fi
exec "$SERVER" "${ARGS[@]}"
