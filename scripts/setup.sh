#!/usr/bin/env bash
# Reproducible setup for the Qwen4-35B-A3B gfx1151 llama.cpp fork.
# Target: AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S, gfx1151), ROCm 10.0.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROCM_ROOT="${ROCM_ROOT:-/opt/rocm}"
MODEL_DIR="${MODEL_DIR:-$HOME/Qwen4/models}"
MODEL="${MODEL:-$MODEL_DIR/Qwen4-35B-A3B-Q4_K_M.gguf}"
MTP="${MTP:-$MODEL_DIR/mtp/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf}"

echo "== ROCm =="
"$ROCM_ROOT/bin/hipcc" --version | head -2
ls "$ROCM_ROOT"/core-10.0/include/hip/hip_runtime.h >/dev/null || {
  echo "missing HIP dev headers; install amdrocm-core-dev10.0 + amdrocm-blas-dev10.0" >&2; exit 1; }

echo "== build HIP backend =="
cd "$ROOT/llama.cpp"
cmake -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build build-hip --target llama-bench llama-cli llama-server -j "$(nproc)"

echo "== models =="
[ -f "$MODEL" ] || echo "missing main model: $MODEL (expect Qwen4-35B-A3B Q4_K_M GGUF)"
[ -f "$MTP" ]   || echo "missing MTP head:  $MTP (unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf)"

echo "== smoke =="
export LD_LIBRARY_PATH="$ROCM_ROOT/core-10.0/lib:$ROCM_ROOT/lib"
if [ -f "$MODEL" ]; then
  ./build-hip/bin/llama-bench -m "$MODEL" -p 512 -n 32 -r 1 -ngl 999 -t 8 \
      -b 4096 -ub 1024 -fa on
fi

echo "done. Run scripts/bench_matrix.sh for the full matrix; MTP:"
echo "  llama-cli -m \"$MODEL\" -md \"$MTP\" --spec-type draft-mtp --spec-draft-n-max 2 ..."
