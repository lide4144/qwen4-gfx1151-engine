# Installation (multi-platform)

The engine is a **llama.cpp fork** (upstream b12973 + 42 patches). The
performance work is tuned for **AMD Strix Halo gfx1151 (RDNA3.5, ROCm)**, but the
built binary runs on any backend llama.cpp supports (CUDA, Vulkan, CPU, Metal).
Features that are gfx1151-gated degrade gracefully to upstream code paths.

| Platform | Backend | Status |
| --- | --- | --- |
| Linux + AMD Strix Halo (gfx1151) | ROCm 10.x | **reference target** (all v1.0-v2.6 results) |
| Linux + other AMD GPUs | ROCm | builds and runs; LDS/QSA kernels are gfx1151-gated |
| Linux + NVIDIA | CUDA | builds and runs; no tuned MoE/QSA path, use upstream expectations |
| Windows + AMD/NVIDIA | Vulkan (recommended) / HIP SDK | Vulkan verified for basic runs; HIP SDK untested |
| macOS (Apple Silicon) | Metal | builds and runs; no tuned kernels |
| Any x86-64 | CPU (AVX2/AVX512) | builds and runs; for correctness/small models only |

## 0. Requirements

- CMake >= 3.24, a C++17 compiler, Git.
- Model: `Qwen4-35B-A3B-Q4_K_M.gguf` (36 GB) plus its tokenizer in the same dir.
- RAM/VRAM: >= 48 GB recommended (the reference box has 124 GB unified memory).
  Prefill with `-b 16384` needs ~16-20 GB of working memory.
- Optional: MTP draft head `mtp-Qwen4-35B-A3B-Q8_0.gguf` for speculative decoding.

## 1. Clone + apply the fork patches

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 59b7165
git am /path/to/qwen4-gfx1151-engine/fork-patches/*.patch
```

## 2. Linux + AMD ROCm (reference: Strix Halo gfx1151)

```bash
# ROCm 10.x installed system-wide (tested with 10.1, HIP 7.16)
cmake -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --target llama-bench llama-cli llama-server -j $(nproc)
export LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib:/opt/rocm/lib   # adjust to your ROCm
./build-hip/bin/llama-bench -m /models/Qwen4-35B-A3B-Q4_K_M.gguf \
    -p 8192,16384,32768,65536 -n 0 -r 1 -ngl 999 -t 8 -b 16384 -ub 16384 -fa on
```

Notes:
- `-DAMDGPU_TARGETS=gfx1151` is the reference target; for other cards use your
  `rocminfo` gfx name (e.g. `gfx1100`).
- If the GPU is not supported by ROCm, use the Vulkan build instead (section 4).

## 3. Linux + NVIDIA CUDA

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j $(nproc)
./build/bin/llama-server -m /models/Qwen4-35B-A3B-Q4_K_M.gguf -ngl 999 -fa on \
    -c 131072 -b 4096 -ub 1024 --host 0.0.0.0 --port 8080
```

## 4. Windows (Vulkan, simplest) / Windows + HIP SDK

Vulkan (works on AMD and NVIDIA drivers):
```powershell
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-server -j
.\build\bin\Release\llama-server.exe -m C:\models\Qwen4-35B-A3B-Q4_K_M.gguf `
    -ngl 999 -fa on -c 131072 -b 4096 -ub 1024 --host 0.0.0.0 --port 8080
```
or use the prebuilt release zips from upstream llama.cpp and just point them at the
model (the fork patches only matter for the tuned kernels).

HIP SDK on Windows: install AMD HIP SDK matching your ROCm, then
`cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151` (community-supported;
not validated here).

## 5. macOS Apple Silicon (Metal)

```bash
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
./build/bin/llama-server -m ~/models/Qwen4-35B-A3B-Q4_K_M.gguf -ngl 999 -fa on \
    -c 32768 --host 127.0.0.1 --port 8080
```

## 6. CPU only

```bash
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
# 35B MoE on CPU is slow but useful for correctness checks
./build/bin/llama-server -m model.gguf -t $(nproc) -c 8192
```

## 7. Docker

```bash
docker compose -f deploy/docker/docker-compose.yml up -d
# or build manually
docker build -f deploy/docker/Dockerfile.vulkan -t qwen4-engine .
docker run --rm -it --device /dev/dri -v /models:/models -p 8080:8080 qwen4-engine
```
ROCm image (Linux host with `/dev/kfd` + `/dev/dri`): see
`deploy/docker/Dockerfile.rocm` and the notes in that file.

## 8. Verify the install

```bash
./build-hip/bin/llama-bench -m model.gguf -p 512 -n 32 -ngl 999 -fa on
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models | head
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `HIP error: invalid device function` | rebuild with your exact `-DAMDGPU_TARGETS` |
| prefill much slower than README | pass `-b 16384 -ub 16384` (MoE fused op needs wide batches) |
| OOM during prefill | drop to `-b 8192 -ub 4096`, or lower `-c` |
| `libamdhip64.so not found` | export `LD_LIBRARY_PATH` for your ROCm install |
| quality gate differs | run quality checks at `-ub 512` (ub16384 is throughput-only) |
