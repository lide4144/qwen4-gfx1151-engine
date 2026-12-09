# llama.cpp fork patches

42 patches, applied in order on top of upstream **llama.cpp b12973 (commit 59b7165)**.
They implement the Qwen4-35B-A3B / gfx1151 optimizations documented in `../docs/STATUS.md`.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 59b7165
git am ../fork-patches/*.patch
cmake -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --target llama-bench llama-cli llama-server -j
```

Recommended prefill run (see README):

```bash
LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib:/opt/rocm/lib \
  ./build-hip/bin/llama-bench -m Qwen4-35B-A3B-Q4_K_M.gguf \
  -p 8192,16384,32768,65536 -n 0 -r 1 -ngl 999 -t 8 -b 16384 -ub 16384 -fa on
```

Defaults: the fork enables on gfx1151 the LDS-decoding MoE, QSA sparse attention
(from 2048 context, in-kernel WMMA kernel), fused attention projection, fused GDN
projection+conv, HC Q8_0/fused decode chain and the MTP draft shortlist. Each has
an env kill switch, listed in `docs/STATUS.md`.
