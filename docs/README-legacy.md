# qwen4-gfx1151-engine

Hardware-specialised inference experiments for **Qwen4-35B-A3B** on AMD
**Strix Halo** (Ryzen AI Max+ 395, Radeon 8060S, gfx1151, RDNA3.5, 124 GiB
unified memory, ROCm 10.0.0).

Goal: a reproducible, open kernel-level optimisation stack (and a custom
quantisation format) that beats the stock llama.cpp HIP backend on this box,
with quality gates against the same 32-case suite.

## Layout

```
hipfire/                    fork of warpfront/hipfire with Qwen4-35B-A3B arch
                            support (side branch; M0 feasibility study)
llama.cpp/                  main fork of llama.cpp b12973 with gfx1151 kernels
llama.cpp-baseline/         pristine b12973 worktree for correctness/parity
w4a16-moe/                  standalone W4A16 grouped-MoE microbenchmark
docs-*.md                   milestone notes and measurements
```

## Milestones

- **M0** – engine feasibility. hipfire was studied and extended for
  Qwen4-35B-A3B (arch mapping, config-driven profile, experimental FP8→HFQ
  conversion), then rejected as the main line: its optimised routes are
  Flash-Next-specific and A3B-class models fall into a slow lazy-JIT path
  (prefill ~566-690 tok/s, decode ~57). See `docs-m0-findings.md`.
- **M1** – kernel profile of llama.cpp HIP on Qwen4-35B-A3B Q4_K_M
  (rocprofv3, 8192-token prefill). See `docs-m1-llamacpp-profile.md`.
- **M2** – incremental kernel work (committed in the llama.cpp fork):
  - `4a53e79` single-launch transposed F32 concat for the Qwen4 recurrent
    conv (removed 496 `concat_non_cont<uint32>` launches).
  - `bddc5ca` vectorised top-8 MoE weighted reduction (-48% kernel time).
  - `fe13852` fused `GGML_OP_MOE_FFN_QWEN4`: one op per routed MoE layer
    (routing + gate/up + SwiGLU + down + weighted reduce), -14.5% routed-MoE
    GPU time, +3.6% pp8192 vs fallback, greedy parity.
  - W4A16 opt-in path (load-time Q4_K→symmetric-int4 repack + WMMA
    projection kernels) under development.
- **M3** – dedicated kernel tuning toward prefill > 2500 tok/s / decode > 70
  tok/s (see `docs-m1-llamacpp-profile.md` and the microbenchmark).
- **M4** – packaging: build scripts, benchmark harness, docs, license.

## Reproduce

```bash
# 1. build HIP backend
cd llama.cpp
cmake -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-hip --target llama-bench llama-cli llama-server -j 24
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:/opt/rocm/lib

# 2. benchmark
./build-hip/bin/llama-bench -m Qwen4-35B-A3B-Q4_K_M.gguf \
  -p 512,2048,8192,16384 -n 128 -r 2 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on

# 3. compare frozen path vs fallback
LLAMA_MOE_FFN_QWEN4=0 ./build-hip/bin/llama-bench ...

# 4. quality gate (needs llama-server on :18088)
python3 ../strix-halo-qwen4/quality/run_quality.py \
  --base http://127.0.0.1:18088/v1 --model qwen4-local --out reports/fork.json
```

## Results (interleaved runs, relative deltas are stable; absolute numbers
drift 5-8% with thermal state)

| stage | pp8192 (tok/s) | note |
| --- | --- | --- |
| pristine b12973 | ~1100 | baseline |
| + concat fusion | +1.6% | |
| + MoE reduction | +3.1% | |
| + fused MoE op | +3.6% vs fallback | cumulative +9.6% vs pristine |
| W4A16 path | in progress | prototype 9.9 vs 8.35 TFLOP/s |
## Status (2026-12-05)

Measured on the reference box (Ryzen AI Max+ 395 / Radeon 8060S, gfx1151,
ROCm 10.0.0, 124 GiB). Interleaved A/B against pristine llama.cpp b12973
(`-ngl 999 -t 8 -b 4096 -ub 1024 -fa on`; absolute numbers drift 5-8% with
thermals, relative deltas are stable).

| test | pristine | fork | change |
| --- | --- | --- | --- |
| pp512 | 1004 | ~1120 | +11% |
| pp2048 | 1128 | ~1300 | +15% |
| pp8192 | 1095 | 1270-1300 | +12-15% |
| pp16384 | 997 | 1110-1170 | +11-17% |
| pp65536 | 642 | 694 | +8% |
| tg128 (no spec) | 32-35 | 39-40 | +15-20% |
| tg128 + MTP n_max=2 (code) | - | 50-52 | - |

Quality gate (32 deterministic cases): **31/32** with the default path (parity
with the pristine ROCm baseline). With MTP: **29/32** systematically
(`tools/file_limit`, `tools/translate_zh` argument drift) because the model's
forward is not batch-invariant on this box (30 GDN layers + MoE amplify
reduction-order differences); MTP is therefore opt-in, not the default.

### Accepted kernel changes (llama.cpp fork commits)
- `4a53e79` single-launch transposed F32 concat for the Qwen4 recurrent conv
- `bddc5ca` vectorized top-8 MoE weighted reduction (-48% kernel time)
- `fe13852` fused `GGML_OP_MOE_FFN_QWEN4` (routing+gate/up+SwiGLU+down+reduce)
- `bdcc94c` fused GDN conv input concat + PLE im2col (-7.3% total kernel time)
- `cca47b8` fused HC post scatter (2.5k fewer dispatches, exact parity)
- `5f8b8af` gfx1151 tall-skinny decode matvec (wide short-K + split-K), FP matvec -33%
- `f2b5967` HIP graphs default-off on gfx1151 (decode +0.5-2.6%, prefill neutral)

### Negative results (documented, reverted, in docs/)
- W4A16 symmetric-int4 expert path: -5.4% speed, KL 0.30 (lossy requant)
- gate+up combined N=1024 projection: +1% for +11.25 GiB
- MMQ J/tile sweeps, compact tile packing, wide row tiles: J=32 optimal, others slower
- MMVQ expert "batching": experts were already batched; -1.0/-1.1%
- RMSNorm->Q8_1/bf16 fusion: no norm->quant chain exists; parity-breaking only
- rocWMMA FlashAttention, FORCE_MMQ, HIP_MMQ_MFMA=OFF, q8 KV: equal or slower

### Gaps to the original goals
- Prefill ~1280 vs target 1800: remaining costs are MoE/dense GEMM efficiency
  (bandwidth/issue bound at M=32 per expert), flash attention, GDN, HC. Each
  remaining parity-safe kernel is worth 1-3%.
- Decode 39-40 (no spec) / 50-52 (MTP) vs target 75: needs cross-op kernel fusion
  (one kernel for gate+up->SwiGLU->q8_1->down) or a quality-aware MTP policy.
- `scripts/setup.sh`, `scripts/bench_matrix.sh`, `scripts/quality_mtp.sh` reproduce
  all of the above.
### Final verification at HEAD 664721b (2026-12-05)

- Quality gate (default path, fork server, q8_0 KV, 128k ctx): **31/32 (96.9%)** —
  tools 12/12, json 7/8 (same case fails on the pristine ROCm baseline), code 8/8,
  needle 4/4. Report: `results-fork-quality.json`.
- MTP opt-in: 29/32 (2 tool cases drift systematically; batch-numerics, documented).
- Benchmarks (interleaved; absolute values drift with thermals):
  pp8192 1088 -> 1297 (+19.2%), pp16384 1004 -> 1170 (+16.4%), pp65536 642 -> 694
  (+8.2%), tg128 32.5 -> 35.3 after long prefill / 39-40 in dedicated decode runs
  (+20%), MTP decode 50-52 on code prompts.
- All accepted changes are in `llama.cpp/` commits up to `664721b`; every negative
  experiment (W4A16, gate+up merge, MMQ/J sweeps, MMVQ batching, RMSNorm fusion,
  FA tuning, rocWMMA/FORCE_MMQ/q8-KV) is documented in `docs-m2-progress.md` with
  measured numbers and the patch reverted.

### Remaining work toward the revised targets
- Prefill 1330-1342 vs >=1800: the remaining large blocks are MoE/dense quantized
  GEMM efficiency at ~32 rows/expert (bandwidth/issue bound), GDN (0.76 s), and the
  bf16/f32 conversions (0.83 s); each parity-safe kernel found so far is 1-4%.
  Structural options: cross-op MoE fusion (gate+up->SwiGLU->q8_1->down in one
  cooperative kernel), 2 Q sub-tiles FA redesign (FA is 8% at 8k, 17% at 16k),
  hipBLASLt tuning for the dense projections.
- Decode 39-40 / 50-52 MTP vs >=75: needs cross-op kernel fusion or a
  quality-aware MTP policy; MTP currently costs 2 quality cases.
### Latest accepted change (2026-12-05, commit 2ad6718)

gfx1151 MMA FlashAttention now uses two Q sub-tiles per block sharing one K/V
stream (`q_share` template param, RDNA3.5-only dispatch): FA kernel time -19.4% at
pp16384, pp16384 +3.5-4.1%, pp8192 +1.6-1.7%, decode unchanged. `FLASH_ATTN_EXT`
tests 4466/4466; f16-KV greedy parity token-identical (dlogprob=0); quality gate
31/32 with f16 KV (q8_0 KV has one known knife-edge tool-arg flip).

### Current best numbers (HEAD 2ad6718)

| test | pristine b12973 | fork | change |
| --- | --- | --- | --- |
| pp512 | 1004 | ~1160 | +15% |
| pp2048 | 1128 | ~1430 | +27% |
| pp8192 | 1095 | 1311-1320 | +20-21% |
| pp16384 | 1004 | 1210-1225 | +20-22% |
| pp65536 | 642 | ~700 | +9% |
| tg128 | 32-35 | 39-40 | +20% |
| tg128 + MTP n_max=2 (code) | - | 50-52 | - |
| quality gate (f16 KV) | 31/32 | 31/32 | parity |
### Final verified numbers (2026-12-05, binary snapshots, after cooldown, interleaved)

HEAD `2ad6718` (the two MoE fusion commits were reverted after discovering a global
~20-27% regression; see the CORRECTION entry in docs-m2-progress.md). Baseline and
fork binaries measured back-to-back, 2 rounds, -r 2:

| test | pristine b12973 | fork 2ad6718 | change |
| --- | --- | --- | --- |
| pp8192 | 1090-1126 | 1321-1344 | +21-23% |
| pp16384 | 1009-1026 | 1215-1222 | +19-21% |
| tg128 (after 16k prefill) | 33.8-35.1 | 36.3-37.2 | +7-10% |

Dedicated short-prefill decode runs measure tg128 ~39-40 (+20%) and with MTP
n_max=2 ~50-52 on code prompts (MTP quality gate 30/32, opt-in).
Quality gate at this HEAD: 31/32 (f16 KV), parity with the pristine ROCm baseline.

Accepted kernel commits at HEAD: `4a53e79`, `bddc5ca`, `fe13852`, `c65770b`,
`bdcc94c`, `cca47b8`, `5f8b8af`, `f2b5967`, `664721b`, `2ad6718`.
The reverted MoE-fusion experiments are kept on branch `experiments/moe-fusions`.
