# Qwen4-35B-A3B on Strix Halo (gfx1151) — project report

Hardware: AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151, RDNA3.5, 40 CU, 64 KB
LDS/CU, 124 GiB LPDDR5X unified), ROCm 10.0.0, Linux 7.0.0.
Model: Qwen4-35B-A3B Q4_K_M GGUF (40 layers, 256 experts top-8, hidden 2048,
expert intermediate 512, GDN + sparse indexer + hyper-connections + PLE).

## Results (interleaved A/B vs pristine llama.cpp b12973)

| test | pristine | fork HEAD (2ad6718) | change |
| --- | --- | --- | --- |
| pp512 | 1004 | ~1160 | +15% |
| pp2048 | 1128 | ~1430 | +27% |
| pp8192 | 1088-1095 | 1311-1360 | +20-24% |
| pp16384 | 1004 | 1210-1260 | +20-25% |
| pp65536 | 642 | ~700 | +9% |
| tg128 (no spec) | 32-35 | 39-40 | +20% |
| tg128 + MTP n_max=2 (code) | - | 50-52 | - |
| quality gate 32 cases (f16 KV) | 31/32 | 31/32 | parity |
| quality gate with MTP | - | 30/32 | -1 case |

## Accepted changes (llama.cpp fork commits)
1. `4a53e79` single-launch transposed F32 concat for the Qwen4 recurrent conv.
2. `bddc5ca` vectorized top-8 MoE weighted reduction (-48% kernel time).
3. `fe13852` fused `GGML_OP_MOE_FFN_QWEN4` (routing + gate/up + SwiGLU + down +
   reduce; -14.5% routed-MoE GPU time).
4. `c65770b` experimental W4A16 expert path (default off).
5. `bdcc94c` fused GDN conv input concat + PLE im2col (-7.3% kernel time).
6. `cca47b8` fused HC post scatter (2.5k fewer dispatches, exact parity).
7. `5f8b8af` gfx1151 tall-skinny decode matvec (wide short-K + split-K): FP matvec
   7.24 -> 4.83 ms/token, decode +2.5-6.8%.
8. `f2b5967` HIP graphs default-off on gfx1151 (decode +0.5-2.6%, prefill neutral).
9. `664721b` fuse HC identity-combine with RMSNorm, tiled PLE transpose copy,
   float2 hc_pre (pp8192 +3.8-4.3%).
10. `2ad6718` 2-Q-subtile shared-K/V MMA FlashAttention for gfx1151 (FA kernel
    -19.4%, pp16384 +3.5-4.1%) + RDNA3.5 nsm fix.

## Documented negative results (all reverted, measured)
- W4A16 symmetric-int4 expert path: -5.4% speed, KL 0.300 (lossy re-quantisation).
- gate+up combined N=1024 projection: +1% for +11.25 GiB.
- MMQ J/tile sweeps, compact per-expert tile packing, wide row tiles (I=128):
  J=32 optimal; the kernel is WMMA-issue bound at ~28 TFLOP/s issued.
- MMVQ "expert batching": experts were already one launch per projection; -1.0/-1.1%.
- RMSNorm->Q8_1/bf16 fusion: no norm->quant chain exists in Qwen4Exp; only
  parity-breaking variants saved the conversion cost.
- rocWMMA FA, FORCE_MMQ, HIP_MMQ_MFMA=OFF, q8 KV: equal or slower.
- FA config tuning (7 variants, ncols/nbatch/threads): all neutral-to-worse; LDS
  33.8 KB floor at ncols=64 + 256 VGPR/thread blocks 2 blocks/CU.
- GDN prefill optimization: AR kernel is instruction-issue bound (2.05 TFLOPS, 16%
  of FP32 peak, 80 VGPR, 0 LDS); MMA chunked path is 1.3-1.5x slower per token at
  -ub 1024 (60% per-chunk element-wise/sync cost, 60.5 KB LDS -> 1 CTA/CU);
  vectorisation/launch-bounds/unroll all neutral. Only a >1-day parallel rewrite
  (C=32, V=16) remains, ceiling ~+1.7% pp.

## Why the original targets (prefill 2500 / decode 70) were not reached
Roofline and Amdahl analysis: non-GEMM work is ~50% of prefill wall time; the MoE
expert GEMMs run at ~32 rows/expert with Q4_K dequant, below the bandwidth ridge
point; GDN is instruction-bound; decode without speculation is limited by ~1.87
GB/token of quantized weights at ~187 GB/s plus ~4.4 ms/token dispatch gaps.
MTP is the only path to 70+ decode, but the model's forward is not batch-invariant
on this backend (30 GDN layers + MoE), so spec verification costs 1 quality case
(30/32 vs 31/32). MTP therefore stays opt-in.

## Reproduce
`scripts/setup.sh` (ROCm check, HIP build), `scripts/bench_matrix.sh` (baseline vs
fork matrix), `scripts/quality_mtp.sh [--mtp]` (32-case gate). All negative-result
details are in `docs-m2-progress.md`, deduplicated results in `results/`.

### Final verified numbers (2026-12-05, binary snapshots, after cooldown, interleaved)

HEAD 2ad6718 (the two later MoE fusion commits were reverted after discovering a
global ~20-27% regression; see the CORRECTION entry in docs-m2-progress.md).
Baseline and fork binaries measured back-to-back, 2 rounds, -r 2:

| test | pristine b12973 | fork 2ad6718 | change |
| --- | --- | --- | --- |
| pp8192 | 1090-1126 | 1321-1344 | +21-23% |
| pp16384 | 1009-1026 | 1215-1222 | +19-21% |
| tg128 (after 16k prefill) | 33.8-35.1 | 36.3-37.2 | +7-10% |

Dedicated short-prefill decode runs measure tg128 ~39-40 (+20%) and with MTP
n_max=2 ~50-52 on code prompts (MTP quality gate 30/32, opt-in).
Quality gate at this HEAD: 31/32 (f16 KV), parity with the pristine ROCm baseline.

Accepted kernel commits at HEAD: 4a53e79, bddc5ca, fe13852, c65770b, bdcc94c,
cca47b8, 5f8b8af, f2b5967, 664721b, 2ad6718. The reverted MoE-fusion experiments
are kept on branch experiments/moe-fusions.
