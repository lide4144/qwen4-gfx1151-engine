## i4r / A4xW4 MoE feasibility — round 2 (i4r-moe/, 2026-12-05)

Standalone A4(int4 activations) x W4(int4 i4r weights, H128 rotation + per-128
scales) grouped expert GEMM for Qwen4-35B-A3B shapes on gfx1151:

| kernel (T=8192) | v1 | v2 |
| --- | --- | --- |
| A4 quant + gather | 1.15 ms | 0.66-0.68 ms |
| gate+up GEMM | 7.10 ms (38.7 TF) | 5.5-6.7 ms (41-50 TF) |
| SwiGLU + rotate + A4 | 1.66 ms | 1.51-1.88 ms |
| down GEMM | 12.11 ms (11.4 TF) | **3.8-4.3 ms (32-36 TF)** |
| weighted reduce | 2.89 ms | 1.77-1.82 ms |
| **full block/layer** | 24.53 ms | **14.2-14.9 ms** |
| **40 layers / 8k pass** | 981 ms (1.73x) | **568-596 ms (2.9-3.0x)** |

Down GEMM fix: 4 waves per CTA sharing a 16 KB LDS copy of the whole-K weight tile
(4-wave CTA without LDS = 11.0 ms, with LDS = 4.2 ms); 17 variants swept, 64-col
tiles + 4 waves + full-K LDS optimal. Glue 5.7 -> 4.0 ms (missed the 3.0 target):
A4 gather deleted (token-indirection instead of a copy), inter-stage buffers now
fp16 (block exactness 1e-6 -> 2.1e-4, rel-L2 unchanged), scale search
restructured. Reduce is DRAM-bound now (256+64 MB at 181 GB/s); only fp32 atomics
would save more (rejected for determinism).

Real-weight accuracy (16 real experts, layers 0 and 20 dumped from our Q4_K_M
GGUF): full block rel-L2 0.2048 / 0.2301 (synthetic 0.2437), top-1 on a synthetic
softmax 74.3% / 70.6% (synthetic 66.3%). Real SwiGLU outputs are less heavy-tailed
than the Gaussian model. Against the shipped Q4_K weights this is ~2.3x the
current quantization noise; **real-model KLD/PPL is not measured yet - that is the
#1 risk before porting**.

Expected end-to-end at pp8192 (MoE 1.70 s of a 6.25 s pass): 6.25 -> 5.13 s = +22%
(~1350 -> ~1650 tok/s); at ub=1024 the block is weight-bandwidth bound (124 ms/pass
= 1.73x MoE, ~+12% end-to-end). Integration effort ~2-3 engineer-weeks: new
Q4_I4R GGUF type (pre-swizzled WMMA operand order + per-128 f16 scales + su/sv
sidecars), A4 quantize after the router sort, gate/up epilogue unrotate, down
input rotate fused, dispatch from moe_align/ids buffers; MMQ kept for decode
(16-row tiles waste 8-16x at M_e=1-8).
## i4r patch validation on Qwenox engine (2026-12-05) — viable

Generated from our Q4_K_M with `gguf_i4r_patch.py`: 16,609,932,928 B (15.469 GiB),
rel-L2 mean 0.09688. Loaded by Qwenox feat/qwen4-35b-a3b (commit 391e287) on
gfx1151; startup log confirms `hgn v2: 80 i4r experts, 160 sidecars`,
`moe prefill: hgn v2 i4r LUT WMMA`, `QWENOX_MOE_A4=3 W4A4 iu4 on`.

Speed (serve path, same session, n_cached=0, medians):
| test | no patch | patch | delta |
| --- | --- | --- | --- |
| pp8192 | 2796 | 3180 | +13.7% |
| pp16384 | 2784 | 3160 | +13.5% |
| pp65536 | 2605 | 2912 | +11.8% |
| decode python MTP | 57.1 | 67.2 | +17.8% |
| decode serial | 41.8 | 51.1 | +22.3% |
(old no-patch reference 2328/2138 was from a different thermal state; use same-session deltas.)

Quality (WikiText-2 test, 297,192 scored tokens, 2048 window / 512 stride):
| config | PPL | delta |
| --- | --- | --- |
| no patch | 6.80545 | - |
| patch MOE_A4=0 (W4 weights only) | 6.85270 | +0.69% |
| patch MOE_A4=3 (W4 + A4 activations) | 6.88666 | +1.19% |
KLD (patch vs no-patch, 8160 positions): A4=0 mean 0.0772 / top-1 89.2%;
A4=3 mean 0.1229 / top-1 86.5%. Coherent outputs on 3 fixed prompts, no repetition.

Recommendation: proceed with int4-WMMA on the Q4-sourced patch; before shipping try
MOE_A4=1/2 (most of the win is gate/up; A4=3 costs +0.50 pp PPL). Q8_K_XL source
(62.29 GB) is downloaded and an optional regeneration takes ~20 min.
