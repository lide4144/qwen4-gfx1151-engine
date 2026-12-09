# A4 x W4 int4-WMMA MoE on gfx1151 — feasibility verdict (v2, after the down-GEMM fix)

Measured on `lide-ROG-Flow-Z13-GZ302EA`, Radeon 8060S / gfx1151 (40 CU, wave32, 64 KB LDS),
ROCm 10.0.0, hipcc 7.15 (`clang 23`), 2026-12-05. All timings are best-of-5 per kernel
(1 layer per launch) on an otherwise idle GPU. Nothing below is modelled unless it says so.

**v2 headline: the full routed MoE block is 14.2-14.9 ms/layer at T=8192 (was 24.5 ms) =
568-596 ms per 40-layer pass vs 1700 ms for the current Q4_K MMQ path = 2.9-3.0x.**
The down GEMM — v1's weak spot at 11.4 TFLOP/s — is now 3.9 ms at **36 TFLOP/s** (3.1x), and
real trained experts quantize *better* than the synthetic Gaussian stand-in (block rel-L2
0.205-0.230 vs 0.244).

## 1. Verdict

* **Compute is no longer the problem.** Gate+up 5.5-6.7 ms (41-50 TFLOP/s), down 3.8-4.3 ms
  (32-36 TFLOP/s) against a 94.6 TOPS i4 ceiling. Both GEMMs are now within 2-2.5x of the
  instruction peak, and the *probe* kernels (loads deleted) show the pure int4 chain plus
  the FMA fold runs at 47-63 TFLOP/s — i.e. the remaining gap is the activation/weight load
  path, not arithmetic.
* **Prefill win.** MoE 981 -> ~580 ms per pass (2.9x). With the MoE at ~27 % of the 6.25 s
  pp8192 kernel time this is **~1.22x end-to-end** (6.25 s -> 5.13 s). The MoE stops being
  the dominant term; further MoE work has low end-to-end leverage.
* **Accuracy cost, measured on real weights.** vs the fp32 dequant of the shipped Q4_K
  experts: full-block rel-L2 **0.205 (layer 0) / 0.230 (layer 20)**, max abs 0.31-0.52,
  synthetic-softmax top-1 **74.3 % / 70.6 %**. The synthetic Gaussian case (0.244 / 66 %)
  was pessimistic: real `h = silu(g)*u` is *less* heavy-tailed than Gaussian-noise `h`.
  Relative to the *true* fp32 weights this is ~0.23 (Q4_K itself is ~0.10), i.e. **~2.3x the
  quantization noise of the current path**, concentrated in the A4 of the down input
  (0.208-0.222); the weight side (0.101) is unchanged and matches Qwenox's 0.097.
* **Glue is the one stage that got relatively worse.** A4 quant + SwiGLU/rotate/quantize is
  2.3 ms/layer = 91 ms/pass, **1.9x the 47 ms** of the MMQ path's glue (that path quantizes
  nothing and rotates nothing). The reduce is 1.78 ms/layer but it still beats the current
  path's 200 ms with 71 ms (2.8x), and it is DRAM-bound at ~180 GB/s.

## 2. What changed vs v1

| kernel | v1 (ms) | v2 (ms) | v2 TFLOP/s | what changed |
|---|---:|---:|---:|---|
| A4 quant + gather (gate/up) | 1.153 | **0.66** | — | gather deleted: A4 stays token-indexed, GEMM reads it through `tok[]` |
| gate+up GEMM | 7.101 | **5.5-6.7** | 41-50 | 4 waves/CTA (M=64) + 16 KB LDS stage, K-chunked (EPC=4), f16 output |
| SwiGLU+unrot+rot+A4 | 1.657 | **1.51-1.88** | — | 6-candidate scale search restructured for ILP (independent per-candidate sums) |
| **down GEMM** | **12.106** | **3.8-4.3** | **32-36** | 4 waves/CTA (M=64) + **entire K in 16 KB LDS**, shared by 4 waves, f16 output |
| weighted reduce | 2.885 | **1.77-1.82** | — | reads an f16 intermediate (256 MB instead of 512 MB) |
| **full block** | **24.532** | **14.6** (14.2-14.9) | 28.1 | |
| x40 layers | 981 | **580** (568-596) | | **2.9x** vs 1700 ms |

T=1024 (`ub=1024` regime): block **3.03 ms** (was 5.23) = 121 ms/pass (was 209),
i.e. 1.73x there; the block is weight-bandwidth bound, as predicted in v1.

Run-to-run spread on this box is ~5 % on the block and up to ~10 % on a single kernel (GPU
clock and, occasionally, another tenant). Runs on 2026-12-05: block 14.20 / 14.51 / 14.56 / 14.65 / 14.90 ms (5 independent best-of-5
runs, spread 5 %; `results/bench_T8192.txt` is the last of them); the sum of the five kernels
is 13.3-13.9 ms, so ~0.9-1.0 ms is inter-kernel/L2 effect (the reduce reads its 256 MB cold).

## 3. The down GEMM: what actually fixed it

v1's fit: 134 976 one-wave CTAs, 4 K128 epochs each, 67 ns of fixed cost per CTA vs 12 ns of
marginal WMMA work -> 58 % prologue/epilogue. v1 tried "more waves" and "m-tile loops" and both
regressed, which is why the v1 report proposed LDS-staged B.

What was measured this time (full sweep in `results/variants_T8192.txt`, all variants
bit-identical to the v1 kernel, checked with a sentinel fill + max-diff):

| down variant | CTAs | ms | TFLOP/s |
|---|---:|---:|---:|
| v1 kernel: 1 wave, 4 n-tiles | 134 976 | 11.78 | 11.7 |
| 2 waves, no LDS | 69 472 | 10.81 | 12.7 |
| 4 waves, no LDS | 36 768 | 11.01 | 12.5 |
| **4 waves, 16 KB LDS (all K), M=64** | **36 768** | **4.22** | **32.6** |
| 4 waves, LDS, 2 m-tiles/CTA | 20 384 | 4.17 | 33.0 |
| 8 waves, LDS | 20 384 | 5.34 | 25.7 |
| 1 wave, LDS, 2 m-tiles | 69 472 | 9.01 | 15.3 |
| 8 n-tiles (128 cols), 4 waves, LDS | 18 384 | 12.64 | 10.9 |
| 2 n-tiles (32 cols), 4 waves, LDS | 73 536 | 5.48 | 25.1 |
| *probe: B load removed* | 36 768 | 3.08 | 44.6 |
| *probe: A and B loads removed* | 36 768 | 2.93 | 47.0 |

Conclusions (measured, not guessed):

1. **Wave count alone does nothing** (11.8 -> 11.0). The win is the **LDS-staged B shared by
   4 waves** (11.0 -> 4.2, 2.6x on top of the 4x CTA reduction). Without LDS the 4 waves each
   re-read the same 16 KB from L2; with LDS the CTA fetches it once and the 4 waves broadcast
   from LDS. The 64 KB of LDS that v1 left unused was the whole problem.
2. **The shape of the win is traffic, not launch count**: 4 waves/CTA with LDS keeps 2 waves
   per SIMD (187 VGPRs) and still wins, so occupancy was not the limiter either.
3. **The floor is the fold, not memory.** With all loads deleted the kernel reaches 47 TFLOP/s
   (2.93 ms). So 1.3 ms of the 4.2 is the unavoidable A/B traffic at this tiling
   (A4dn is read once per n-group = 32x, B_dn once per m-block) and 2.9 ms is the int4 chain
   plus the 4 per-epoch FMA folds. Going further needs 128-col tiles (tried: VGPR blowup,
   10.9 TFLOP/s) or bigger m-blocks (m2/m4 flat).
4. **n-tile width matters**: 64 cols (4 tiles) is the sweet spot; 32 cols doubles the A traffic,
   128 cols doubles the accumulator pressure.

The gate/up GEMM keeps the same CTA shape but can only stage 4 of its 16 K-epochs (16 KB),
reloading 4 times per CTA; that halves the weight traffic vs v1 and gives 1.11x. Its probes
are the clearest statement of where the remaining time is: 6.60 ms with loads -> 5.30 with B
loads removed -> 4.38 with A too (63 TFLOP/s). So gate/up is now ~1.1 ms of A traffic, ~1.3 ms
of B traffic and 4.4 ms of int4 arithmetic per layer.

## 4. Glue: three changes, 5.7 -> 3.9 ms

| | v1 | v2 |
|---|---:|---:|
| A4 quant (gate/up input) | 1.153 | 0.66-0.68 |
| SwiGLU + unrotate + rotate + A4 (down input) | 1.657 | 1.51-1.88 |
| weighted reduce + unrotate | 2.885 | 1.77-1.82 |

1. **The gather was 45 % of "quant+gather".** A 8 MB read + 8 MB write of `A4` rows cost
   0.52 ms (31 GB/s — 4 slots per 256-thread block was a bad shape). It is gone: the quant
   kernel writes token-indexed A4 (which is what it already computed) and the GEMM takes one
   extra `tok[row]` indirection per wave. Gate/up scales keep the slot-blocked layout through
   the existing 2 MB `gather_asc` copy. Cost: one extra dependent 4 B load per wave, invisible
   in the timing.
2. **Inter-stage buffers in fp16.** `Zgu` (268 MB) and `Zdn` (512 MB) are pure intermediates;
   at fp16 they halve the two big DRAM round trips. Measured on the same kernels:
   reduce 2.90 -> 1.79 ms, down 4.25 -> 3.91 ms, post unchanged (it is compute-bound).
   Accuracy cost: the kernel-exactness probe (int32 WMMA vs fp32 over the same int4 operands)
   moves from 1e-6 to **2.1e-4**, i.e. fp16 rounding, and the full-block rel-L2 is unchanged
   to 5 digits (0.24367 vs 0.24368). Silence from `post_swiglu` on this change is itself a
   useful datum: post is latency-bound in the scale search, not bandwidth-bound.
3. **The 6-candidate scale search now has per-candidate independent accumulators** (6 partial
   sums reduced in one 5-step shuffle sweep instead of 6 serial sweeps). post 1.66 -> 1.51 ms,
   quant untouched (0.66) because it was already memory-bound.

What is left in the reduce is pure DRAM: 256 MB read + 64 MB written in 1.77 ms = 181 GB/s.
Only removing the `Zdn` round trip entirely (fp32 `atomicAdd` from the down epilogue in the
rotated domain, then one 0.5 ms unrotate pass) would cut it further; that was rejected for
this drop because it makes the reduce non-deterministic and saves < 1 ms.

## 5. Real-weight accuracy (new)

**Method.** `scripts/dump_real_weights.py` (in `scripts/`, run with `/home/lide/.venvs/hf/bin/python`)
opens the shipped `/home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf` with the `gguf` package
(3.12.3), dequantizes `blk.{0,20}.ffn_{gate,up,down}_exps.weight` (Q4_K, `tensor_type 12`/`14`)
with `gguf.quants.dequantize` (the reference Q4_K dequantizer, same code path as gguf-py's
file-type conversion) and writes raw fp32 `[E][512][2048]` / `[E][2048][512]` slabs
(16 experts x 2 layers = 385 MB in `real/`).

`./build/i4r_bench real real/L00 1024` then runs the *entire* path (i4r conversion, A4,
both GEMMs, SwiGLU, reduce) on those weights with 16 experts and a fresh random top-8 routing,
and compares against a CPU fp32 reference **computed from the same dequantized weights**.
So every number below is "i4r/A4 path vs the Q4_K weights we already ship", which is the
quantity that decides the port. `X` is still synthetic N(0,1) (the activations are not the
question here); routing is uniform top-8 with softmax weights.

| T=1024, 8192 slots | synthetic Gaussian | **real L0** | **real L20** |
|---|---:|---:|---:|
| W4 conversion (rel-L2, per-128 f16 scale) | 0.1013 | 0.1012 | 0.1013 |
| A4 gate/up input | 0.1013 | 0.1015 | 0.1015 |
| A4 down input (SwiGLU output) | 0.2223 | **0.2085** | 0.2222 |
| gate/up GEMM | 0.1437 | 0.1429 | 0.1431 |
| down GEMM | 0.2433 | **0.2205** | 0.2368 |
| **full block** | **0.2437** | **0.2048** | **0.2301** |
| max abs / max rel on the block | 0.257 / 173 | 0.523 / 278 | 0.310 / 222 |
| synthetic-softmax top-1 | 66.3 % | **74.3 %** | **70.6 %** |
| kernel exactness (same int4 operands) | 2e-4 (f16 out) | 2e-4 | 2e-4 |
| weight rms gate/up/down | 0.019/0.019/0.020 | 0.028/0.027/0.026 | 0.027/0.027/0.026 |

Reading:

* **The synthetic Gaussian case was pessimistic, and the reason is exactly what v1 guessed.**
  The A4 error on the down input drops from 0.222 to 0.208-0.222 and the block error from 0.244
  to 0.205-0.230, i.e. real `silu(g)*u` is *less* heavy-tailed inside a 128-group than the
  product of two Gaussians that our synthetic data produced. The block error is now dominated
  by the down GEMM (0.22-0.24) and not by the composite.
* **Nothing else moves.** Weight conversion, A4 of the gate/up input and the gate/up GEMM error
  are identical to 3 digits on real weights — the whole difference is the SwiGLU-output
  distribution. That kills the "our synthetic weights might be optimistic" risk on the weight
  side for good, and it means the H128+Sylvester rotation behaves as advertised on trained
  `ffn_down_exps` too.
* **Absolute accuracy cost.** These numbers are against the Q4_K dequant. If the shipped Q4_K
  weights are themselves ~0.10 rel-L2 from the original fp32 (they are the same 4-bit family;
  our own i4r W4 vs fp32 is 0.101), the composite i4r-vs-original is sqrt(0.10^2 + 0.21^2) =
  **~0.23, about 2.3x the current path's quantization noise**, and a synthetic-classifier top-1
  of 70-74 % vs 100 % for the fp32 dequant. That is a real, non-negligible change and it is the
  one thing this benchmark cannot sign off on its own — see risks.

## 6. Resources (hipcc `-Rpass-analysis=kernel-resource-usage`, `build/resource-usage.txt`)

| kernel (variant used) | VGPRs | SGPRs | LDS/block | scratch/lane | spills | waves/SIMD* |
|---|---:|---:|---:|---:|---:|---:|
| gate/up: `gemm_i4_cta<128,16,16,4,4,1,1,4>` | 140 | 32 | 16 384 B | 0 | 0 | 3 |
| down: `gemm_i4_cta<32,4,4,4,4,1,1,0>` | 187 | 30 | 16 384 B | 0 | 0 | 2 |
| `quant_a4_kernel<2048>` | 38 | 20 | 0 | 0 | 0 | 13 |
| `post_swiglu_kernel<f16>` | 123 | 39 | 0 | 0 | 0 | 4 |
| `reduce_kernel<f16>` | 96 | 16 | 0 | 0 | 0 | 5 |

\* from the VGPR count assuming 512 VGPRs per SIMD wave-slot (RDNA3 CU = 64 K VGPRs / 4 SIMD32);
hipcc's own `Occupancy [waves/SIMD]` line says 8/10/16/10/16 and is optimistic.

No spills, no dynamic stack, no scratch anywhere — the requirement from v1 holds. The down
kernel's 187 VGPRs is the one number to watch in an integration: any extra live value pushes it
to 1 wave/SIMD.

## 7. Extrapolation to 40 layers and to pp8192

| stage | current Q4_K MMQ | i4r A4xW4 v2 | speedup |
|---|---:|---:|---:|
| gate + up | 860 ms | 256 ms | 3.36x |
| down | 593 ms | 158 ms | 3.75x |
| weighted reduce | 200 ms | 71 ms | 2.83x |
| swiglu / rotate / quantize | 47 ms | 91 ms | 0.52x |
| **MoE total** (measured block, incl. ~1 ms/layer of inter-kernel L2 effect) | **1700 ms** | **580 ms** | **2.9x** |

(Sum of the five kernels is 576 ms; the measured block is 580 ms. Per-kernel values are the
medians of the 5 runs; the fastest run was 568 ms/pass, the slowest 596 ms.)

pp8192 end-to-end (MoE = 27 % of the 6.25 s kernel time, everything else unchanged):
**6.25 s -> 5.13 s = 1.22x**. If the same prefill is run with `ub=1024` chunks it needs 8 MoE
passes of 124 ms = 992 ms instead of 580 ms, so the end-to-end gain there is only ~1.12x
(5.52 s): the block is weight-bandwidth bound, 402 MB of weights per layer is a fixed cost that
A4xW4 does not reduce because 1024 tokens already touch all 256 experts.

## 8. Integration plan (revised)

**New tensor type `Q4_I4R`** — unchanged from v1: `codes [E][O/2][K/2]` signed int4 in WMMA
operand order `[E][ntile][kstep][lane][2 dwords]`, `scales [E][O][K/128]` f16, shared `su[K]`/
`sv[O]` +/-1 sidecars per role. One extra requirement discovered here: the kernels want the
weight chunk for a **64-column group of the output** contiguous in LDS order
(`[ntile][kstep][lane]`, 16 KB per 4 n-tiles and 4 K-epochs for gate/up, all of K for down),
which is exactly the operand-order layout already proposed — no format change, but the
conversion tool must emit it grouped by 4 n-tiles so a CTA can `memcpy` 16 KB into LDS.

**Kernels to add to the HIP MoE path** (2 GEMM kernels + 3 glue kernels):
`gemm_i4_cta<KS,EP,NG,NT=4,WAVES=4,MTW,USE_LDS,EPC>` as shipped here, one instantiation per
role; `quant_a4_kernel` (now token-indexed, no gather), `post_swiglu_kernel` (fused
unrotate+SwiGLU+rotate+A4), `reduce_kernel` (f16 in). Plus the 2 MB `gather_asc`.

**Intermediates in fp16** (`ggml_fp16_t`): `Zgu` 134 MB and `Zdn` 256 MB instead of 268/512 MB.
This is a bigger win than it looks (1.1 ms/layer on the reduce alone) and costs 2e-4.

**Dispatch.** Reuse the existing `moe_align`/`ids` device buffers; build the per-CTA table
`(expert, m0, n0)` on device (grid = sum_e ceil(M_e/16) * N/64 with the m-tile groups of 4
waves) or cache it keyed on the ids tensor. Select the kernels when
`weight type == Q4_I4R && arch is gfx11 && wave32 && M_e >= 32`. Two regimes are needed:
`mb >= 4` -> 4 waves/CTA (T=8192); `mb < 4` (short `ub`) -> the same kernel with fewer waves,
otherwise half the CTA idles. Keep MMQ (or a GEMV path) for decode, where 16-row tiles are
8-16x wasted work.

**Effort: ~2-3 engineer-weeks** (down from 2-4 in v1):
new type + loader 3 d; conversion tool + tests 4 d; the two GEMM kernels + epilogues + CTA
table 4 d (the shapes are now known and measured); integration + numerics/pp regression on the
real 35B experts 4 d.

**Risks, in order:**

1. **Real-model quality is not measured here.** The block rel-L2 of 0.205-0.230 vs the Q4_K
   weights (~2.3x the current quantization noise) is the honest number; whether that costs
   perplexity/KLD is a 35B-inference measurement (Qwenox ships the same scheme and reports
   usable KLD). Do this first on 1-2 layers of a real prompt before spending the weeks.
   Fallbacks if it does not hold: per-32 groups for the down input only (4x the folds,
   +~1.5 ms/layer), or keep fp32 for the SwiGLU output and A4 only the gate/up input.
2. **The glue is now 0.36x the speed of the MMQ glue** (96 vs 47 ms/pass). It is 17 % of the
   block, so acceptable, but it is the only stage that got *relatively* worse.
3. **Decode needs a different kernel.** Everything here is 16-row-tile prefill. At M_e = 1-8,
   A4xW4 with 16-row tiles wastes 8-16x; MMQ stays for decode, so the model needs both paths
   (which llama.cpp supports per-type, but it doubles the MoE code surface).
4. **Down-kernel occupancy is on a cliff** (187 VGPRs = 2 waves/SIMD). Any register added in
   integration costs ~30 % of the down GEMM; keep the fold in f16/int32 and do not add
   per-row bounds checks inside the epoch loop.
5. **`ub=1024` regime.** 121-125 ms/pass is weight-bandwidth bound; the win there is 1.73x on the
   MoE and much less end-to-end. Do not size the project on the 8192-token number alone.

## 9. What was measured vs what was not

Measured here: i4-WMMA instruction ceiling and its insensitivity to accumulator chains (1 chain
already reaches 90-97 TOPS); 17 down and 15 gate/up GEMM variants (including the load-removal
probes) with bit-exactness vs the v1 kernel;
per-kernel and full-block time at T=8192 and T=1024; VGPR/LDS/spill/occupancy; rel-L2 / max
error / top-1 vs an fp32 CPU reference for **both** synthetic Gaussian and **real Q4_K-dequant
weights of layers 0 and 20 (16 experts each)**; kernel exactness of the int32 chain.

Not measured: the same block against the *actual* Q4_K MMQ kernels on this machine (the
860+593+200+47 ms baseline is the number supplied by the parent, unchanged); real activations
(`X` is synthetic N(0,1)); KLD/perplexity of the real 35B; attention and the rest of pp8192
interleaved; decode. No file outside `i4r-moe/` was modified.

## 10. Reproduction

```bash
bash build.sh                              # all binaries incl. the probes
bash scripts/run_all.sh                    # every number in this report -> results/
./build/i4r_bench bench  8192 5            # 14.4 ms/layer -> 576 ms/pass
./build/i4r_bench bench  1024 5            # 3.03 ms/layer -> 121 ms/pass
./build/i4r_bench verify 1024 3            # synthetic numerics table
./build/i4r_bench tune   8192 3            # 17 down + 15 gate/up variants, bit-exact check
./build/i4r_bench real real/L00 1024 3     # real-weight accuracy (layer 0, 16 experts)
./build/peak_chains 100000 320             # WMMA chains vs TOPS
python3 scripts/dump_real_weights.py ~/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf real --layers 0,20
```
