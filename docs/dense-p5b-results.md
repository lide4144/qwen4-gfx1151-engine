# Dense-path P5b (HC residual streams in bf16) + dot2c probe — results

Tree: `llama.cpp` @ `2385f31` (clean; the P5b candidate was **reverted**, patch kept in
`results/dense-p5b/p5b.patch`). Probe: `dot2c-probe/` (self-contained).
Date: 2026-12-06. Host: `lide-ROG-Flow-Z13-GZ302EA` (gfx1151, Radeon 8060S).

## TL;DR

1. **P5b (HC residual streams S in bf16) does not pay**: pristine vs patched = **+0.50 %**
   pp8192 median (3 counterbalanced rounds each), below the 1.5 % bar -> reverted.
   The post kernel's traffic drops as designed (92.4 -> 58.8 MB/call) but the kernel is
   latency/occupancy bound at this size, so the pass-level gain is ~25 ms, not ~100 ms.
   PPL/greedy parity were clean on the candidate.
2. **dot2c is a dead end on gfx1151**: `v_dot2c_f32_f16` sustains only **10.1-10.7 TF/s**
   (register-only ceiling), `v_dot2c_f32_bf16` does not exist on this GPU, and the best
   tiled dot2c GEMM reaches 7.7-9.9 TF/s at the real shapes vs **22.7-31.9 TF/s for
   hipBLASLt**. `v_wmma_f32_16x16x16` f16/bf16 sustains **48-54 TF/s**, so the reference
   engine's 24-38 TF/s is a tuned-WMMA result, not dot2. See `dot2c-probe/README.md`.

## 1. P5b: what was implemented (and reverted)

Same switch as P5 (`LLAMA_HIP_QWEN4_HC_BF16_STREAMS`); 6 files, see `p5b.patch`:

* `src/models/qwen4exp.cpp` - residual streams `S` are bf16 end to end: `hc_init` casts the
  embedding once and repeats in bf16; the head mixer and `h_nextn` cast back to f32 at the
  graph edge; the PLE layer casts its hidden state in/out (one layer).
* `ggml/src/ggml.c` - `ggml_dsv4_hc_post` returns the residual dtype.
* `ggml/src/ggml-cuda/dsv4-hc.cu` - the post+norm kernels read/write a bf16 residual
  (`qwen4_hc_post_stream_norm_f32<bf16_streams>`, `dsv4_hc_post_norm_fused_f32<...,res_bf16>`,
  identity/generic post variants).
* `ggml/src/ggml-cuda/fusion.cu` - the residual dtype is threaded through the fused
  post+norm matchers; a new 6-node matcher absorbs the bf16 gamma cast
  (`... POST, RMS_NORM, CPY(gamma), MUL`). The gamma CPY has to be listed as an output of
  the subgraph: its `src[1]` self-reference otherwise makes the fusion's use-count check fail.
  The fused kernel reads the f32 gamma source (cast elided).
* `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cpu/ops.cpp` - type support/CPU reference.

## 2. P5b ablation (same binary, env on/off, counterbalanced, 3 rounds each)

`llama-bench -p 8192 -r 1 ...`, medians: **on 1579.96 / 1592.14** tok/s (two sessions),
**off 1512.50 / 1519.15**. That +4.8 % is *not* the feature gain: with the switch off the
P5 path leaves the normalized stream f32, which selects the hipBLASLt f32-output HC-down
GEMM, ~4 % slower than the rocBLAS route the default (cast to bf16) path takes.

## 3. P5b end-to-end A/B (pristine `2385f31` vs patched, A/B/B/A/A/B)

| arm | pp8192 tok/s | median |
|---|---|---|
| A pristine | 1582.86, 1576.98, 1567.36 | 1576.98 |
| B P5b | 1590.81, 1584.89, 1581.00 | **1584.89** |

Median **+0.50 %** (paired +0.50 / -0.53 / +0.87), i.e. ~26 ms/pass. Below the 1.5 % bar.

Kernel attribution (rocprofv3, pp8192): the post kernel drops from 544.1 ms/2 passes
(`dsv4_hc_post_norm_fused_f32<...,f32>`, 1236 calls) to 278.7 ms/2 passes
(`qwen4_hc_post_stream_norm_f32<true>`, 1232 calls), but the end-to-end pass does not
follow because the rest of the pass is unchanged and the HC post kernel is not the only
consumer of the residual. The measured saving (~130 ms/2 passes = 65 ms/pass) is offset
within run-to-run noise.

## 4. P5b parity (measured on the candidate, before the revert)

* PPL, wikitext-2 en + zh, 8 x 2048, f16 KV, `-fa on`: pristine en 5.4188 / zh 32.2883;
  candidate en **5.4131 (-0.11 %)** / zh **32.4156 (+0.39 %)**; both reproduced exactly
  twice per arm (well inside the +/-2.7 % noise).
* Greedy 64 tokens (en/zh/long/code, temp 0, seed 42): not byte-identical, but only the
  build banner and near-tie word choices differ (e.g. "chilled" vs "cooled", "huge" vs
  "a large"); content and structure identical. Expected from the extra bf16 rounding of S.
* `test-backend-ops test -o DSV4_HC_POST/-o DSV4_HC_PRE/-o MUL_MAT type_a=bf16 -b ROCm0`:
  19/19, 18/18, 2/2 backends OK.
* The 32-case quality gate was not run: the item was reverted at the A/B stage.

## 5. dot2c probe (Task B)

See `dot2c-probe/README.md` and `dot2c-probe/results.txt`. Summary:

| shape (N x K, M=1024) | dot2c TF/s | hipBLASLt TF/s |
|---|---:|---:|
| qkv+gate 12288x2048 | 8.4 | 28.8 |
| attn_q 8192x2048 | 9.0-10.0 | 27.4 |
| attn_out 2048x4096 | 9.4 | 31.0 |
| ssm_out 2048x4096 | 9.9 | 31.9 |
| hc_up 8192x256 | 7.7 | 22.7 |
| se_gate_up 1024x2048 | 5.7-8.2 | 11.3-29.7 |

Register-only ceilings: dot2c f16 10.1-10.7 TF/s, WMMA f16 52-54 TF/s, WMMA bf16 51-53 TF/s.
The iGPU is power-limited to ~1.0-1.3 GHz under sustained all-ALU load, which is why the
dot2 and FP32 FMA ceilings coincide. HC-up fused epilogue with dot2c: 0.56-0.62 ms/call vs
0.40 ms/call current -> no. With WMMA at hipBLASLt-class throughput the GEMM would be
~0.15-0.18 ms, so P4 becomes viable with a *WMMA* kernel.

## 6. Next steps

1. **P4/P1 via WMMA, not dot2c.** The WMMA instruction ceiling on this box is 48-54 TF/s
   (rocWMMA register-only loop, 4-8 independent accumulator fragments). A tuned WMMA GEMM
   with an epilogue (Epi=1 structure) can plausibly land at 25-35 TF/s, which is where the
   reference engine lives. The earlier "WMMA = 10.8 TF/s" figure was a memory/LDS-bound
   kernel, not the instruction.
2. P5 residual streams: do not revisit without a latency-oriented post kernel (the traffic
   halving is real but the kernel is not bandwidth-bound at P=1024).
3. Keep the HK down GEMM off the hipBLASLt f32-output path until the 16-bit-output variant
   (plus a bf16 silu input) is implemented; that path alone measured ~4 % slower.
