# Dense-path P1a + Q6_K qkv fallback: results

Tree: `llama.cpp` @ `8697543` + uncommitted changes (4 files, see `git status`).
Binaries: patched `llama.cpp/build-hip`, pristine snapshot `llama-pristine-8697543/build-hip`
(built with `git archive HEAD` and the same cmake flags).
Date: 2026-12-05/06 (America/Los_Angeles). Host: `lide-ROG-Flow-Z13-GZ302EA` (gfx1151).

## 1. Task 1 (Q6_K qkv+gate fallback): heuristic flip measured and rejected

Standalone ggml microbench (`bench_q6k.cpp`, exact model shape K=2048 N=12288 M=1024,
40-60 iterations, alternating arms, same binary + env switch):

| arm | ms/call | TF/s |
|---|---:|---:|
| Q6_K -> MMQ (heuristic forced) | 4.06 | 12.7 |
| Q6_K -> dequant + rocBLAS (current fallback) | 3.25 | 15.8 |
| Q4_K -> MMQ (control) | 2.65 | 19.5 |

Q6_K MMQ is ~25 % **slower** at the prefill shape, so the upstream `ne11 <= 256` rule is
correct for this GPU and the heuristic was left untouched. The 3.25 ms is dominated by the
per-call weight dequant (`dequantize_block_q6_K<__half>`) + f16 rocBLAS GEMM.

Actual fix (same idea as the reference engine): a load-time **f16 shadow** of the 30
`blk.*.attn_qkv_gate.weight` tensors (16 Q4_K + 14 Q6_K) + hipBLASLt GEMM with a cached
per-(N,K,P,precision,out) algorithm, dispatched only for `ne11 >= 128` (prefill). f16 matches
the precision the Q6_K fallback already used and is more accurate than the Q4_K weights it
replaces. Decode and every fallback keep the quantized weight.

## 2. Task 2 (attn_q / attn_out / GDN-out shadows): measured, reverted

Implemented bf16 shadows for `attn_q` 8192x2048, `attn_output` 4096x2048 and `ssm_out`
4096x2048 (plus a fused GDN-out bf16 variant of `qwen4_gdn_rms_sigmoid_quantize`, because the
GDN-out matmul is normally fused into `ggml_cuda_mul_mat_q` and never reaches the dense
dispatch). Counterbalanced attribution (3 rounds, median, `items.csv`):

| arm | pp8192 tok/s | vs control |
|---|---:|---:|
| A pristine | 1464.37 | - |
| C patched, shadows off | 1465.92 | 0.00 % |
| Q qkv+gate shadow only | 1501.77 | **+2.45 %** |
| T attn_q + attn_out + GDN-out | 1460.25 | **-0.39 %** |
| B combined | 1500.81 | +2.38 % |

The shadowed GEMMs lose their isolated-benchmark advantage in-graph (e.g. attn_q: isolated
hipBLASLt 1.27 ms vs MMQ 1.81, but ~2.1 ms in-graph; the weights no longer fit L2 and each is
read once per pass), while the f16->f32 convert adds a second kernel. The item is below the
1.5 % bar, so it was reverted; the tree only ships the qkv+gate shadow.

## 3. hipBLASLt output dtype matters

`bench_lt2.cpp` (direct calls into `ggml_cuda_qwen4_dense_lt_gemm`):

| shape (N,K,P=1024) | f32 out | 16-bit out |
|---|---:|---:|
| qkv 12288x2048 | 2.96 ms | 1.78 ms (f16) / 1.80 ms (bf16) |
| attn_q 8192x2048 | 2.12 ms | 1.27 ms |
| GDN out 4096x2048 | 0.73 ms | 0.58 ms |

hipBLASLt's f32-output kernels are 1.1-1.7x slower on gfx1151. The shipped path therefore
runs the GEMM with a 16-bit output and converts to f32 (`ggml_get_to_fp32_cuda`), ~0.03 ms.
f16 operands are marginally faster than bf16 and numerically better here.

## 4. Final pp8192 (ship build, f16 shadow)

`llama-bench -p 8192 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on`, counterbalanced
A/B/B/A/A/B, no foreign GPU process (`quick.csv`, `final_quick_f16.log`):

| arm | tok/s | median |
|---|---|---|
| A pristine | 1466.09, 1462.00, 1467.53 | 1466.09 |
| B patched | 1502.85, 1500.69, 1502.97 | **1502.85** |

Median **+2.51 %** (paired +2.51 / +2.65 / +2.42 %), i.e. 5.588 -> 5.451 s/pass
(~137 ms/pass saved). A second independent counterbalanced window reproduced it:
A 1456.26/1466.46/1465.70 (median 1465.70) vs B 1506.83/1506.51/1503.50 (median 1506.51)
= **+2.78 %**; across both windows (6 rounds each) the medians are 1465.90 vs 1503.17
= **+2.54 %**. Per-op expectation from the traces: qkv GEMM 2.60/2.4 -> 1.78 ms plus
~0.06 ms of converts, minus the MMQ Q8_1 quantize that is no longer needed.

## 5. Memory / load cost

`Qwen4 dense f16 shadows for 30 tensors, 1440.00 MiB in 61.15 ms` (30 x 48 MiB).
Per-call temporaries: f16 activation + f16 output in the CUDA pool (8 + 8 MiB at P=1024).
Decode keeps using the original quantized weights, so there is no decode-time cost.

## 6. Parity / quality

* PPL, wikitext-2 en and zh, 8 x 2048, f16 KV, `-fa on` (`ppl.txt`):
  en 5.3984 -> 5.4141 (**+0.29 %**), zh 32.1954 -> 32.3328 (**+0.43 %**), reproduced exactly
  twice per arm. The shift is systematic and comes from the different GEMM path
  (f16 operands vs Q8_1-quantized activations / MMQ accumulation order), not from weight
  rounding: bf16 shadows measured +0.37 % / +0.33 %, f16 +0.29 % / +0.43 %. Both are well
  inside the +/-2.7 % confidence interval of the measurement.
* Greedy 64 tokens, temp 0, seed 42: en and zh are **byte-identical** after normalising the
  banner/spinner; `long` (~1.7k-token prefill) and `code` diverge in the reasoning text
  (e.g. "version" vs "variant"), which is a near-tie flip from the changed qkv numerics.
* 32-case quality gate (server, q8_0 KV, 131072 ctx): **30/32**, same as the baseline.
  Failures: `json/string_array` (also fails on baseline) and `tools/file_limit` (the baseline
  tools failure is gate-flaky; the P2/P3/P6 run failed `translate_zh` instead).
* `test-backend-ops test -o MUL_MAT -p type_a=q4_K|q6_K -b ROCm0`: 2/2 backends OK.

## 7. Switches and files

Env (gfx1151 only, default on):
* `LLAMA_HIP_QWEN4_DENSE_SHADOW=0`     master off
* `LLAMA_HIP_QWEN4_DENSE_SHADOW_QKV=0` qkv+gate shadow off

Files changed:
* `ggml/src/ggml-cuda/ggml-cuda.cu` — shadow map in the buffer context, prepare (f16 dequant),
  prefill dispatch into `qwen4_dense_lt`, proc registration.
* `ggml/src/ggml-cuda/qwen4-dense-lt.{cu,cuh}` — optional f16 A/B operands, 5-key shape cache.
* `src/llama-model.cpp` — load-time shadow creation for `blk.*.attn_qkv_gate.weight`.

Artifacts: `results/dense-p1a/` (items.csv, quick.csv, ppl.txt, *.gen, quality-patched.json,
final_*.log), plus `bench_q6k.cpp`, `bench_lt2.cpp` copied there and `agg_trace.py`/`diff_trace.py`.

## 8. Remaining plan items

* P4 HC up epilogue fusion (mix/combine inside the GEMM) — ~135-155 ms/pass expected.
* P5 HC residual streams in bf16 (post_stream_norm 411 ms/pass) — ~130-180 ms/pass expected.
* Task 2 can be revisited with a custom WMMA GEMM (the reference gets 24-38 TF/s vs
  hipBLASLt's 17-23 in-graph here); hipBLASLt alone is not enough at these shapes.
