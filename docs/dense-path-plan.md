# Qwen4-35B-A3B prefill — dense-layer inventory and optimization plan

Host: `lide-ROG-Flow-Z13-GZ302EA` (Radeon 8060S / gfx1151, 128 GiB unified, ROCm 10.0.0)
Tree: `llama.cpp` @ `02a8309` (clean) · instrumented copy: `llama-instr/` (sibling dir, no commits)
Date: 2026-12-05 (America/Los_Angeles)
Status: step 1 of the multi-week dense-path effort — read-only analysis + temporary instrumented build. No permanent tree changes.

---

## 0. TL;DR

1. **Per-pass kernel time at pp8192 is 5.71 s** (not 12.4 s: the 12.4 s figure is a two-pass
   `llama-bench` trace — one warmup + one measured pass). Our instrumented run: 1370.1 tok/s,
   5.98 s wall, 11.43 s kernel over 2 passes, 40 877 dispatches.
2. Dense-layer GEMMs are **2.03 s/pass (35.5 % of kernel time)**; the single biggest op is the
   GDN qkv+gate projection (**669 ms/pass, 11.7 %**), then HC down (346 ms), GDN out (269 ms),
   the F32 router (168 ms) and HC up/pre-gate (305 ms).
3. Two avoidable inefficiencies dominate the "easy" part of the gap:
   * **Q6_K qkv+gate** (14 of 30 GDN layers) misses MMQ because of the upstream
     `Q6_K -> ne11 <= 256` heuristic, falls back to dequant+rocBLAS at 3.26 ms/call
     (vs 2.40 ms for Q4_K/MMQ): ~365 ms/pass.
   * **F32 router GEMM** (2048x256) runs at 2.0 TF/s, 168 ms/pass; a BF16 router would be
     ~40 ms.
4. The reference engine is faster mainly because it (a) **dequantizes dense weights to BF16 once
   and uses tuned BF16 tensor-core GEMMs** (custom `k_gemm_wmma` at 24-38 TF/s, hipBLASLt at
   23-32 TF/s, vs our 8-22 TF/s MMQ/rocBLAS), (b) **fuses epilogues** (SE gate+up into one GEMM,
   HC mix/combine into the GEMM epilogue, norm into GEMM staging), and (c) runs an **8192-token
   prefill chunk** (`PREFILL_CHUNK=8192`) while our canonical llama-bench flags use `-ub 1024`
   (8 chunks -> 8x weight re-reads, P=1024 GEMMs, 8x launches).
5. Prioritized plan below targets **~1.0-1.2 s/pass (~18-21 %)** from dense-layer work alone
   (pp8192 ~1400 -> ~1700 tok/s), with the top item (BF16 dense shadow + tuned GEMM) worth
   ~0.5-0.6 s/pass. The 1.7x end-to-end gap also needs MoE (1.05 s/pass MMQ), FA (435 ms),
   GDN (581 ms) and chunking work; that is out of scope for this step.
6. Prototype: the one-line Q6_K->MMQ experiment was **negative/inconclusive** (see §9) and the
   mandatory 3-round thermal protocol could not be completed cleanly: another session ran
   `qwenox-engine --serve` + a large build concurrently and the box reached 87-90 C. The
   microbenchmark that motivates item 2 (HC down hipBLASLt, 1.65x) was measured clean.

---

## 1. Method

### 1.1 Instrumented copy
`/home/lide/Projects/qwen4-gfx1151-engine/llama-instr/` = rsync of the clean tree at `02a8309`
without `.git` (main tree stayed clean; verified `git status --short` empty, HEAD `02a8309`).

Added (env-gated, default off, HIP-only):

| file | change |
|---|---|
| `ggml/src/ggml-cuda/qwen4-dense-prof.{cuh,cu}` | new: per-op record (path, op, tensor name, src0/src1/dst `ne0..ne3`, nbytes, one `hipEvent` pair). flushes CSV at backend-context destruction |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | include + `guard("hipblas","mul_mat",...)` in `ggml_cuda_mul_mat_cublas_impl`; `flush()` in `~ggml_backend_cuda_context()` |
| `ggml/src/ggml-cuda/mmq.cu` | include + `guard("mmq","mul_mat_q",...)` in `ggml_cuda_mul_mat_q` |
| `ggml/src/ggml-cuda/dsv4-hc.cu` | include + `guard("hc_bf16","hc_gemm",...)` around `qwen4_hc_bf16_gemm` |

Enable with `QWEN4_DENSE_LOG=/path/dense.csv` (`QWEN4_DENSE_PROF_MIN_FLOPS`, default 1e9,
skips timing for tiny ops). Timing is per op: start event, end event, **`hipEventSynchronize` +
`hipEventElapsedTime` immediately**; the flush itself does no HIP calls. Rationale: flushing at
process exit segfaults inside `hipEventElapsedTime` after teardown, and recording events inside a
capturing stream aborts; the 8k run therefore uses `GGML_CUDA_DISABLE_GRAPHS=1`
(gfx1151 has graphs disabled by default anyway via `graph.cuh`'s RDNA3.5 check).

Cost of instrumentation: 1370 tok/s vs 1390-1416 baseline (~2 %), mostly the per-op sync and
rocprofv3. Totals below are therefore from the trace (`rocprofv3 --kernel-trace`) for kernel
time, and from the op log for per-op attribution.

### 1.2 Profiling run (clean, 2026-12-05 19:04 local)

```
GGML_CUDA_DISABLE_GRAPHS=1 QWEN4_DENSE_LOG=$out/dense.csv \
rocprofv3 --kernel-trace -f csv -o $out/trace -- \
  llama-instr/build-hip/bin/llama-bench -m Qwen4-35B-A3B-Q4_K_M.gguf \
  -p 8192 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on -o csv
```
Result: `avg_ts = 1370.1 tok/s`, `avg_ns = 5.979 s`, GPU 51 C -> 63 C, no other GPU process.
(The run logs two passes: warmup + measured; all per-pass numbers below are measured pass only.)

Artifacts (remote): `results/dense-prof-8k/{dense.csv,trace_kernel_trace.csv,bench.csv,bench.log}`.

### 1.3 Isolation caveat
During the later prototype/ubatch experiments another session started `qwenox-engine --serve`
plus a full build of `llama-baseline-8dc18ba`, and GPU temperature reached 87-90 C with
concurrent `llama-bench` processes. Those runs are discarded; only the 19:04 dataset and the
standalone microbenchmark (19:05-19:10) are used for conclusions.

---

## 2. Kernel-level breakdown (per pass, 5 714 ms, two-pass trace halved)

| category | ms/pass | % | notes |
|---|---:|---:|---|
| MMQ (`mul_mat_q`) | 2269.5 | 39.7 | dense ~1.22 s + MoE experts ~1.05 s |
| rocBLAS/hipBLAS (`Cijk_*`) | 1053.2 | 18.4 | HC GEMMs, Q6_K fallback, F32 router, SE down |
| HC kernels (non-GEMM) | 591.3 | 10.3 | `qwen4_hc_post_stream_norm_f32` 411, `qwen4_hc_pre_gated_bf16` 174 |
| GDN | 581.1 | 10.2 | `gated_delta_net_cuda` 396, `ssm_conv_*` 104, gdn quantize 80 |
| Norm/convert/quant glue | 440.1 | 7.7 | `quantize_mmq_q8_1` 119, `convert_unary` 146, rms_norm 80, bin_bcast 105 |
| FlashAttention | 435.5 | 7.6 | `flash_attn_ext_f16<256,256,16,8>` |
| MoE misc | 212.3 | 3.7 | `moe_weighted_reduction_top8` 199 |
| indexer/attn misc | 85.2 | 1.5 | `lightning_indexer_kernel_tile` 61, im2col 50 |
| other | 46.4 | 0.8 | |

Top kernels (two-pass ms): `mul_mat_q<Q4_K,32>` 2261.7 (19.8 %), `mul_mat_q<Q4_K,128>` 1613.0
(14.1 %), `flash_attn_ext_f16` 867.7 (7.6 %), `qwen4_hc_post_stream_norm_f32` 822.0 (7.2 %),
`gated_delta_net_cuda` 792.0 (6.9 %), `Cijk_..._MT128x128x32` (BBS) 670.2 (5.9 %),
`mul_mat_q<Q6_K,32>` 664.2 (5.8 %), `Cijk_..._MT128x128x32` (HB) 581.3 (5.1 %),
`moe_weighted_reduction_top8_f32` 398.8 (3.5 %), `qwen4_hc_pre_gated_bf16` 348.5 (3.0 %),
`Cijk_..._SB_MT32x32x8` 333.0 (2.9 %), `Cijk_..._MT128x128x32` (GLVWA4) 235.4 (2.1 %).

All rocBLAS GEMMs use Tensile kernels with **128x128x32 tiles** (BBS/HB) or **32x32x8** (F32
router); i.e. the rocBLAS *default* heuristic, not hipBLASLt.

`rocprofv3 --hip-trace` was deliberately not used for API dims: it traces HIP runtime API only
and does not see `hipblasGemmEx`/rocBLAS internals (verified from `rocprofv3 --help`, which lists
HIP/HSA/marker traces but no rocBLAS layer). The algorithm identity is instead available from
the Tensile kernel names in `--kernel-trace` (above) and the API dims from the instrumented
`dense.csv` (exact `ne0..ne3` per call), which is strictly more precise; hipBLASLt alternatives
come from the isolated scan in §4.

---

## 3. Dense GEMM inventory (measured pass, P=1024 per ubatch)

All are `mul_mat(weight, activation)` with `-ub 1024`, i.e. M=1024 tokens per call, 8 chunks per
8192 prefills. `TF/s` = `2*K*M*N / time`; `GB/s` counts weight+activation+output bytes.

| role | path | calls/pass | ms/pass | % kernel | TF/s | GB/s | shape (K x N x M) |
|---|---|---:|---:|---:|---:|---:|---|
| GDN qkv+gate | MMQ (Q4_K) + rocBLAS (Q6_K) | 240 | 669.0 | 11.7 % | 18.5 | 27 | 2048 x 12288 x 1024 |
| HC down+inject | hc_bf16 hipBLAS | 632 | 346.1 | 6.1 % | 8.0 | 71 | 8192 x 260 x 1024 |
| GDN out | MMQ | 240 | 268.7 | 4.7 % | 15.3 | 27 | 4096 x 2048 x 1024 |
| router | hipBLAS F32 (Cijk SB) | 312 | 168.3 | 2.9 % | 2.0 | 21 | 2048 x 256 x 1024 |
| SE gate/up (2 calls) | MMQ | 624 | 134.5 | 2.4 % | 10.0 | 51 | 2048 x 512 x 1024 (x2) |
| HC up | hc_bf16 hipBLAS | 632 | 130.7 | 2.3 % | 20.8 | 188 | 256 x 8192 x 1024 |
| attn_q | MMQ | 80 | 126.2 | 2.2 % | 21.8 | 33 | 2048 x 8192 x 1024 |
| attn_out | MMQ | 80 | 66.0 | 1.2 % | 20.8 | 36 | 4096 x 2048 x 1024 |
| SE down | MMQ/hipBLAS | 312 | 49.7 | 0.9 % | 13.5 | 70 | 512 x 2048 x 1024 |
| attn_k/v + ple_conv | MMQ/hipBLAS | 160 | 35.5 | 0.6 % | 9.7 | 50 | 2048 x 512 x 1024 |
| indexer q | hipBLAS | 80 | 14.2 | 0.2 % | 12.1 | 71 | 2048 x 512 x 1024 |
| PLE key | MMQ | 8 | 13.1 | 0.2 % | 21.0 | 31 | 2048 x 8192 x 1024 |
| PLE value | MMQ | 8 | 3.8 | 0.1 % | 17.9 | 40 | 2048 x 2048 x 1024 |
| **dense GEMM total** | | **3 408** | **2 026** | **35.5 %** | 14.1 avg | | |

HC non-GEMM kernels that belong to the same pipeline (add these when planning HC):
`qwen4_hc_post_stream_norm_f32` 411 ms/pass, `qwen4_hc_pre_gated_bf16` 174 ms/pass,
silu/convert ~50 ms/pass. **HC subsystem total ≈ 1.11 s/pass (19.5 %)**.

Per-op path detail (why):
* `blk.*.attn_qkv_gate.weight`: 16 layers Q4_K -> MMQ 2.39 ms/call; 14 layers **Q6_K -> rocBLAS**
  3.26 ms/call (dequant to BF16/F16 inside `ggml_cuda_mul_mat_cublas_impl` + GEMM, 2 kernels).
* `blk.*.hc_*_down_inject.weight` (BF16 8192x260) and `hc_*_up.weight` (BF16 256x8192) are the
  only large BF16 weights in the model; they go through `hipblasGemmEx` = rocBLAS default.
* `ffn_gate_inp.weight` is **F32** [2048,256] -> `cublasSgemm` F32, 2.0 TF/s.
* `attn_v`: 6 layers Q6_K -> rocBLAS, 4 layers Q4_K -> MMQ (small, 0.12 ms/call).
* `indexer.q_proj`/`k_proj` and `ssm_beta_alpha` are BF16; small.

---

## 4. Isolated GEMM microbenchmark: rocBLAS vs hipBLASLt (clean)

Standalone HIP program (`/tmp/bench_hc_lt.cpp`), same layouts as llama.cpp (A=weight [N][K]
row-major with `opT`, B=[P][K], bf16 in/out, f32 accumulate), best hipBLASLt algo chosen by a
one-time timing scan over the heuristic list:

| shape (N x K x P) | rocBLAS | hipBLASLt best | speedup |
|---|---:|---:|---:|
| attn_q 8192x2048x1024 | 1.569 ms (21.9 TF/s) | 1.170 ms (29.4) | **1.34x** |
| qkv 12288x2048x1024 | 2.538 (20.3) | 1.954 (26.4) | **1.30x** |
| gdn_out 2048x4096x1024 | 0.497 (34.6) | 0.500 (34.4) | 0.99x |
| se_down 2048x512x1024 | 0.133 (16.2) | 0.069 (31.3) | **1.93x** |
| se gate+up merged 1024x2048x1024 | 0.122 (35.3) | 0.133 (32.4) | 0.92x |
| hc_up 8192x256x1024 | 0.137 (31.4) | 0.153 (28.1) | 0.90x |
| hc_down 260x8192x1024 | 0.223 (19.6) | 0.135 (32.3) | **1.65x** |
| idx_q 512x2048x1024 | 0.159 (13.5) | 0.058 (36.9) | **2.73x** |
| router 256x2048x1024 | 0.080 (13.4) | 0.033 (32.2) | **2.40x** |
| attn_q@P8192 | 13.87 (19.8) | 9.68 (28.4) | 1.43x |
| qkv@P8192 | 21.21 (19.4) | 14.19 (29.1) | 1.50x |

Caveat: isolated GEMMs are cache-warm; in-graph times are 1.5-2.5x higher for small-MHC shapes
(HC down 0.223 ms isolated vs 0.55 ms in graph), so treat speedups as directional and always
validate end-to-end.

Note the important negative: **hipBLASLt is not universally faster**. It wins on small-N /
imbalanced shapes (hc_down, idx_q, router, se_down, attn_q) and loses on hc_up and the merged
SE GEMM. Any port must select algo per shape rather than blindly using heuristic index 4.

---

## 5. Reference engine mapping (read-only; AGPL, ideas only)

Source: `qwenox-ref` @ `391e287`, `src/engine/parts/*.inc`.

| ref kernel / function | what it does | our equivalent | why it is faster |
|---|---|---|---|
| `k_gemm_wmma` (`22_kernels_prefill.inc:3461-3960`, variants v1..v8) | custom BF16 WMMA GEMM, FP32 accum, `Y[P,N]=X[P,K]*W[N,K]^T`, no transposes; grouped-M CTA swizzle (`gm`) for L2, KST=32/64, double-buffered LDS, register prefetch `PF`, epilogues `Epi=0/1/2/3` | dense MMQ (`mul_mat_q`) for Q4_K/Q6_K projections, rocBLAS for BF16 | 24.5-37.9 TF/s measured on gfx1151 (vs our 8-22); no activation quantize; tuned tile per shape (v4 128x128 w2x2 f4x4 for N=8192 K=2048; v5 128x256 w2x8 for N=2048 K=4096; v6 128x256 for narrow K/N; v7 128x128 w4x2 for HC up) |
| `gemm_lt_bf16_run` + `lt_buckets` (`40_model.inc:4830-4935`) | hipBLASLt, `HIPBLAS_COMPUTE_32F`, f32 out, algo = heuristic index 4 else timing scan; algo cached per `(N,K,Pb)` with P bucket | `ggml_cuda_mul_mat_cublas` -> rocBLAS default | ~30 TF/s vs ~20 for rocBLAS at these shapes; explicit algo choice instead of rocBLAS default heuristic |
| `se_gate_up_merged` (`40_model.inc:226-256`) | one GEMM with N=2*mid for gate and up (weights adjacent in the bf16 shadow), bit-identical per-column K order | two 512-wide MMQ calls per layer/chunk | halves launches and N-tile overhead; measured 0.122 ms vs 2x0.216 ms in isolation; also removes one activation quantize |
| `hc_up_fused` (`40_model.inc:5010-5040`, `k_gemm_wmma` Epi=1) | permutes W rows so each lane holds the 4 HC branch gates, folds sigmoid/mix/mean into the GEMM epilogue; never writes the P x 8192 gate tensor to DRAM | HC up GEMM + `qwen4_hc_pre_gated_bf16` (174 ms/pass) | removes ~33 MB/call of gate write+read (~100 ms/pass); same arithmetic, bit-identical output |
| `k_gr_scatter_norm_inj_bf16` / `_v2` (`22_kernels_prefill.inc:618-830`) | fused scatter + RMSNorm + inject partials, branch-major grid, T=8 token amortization, 2xBF16 vectorized v2 | `qwen4_hc_post_stream_norm_f32` (411 ms/pass) | ours is already fused but F32 streams; theirs uses bf16 R + vectorized loads and 1 barrier per norm |
| `dpf` dequant look-ahead (`40_model.inc:210-320`) | double-buffered BF16 shadow of next layer's dense weights on a side stream | none | hides dequant cost; note their own measurement says side-stream overlap is slower on this box — opt-in only |

Their own comment: "hipBLASLt path: ~30 TFLOPS vs ~5.6 for the rocBLAS default algo on gfx1151"
— our measured rocBLAS is better than 5.6 TF/s on large shapes (19-21), but their point stands
for small/imbalanced shapes.

Structural difference: reference runs `PREFILL_CHUNK=8192` (one chunk for pp8192) vs our
canonical `-ub 1024` (8 chunks). Weight traffic per pass: 36 GB x 1 vs x 8; GEMM M=8192 vs 1024.
This alone can explain a large fraction of the 1.37x kernel-time gap and must be quantified in
step 2 (one exploratory run at `-ub 4096/8192`, reported separately — not part of the canonical
protocol).

---

## 6. Prioritized port list (top 6)

Expected wins are per-pass ms and % of the 5 714 ms kernel total / approximate pp8192 effect.
All numbers are from the measured inventory and the isolated GEMM benchmark.

### P1. BF16 dense-weight shadow + tuned GEMM for Q4_K/Q6_K projections
* **Ops/shapes**: GDN qkv 2048x12288 (669 ms), GDN out 4096x2048 (269), attn_q 2048x8192 (126),
  attn_out 4096x2048 (66), SE gate/up merged 2048x1024 + SE down 512x2048 (184), idx_q/k (14+).
* **Our time**: 1 381 ms/pass (24.2 %); **expected**: 800-900 ms (Lt best-algo) or 700-780 ms
  (custom WMMA at 30-37 TF/s) -> **win 480-680 ms/pass (8.4-11.9 %)**, pp8192 +9-13 %.
* **Approach**: dequantize the dense (non-expert) Q4_K/Q6_K weights to BF16 once at load into
  2.7 GB of device memory (attn_q/qkv/attn_out/ssm_out/attn_k/v/SE/PLE/indexer); route these
  `mul_mat`s to (a) hipBLASLt with per-(N,K,P) algo cache and f32 out, then (b) custom WMMA
  kernel with per-shape tiles (ref v4/v5/v6) and merged SE gate+up.
* **Effort**: L (loader/shadow + dispatch + 2 kernels). **Risk**: medium — +2.7 GB VRAM;
  numerics change (BF16 weights are *more* accurate than Q4_K, but accumulation order changes);
  must pass PPL/logit gates. Long-K small-N shapes need tail handling.
* **Files**: `src/llama-model.cpp` (shadow creation), `src/models/qwen4exp.cpp` (tensor use),
  `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat` dispatch), new
  `ggml/src/ggml-cuda/qwen4-dense-gemm.{cu,cuh}`, `ggml/src/ggml-cuda/CMakeLists.txt`
  (hipblaslt link), `ggml/src/ggml-cuda/fusion.cu` (SE merge).
* **Validate**: PPL wiki/shakespeare (16 chunks) delta < 0.3 %, greedy 128-token equality on
  long prompt, then the thermal A/B protocol.

### P2. HC down GEMM -> hipBLASLt (+ f32 output)
* **Op/shape**: `blk.*.hc_{attn,ffn}_down_inject` BF16 8192x260, P=1024, 632 calls, 346 ms/pass.
* **Expected**: 210-225 ms -> **win 120-135 ms (2.1-2.4 %)**, pp8192 +2-2.5 % (measured 1.65x in
  isolation).
* **Approach**: replace `cublasGemmEx` in `qwen4_hc_bf16_gemm` with a cached hipBLASLt call
  (desc per (N,K,P bucket), algo from heuristic + one-time timing validation, fall back to
  hipblasGemmEx on error); write f32 out to delete the following bf16->f32 convert (41 ms/pass).
* **Effort**: S-M. **Risk**: low-medium (new library dependency, algo validity per P bucket).
* **Files**: `ggml/src/ggml-cuda/dsv4-hc.cu`, `ggml/src/ggml-cuda/CMakeLists.txt`,
  `ggml/src/ggml-cuda/ggml-cuda.cu` (handle/context).
* **Validate**: bit-level vs current path is not possible (different accumulation); require
  PPL delta < 0.1 % and identical greedy output; then A/B median.

### P3. Router GEMM: F32 -> BF16 (or fold into MoE top-k)
* **Op/shape**: `blk.*.ffn_gate_inp.weight` F32 2048x256, 312 calls, 168 ms/pass at 2.0 TF/s.
* **Expected**: ~40-50 ms (BF16 30+ TF/s) -> **win ~120 ms (2.1 %)**, pp8192 +2 %.
* **Approach**: keep a BF16 copy of the 40 router weights (80 MB) created at load (or a one-time
  device-side conversion cache keyed by tensor), then BF16 GEMM; alternative is to fuse the
  router GEMM into `topk_moe` so logits never round-trip.
* **Effort**: M (loader) / M (fusion). **Risk**: low (logits precision; top-k margins are large).
* **Files**: `src/models/qwen4exp.cpp` (router build), `src/llama-model.cpp`,
  `ggml/src/ggml-cuda/topk-moe.cu`.
* **Validate**: identical top-8 expert selection over a 4k-token corpus + PPL gate.

### P4. HC up: fuse mix/combine into GEMM epilogue (or at least remove gate round-trip)
* **Ops**: HC up GEMM 131 ms + `qwen4_hc_pre_gated_bf16` 174 ms + silu/convert ~30 ms = ~335 ms.
* **Expected**: ~180-200 ms -> **win ~135-155 ms (2.4-2.7 %)**, pp8192 +2.5 %.
* **Approach**: port the `k_gemm_wmma` Epi=1 idea: permute the up-weight rows at load so one lane
  holds the 4 branch gates, do sigmoid/mix/mean in the epilogue, write only the [2048,P] mixed
  stream + BF16 gate for the residual path. Requires a custom GEMM (can reuse P1 kernel).
* **Effort**: M (given P1 kernel) / L standalone. **Risk**: medium (tile layout/permutation must
  be exact; HC is numerically sensitive).
* **Files**: new `ggml/src/ggml-cuda/qwen4-dense-gemm.cu`, `ggml/src/ggml-cuda/dsv4-hc.cu`,
  `src/models/qwen4exp.cpp` (fused op wiring), `ggml/src/ggml-cuda/fusion.cu`.
* **Validate**: bit-identical intermediate `mixed` vs current at P=1024; PPL delta < 0.1 %.

### P5. HC residual streams in BF16 (+ fold norm into the down GEMM)
* **Ops**: `qwen4_hc_post_stream_norm_f32` 411 ms + HC down input traffic.
* **Expected**: 411 -> 230-280 ms -> **win 130-180 ms (2.3-3.2 %)**, pp8192 +2.5-3 %.
* **Approach**: store the 4 hyper-connection streams as BF16 (halves R/Rhat read+write
  bandwidth; ref uses bf16 R), and/or normalize in the GEMM staging path (ref Epi=2; note their
  measurement found Epi=2 not worth it, so prefer bf16 streams first).
* **Effort**: L. **Risk**: high — touches the residual state everywhere and changes numerics;
  needs a full PPL/KLD gate and long-context regression.
* **Files**: `src/models/qwen4exp.cpp` (hc state dtype), `ggml/src/ggml-cuda/dsv4-hc.cu`,
  `ggml/src/ggml-cuda/{norm.cu,convert.cu}` BF16 variants.

### P6. Merge SE gate+up (quick win if P1 is delayed)
* **Op**: two 2048x512 MMQ calls per layer/chunk, 134 ms/pass.
* **Expected**: ~70 ms -> **win ~65 ms (1.1 %)**.
* **Approach**: concatenate the two Q4_K weights at load into a 2048x1024 tensor and emit one
  GEMM + GLU epilogue (llama.cpp already has MMQ GLU fusion support; the graph currently emits
  two separate `mul_mat`s because the weights are separate tensors).
* **Effort**: S-M. **Risk**: low (same quantization, per-column K order identical).
* **Files**: `src/models/qwen4exp.cpp` (`build_layer_ffn`), `ggml/src/ggml-cuda/fusion.cu`,
  `ggml/src/ggml-cuda/mmq.cu` (fused GLU path).

**Cumulative (P1-P5, conservative)**: 480+120+120+135+130 = 985 ms/pass = 17.2 % of kernel time
-> kernel 5.71 -> 4.73 s, pp8192 ~1400 -> ~1690 tok/s. With the WMMA variant of P1 and P4:
~1.15 s/pass -> ~1740 tok/s. That still leaves the reference at 2329 tok/s ahead; the remainder
is MoE MMQ (~1.05 s/pass), FlashAttention (435 ms), GDN (581 ms), glue (440 ms) and chunking.

**Not in this list (separate workstreams)**: MoE expert path (1.05 s/pass), FA, GDN kernels,
indexer, and the `-ub`/PREFILL_CHUNK policy.

---

## 7. Cross-check: why 5.71 s vs the quoted 12.4 s / 8.33 s

`llama-bench -r 1` performs one warmup pass and one measured pass, so an 8k profile trace of the
whole process contains **2 prefill passes**. Our trace: 11.43 s kernel / 2 = 5.71 s per pass,
matching `avg_ts 1370` (5.98 s wall). The task's "12.4 s kernel time" is the same 2-pass basis
(2 x ~6 s). The reference "8.33 s" is presumably also a 2-pass trace -> 4.17 s/pass (~1965
tok/s), while its end-to-end serve number (2329 tok/s, 3.5 s/pass) comes from a different path
and an 8192-token chunk. Always state the basis: **ours 11.43 s(2 passes) vs ref 8.33 s(2 passes)
= 1.37x kernel gap**, while serve-vs-llama-bench is 1.70x.

---

## 8. Validation protocol for any landed change

1. Two binaries: A = clean `02a8309` build, B = patched; no env switches for the delta.
2. 10 min idle after the last build (GPU `temp1_input` <= 46 C at start).
3. 3 rounds, order A/B then B/A then A/B; `llama-bench -p 8192 -n 0 -r 1 -ngl 999 -t 8
   -b 4096 -ub 1024 -fa on`; medians per arm; also pp16384 if the change can scale.
4. Quality gates: PPL on wiki.test.raw + shakespeare (16 chunks, f16 KV, fa on) delta <= 0.3 %
   for P1/P6, <= 0.1 % for P2/P3/P4; greedy 128-token equality on a long prompt; P5 additionally
   needs KLD and a 32k-context regression.
5. Abort if any run starts above 80 C or another process owns the GPU (`rocm-smi --showpids`).

---

## 9. Prototype attempt (item 5) — result and blocker

**Candidate tried (S effort, one line)**: force MMQ for Q6_K dense GEMMs, i.e. change
`mmq.cu` `case GGML_TYPE_Q6_K: return ne11 <= (... ? 128 : 256);` to `return true;`. This is the
cheap fix for the 14 Q6_K qkv layers (365 ms/pass in rocBLAS fallback).

**Outcome: not a win / not measurable cleanly.**
* First quick A/B (main build vs patched) ran while another session's GPU jobs were active;
  A measured 1159 tok/s and B 1006 tok/s, both far below the 1370-1400 baseline, and the two arms
  saw different co-tenant load (GPU 77-78 C, then 87-90 C). Those numbers are **invalid** and
  are not used.
* Directionally it agrees with upstream's heuristic (Q6_K MMQ is slower than dequant+hipBLAS at
  ne11 > 256 on this architecture), so the recommendation is **do not port** the heuristic flip.
  The real fix for those layers is P1 (explicit BF16 shadow + tuned GEMM), where 1.95 ms/call is
  available instead of 3.26 (measured in isolation).
* The mandatory 3-round medians protocol was **not completed**: at 19:21-19:22 another session
  started `qwenox-engine --serve` plus a full build and the GPU reached 90 C with multiple
  benchmark processes. I stopped my runs (PIDs killed by number, not pattern) rather than
  contribute to a thermal event. This measurement must be redone in step 2 on an idle box.

**Microbenchmark-validated prototype basis for P2**: the isolated hipBLASLt run (clean) shows
hc_down 0.223 -> 0.135 ms (1.65x) and hc_up 0.137 -> 0.153 ms (0.90x, do not port hc_up to Lt).
That is the evidence backing P2; the end-to-end delta still needs the thermal protocol.

---

## 10. Artifacts / repro

Remote:
* `llama-instr/` instrumented copy (no commits; main tree clean at `02a8309`).
* `results/dense-prof-8k/` — `dense.csv` (7 472 op records), `trace_kernel_trace.csv`
  (40 877 dispatches), `bench.csv`, `bench.log`.
* `/tmp/bench_hc_lt.cpp` — rocBLAS vs hipBLASLt microbenchmark.
* `results/dense-prof-ub/`, `results/dense-prof-quick/` — **contaminated, do not use**.

Workspace copy of this report: `/root/workspace/dense-path-plan.md`.
Aggregation scripts: `/root/workspace/dense-prof/{agg_dense.py,bench_hc_lt.cpp}`.

Repro of the inventory run:
```
out=$PWD/results/dense-prof-8k
GGML_CUDA_DISABLE_GRAPHS=1 QWEN4_DENSE_LOG=$out/dense.csv \
rocprofv3 --kernel-trace -f csv -o $out/trace -- \
  llama-instr/build-hip/bin/llama-bench -m /home/lide/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  -p 8192 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on -o csv
python3 agg_dense.py $out/dense.csv
```

---

## Appendix A — top kernels (two-pass totals)

| % | ms | dispatches | kernel |
|---:|---:|---:|---|
| 19.79 | 2261.7 | 1568 | mul_mat_q<Q4_K,32> |
| 14.11 | 1613.0 | 2880 | mul_mat_q<Q4_K,128> |
| 7.59 | 867.7 | 160 | flash_attn_ext_f16<256,256,16,8> |
| 7.19 | 822.0 | 1232 | qwen4_hc_post_stream_norm_f32 |
| 6.93 | 792.0 | 480 | gated_delta_net_cuda<128> |
| 5.86 | 670.2 | 1264 | Cijk ... MT128x128x32 (BBS) |
| 5.81 | 664.2 | 304 | mul_mat_q<Q6_K,32> |
| 5.09 | 581.3 | 224 | Cijk ... MT128x128x32 (HB) |
| 3.49 | 398.8 | 624 | moe_weighted_reduction_top8_f32 |
| 3.05 | 348.5 | 1264 | qwen4_hc_pre_gated_bf16 |
| 2.91 | 333.0 | 624 | Cijk ... SB_MT32x32x8 |
| 2.06 | 235.4 | 1264 | Cijk ... MT128x128x32 (GLVWA4) |
| 1.83 | 208.9 | 480 | ssm_conv_long_token_split_f32 |
| 1.41 | 161.3 | 466 | qwen4_gdn_rms_sigmoid_quantize |
| 1.04 | 119.0 | 2414 | quantize_mmq_q8_1 |
