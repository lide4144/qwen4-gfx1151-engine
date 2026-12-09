# Dense-path P5: HC normalized streams in bf16 — results

Tree: `llama.cpp` @ `4d24437` + uncommitted changes (5 files, see `git status`).
Binaries: patched `llama.cpp/build-hip`, pristine snapshot `llama-pristine-4d24437/build-hip`
(`git archive HEAD` at 4d24437, same cmake flags).
Date: 2026-12-06. Host: `lide-ROG-Flow-Z13-GZ302EA` (gfx1151).

## 1. What changed

The HC pipeline kept the *normalized* hyper-connection streams (`xn = rms_norm(S) * gamma`) in f32
from the fused post+norm kernel through the gated mix and the HC down projection. Every consumer
of that tensor wants bf16 anyway (the `hc_*_down_inject` weights are BF16), so f32 cost only DRAM:

* `qwen4_hc_post_stream_norm_f32` wrote the f32 stream **and** a bf16 copy for the down GEMM;
* `qwen4_hc_pre_gated_bf16` read the f32 stream (33.6 MB per ubatch at P=1024) to mix the 4 branches.

P5 keeps the stream in bf16 end to end:

1. `src/models/qwen4exp.cpp`: `xn` gets a `ggml_cast(..., BF16)` right after the gamma multiply
   (`LLAMA_HIP_QWEN4_HC_BF16_STREAMS`, default on). The head mixer (`il < 0`) keeps f32.
2. `ggml/src/ggml-cuda/fusion.cu`: the post+norm fusion absorbs the cast as a 6th node
   (`... DSV4_HC_POST, RMS_NORM, MUL, CPY`), so the f32 tensor is never materialised. The fusion
   range check now ignores a `GGML_OP_CPY` node's self-reference (`src[1] == itself`).
3. `ggml/src/ggml-cuda/dsv4-hc.cu`: the fused post+norm kernel writes the normalized stream as
   bf16 directly (f32 variant kept for the head/fallback) and drops the separate bf16 activation
   buffer; the gated-mix kernel and the generic `DSV4_HC_PRE` op read a bf16 `src[0]`.
4. `ggml/src/ggml-cuda/ggml-cuda.cu`: `DSV4_HC_PRE` `supports_op` accepts bf16 streams, and the now
   separate HC down `MUL_MAT` (bf16 x bf16) is routed to the cached hipBLASLt GEMM
   (`LLAMA_HIP_QWEN4_HC_DOWN_LT`, the P2 path) instead of rocBLAS.
5. `ggml/src/ggml.c`: the `DSV4_HC_PRE` constructor accepts a bf16 `src[0]`.

## 2. pp8192 A/B (counterbalanced A/B/B/A/A/B, no foreign GPU process)

`llama-bench -p 8192 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on`, GPU 54-57 C at start,
`foreign=0` for every run (`quick.csv`, `quick_window.log`).

| arm | tok/s | median |
|---|---|---|
| A pristine 4d24437 | 1504.34, 1500.62, 1502.55 | 1502.55 |
| B P5 | 1556.22, 1552.68, 1560.63 | **1556.22** |

Median **+3.57 %** (paired +3.45 / +3.47 / +3.87 %), i.e. 5.452 -> 5.264 s/pass (**-188 ms/pass**).

Attribution (`attrib.csv`, same protocol, B / switch-off / switch-off / B):

| arm | tok/s |
|---|---|
| B P5 (default) | 1558.83, 1560.69 (median 1559.76) |
| C patched + `LLAMA_HIP_QWEN4_HC_BF16_STREAMS=0` | 1506.84, 1506.46 (median 1506.65) |

P5 accounts for **+3.53 %**; the switch-off control matches the pristine arm (0.3 % = noise).

## 3. Kernel attribution (rocprofv3 --kernel-trace, per pass, same protocol)

| kernel | before (4d24437) | after (P5) | delta |
|---|---:|---:|---:|
| `qwen4_hc_post_stream_norm_f32` (618) | 416.2 ms | 271.2 ms (bf16 out) | **-145.0** |
| `qwen4_hc_pre_gated_bf16` (632) | 182.3 ms | 120.2 ms (bf16 x) | **-62.1** |
| `Cijk MT96x96x32_BSS` (HC down + misc, 931 -> 947) | 310.9 ms | 274.1 ms | -36.8 |
| `Cijk MT128x128x32_GLVWA8` (HC up, 632) | 117.1 ms | 135.6 ms | +18.5 |
| total kernel time | 5432.2 ms | 5302.3 ms | -129.9 |

The post-norm kernel drops 126 -> 92 MB per call (no f32 stream write, no separate bf16 copy); the
gated mix drops 42 -> 25 MB (bf16 stream read). The up-GEMM difference is run-to-run clock
variation (its operands are unchanged).

## 4. Parity

* PPL, wikitext-2 en + zh, 8 chunks x 2048, f16 KV, `-fa on` (`ppl.txt`):
  en 5.4141 -> **5.4188 (+0.087 %)**; zh 32.3328 -> **32.2883 (-0.138 %)**. Both reproduced
  exactly twice per arm. Well inside the measurement noise (+/-2.7 %).
* Greedy 64 tokens, temp 0, seed 42 (`*.gen`): en/zh/long (~1.7 k-token prefill)/code are **not
  byte-identical**; all four keep the same structure and content and differ only in near-tie word
  choices (e.g. "chilled ... wasted steam re-heating" vs "cooled ... wasted heat"; the code answer
  adds a ```python fence). Expected from the bf16 stream rounding; the PPL gate and the quality
  gate are the quantitative check.
* Long-prefill (>=1024 tokens) runs the same path and shows the same near-tie behaviour.

## 5. Memory

The compute buffer *decreases* by ~33.6 MB at `-ub 1024`: the f32 stream (33.6 MB) becomes bf16
(16.8 MB) and the separate bf16 activation copy (16.8 MB) is gone. No new weights or shadows.

## 6. Switches

* `LLAMA_HIP_QWEN4_HC_BF16_STREAMS=0`  disable P5 (f32 stream, old fusion path)
* `LLAMA_HIP_QWEN4_HC_DOWN_LT=0`        disable the hipBLASLt down-projection dispatch (P2)

## 7. Backend ops, decode and quality gate

* `test-backend-ops test -o DSV4_HC_PRE -b ROCm0`: **12/12 cases OK** (the op's CPU-reference
  comparison covers the f32 path; the bf16 stream path is the same kernel with a bf16 load).
  `-o MUL_MAT -p type_a=q4_K|q6_K|bf16 -b ROCm0`: 2/2 backends passed each (`backend.txt`).
  The fused post+norm and gated-mix paths are CUDA graph fusions, not ggml ops, so they are
  covered by the model-level gates below.
* Decode regression (`-p 512 -n 128 -r 3`, `tg.log`): tg128 38.454 -> 38.518 t/s (+0.2 %, no
  regression); pp512 1324.9 -> 1367.6 (+3.2 %).
* 32-case quality gate (llama-server, q8_0 KV, 131072 ctx): **patched 30/32**, baseline 30/32.
  Failures: `tools/translate_zh` (argument values differ) and `json/string_array`; both are the
  same gate-flaky cases the pristine/P2-P3-P6 arms failed.

## 8. P4 (HC up epilogue fusion): measured, not viable on this GPU

P4 asked for the gating epilogue (sigmoid/mix/mean) fused into the HC up GEMM so the P x 8192 gate
tensor never round-trips to DRAM. The tree has no custom BF16 GEMM, so that needs one. Measured on
the box before writing any in-tree code:

| item | measurement |
|---|---|
| rocBLAS BF16 8192x256x1024 (the up GEMM, isolated, P2/P1a scans) | 0.137 ms (31.4 TF/s) |
| same shape in-graph | 0.185-0.21 ms |
| gfx1151 WMMA BF16 (rocWMMA 2.2.1, correct kernel, LDS-tiled 16x16x16) peak | **10.8 TF/s at 1.66 GHz** (~82 MAC/cycle/SIMD) |
| best fused-epilogue WMMA kernel (128x64 tile, coalesced epilogue, 1e-7 exact) | 0.38 ms GEMM + ~0.2 ms epilogue = **0.58 ms/call** |
| current up GEMM + gated mix (after P5) | 0.21 + 0.19 = **0.40 ms/call** |

On gfx1151 (RDNA3.5) the WMMA instructions run at roughly the packed-FMA rate, so a hand-written
WMMA GEMM cannot reach rocBLAS's 31 TF/s; the reference engine's 24-38 TF/s must come from
packed/dot2 math at boost clocks, not from WMMA. Porting `k_gemm_wmma`'s Epi=1 structure would
therefore regress this shape. The remaining P4 upside (removing the 33.6 MB gate write+read) is
~0.16 ms/call = ~100 ms/pass, reachable only with a dot2c GEMM at rocBLAS speed. Not attempted in
this window; the prototype kernels are in `/tmp/hc_fused/` on the box (`t3.cpp` fused GEMM,
`mma_peak.cpp` WMMA peak).

## 9. Remaining work

* HC *residual* streams (S) in bf16 (the other half of the plan's P5): the combine kernel still
  reads and writes the 4 streams in f32 (~67 MB/pass of the remaining HC traffic). It also needs
  the RMSNorm gamma in bf16 (a gamma cast absorbed by the same fusion) and carries the
  accumulation risk over 80 combines; estimated another ~150-200 ms/pass.
* Custom dot2c (not WMMA) dense GEMM for the attn_q/attn_output/ssm_out shadows and for P4.
