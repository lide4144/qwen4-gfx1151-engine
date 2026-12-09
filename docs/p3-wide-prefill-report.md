# P3 — wide prefill chunk: diagnosis and the 8192-token fused-MoE cliff

Tree: `llama.cpp` @ `ab967b0` (tag `v2.5-last-row-skip`) + uncommitted changes below.
All numbers on the same box, gfx1151, Q4_K_M, `-b 8192/16384 -ub … -fa on`, cooled
(<55 °C at run start), one GPU job at a time.

## TL;DR

1. **The historical `ub1024 -> ub4096` non-MoE `+443 ms` no longer reproduces.**
   Kernel-sum at pp8192, `-ub 4096` vs `-ub 1024` (2 passes): MoE **-419 ms**,
   non-MoE **+887 ms** — but most of the non-MoE "growth" is a GDN kernel *path
   switch* that is neutral end-to-end (ABBA below), and HC is flat (855-867 ms).
   Wall clock at `ub4096` is already **~1-6 % faster** than `ub1536`.
2. **The real wide-chunk cliff is not MALL: it is a dispatch cap.**
   `ggml_cuda_moe_ffn_qwen4_supported()` rejects the fused op when
   `op->ne[1] > 8192`. At `-ub 16384` (pp16384) the graph falls back to
   `build_moe_ffn` -> `MUL_MAT_ID` MMQ: `mul_mat_q` 4.87 s + `mm_ids_helper` 2.48 s
   + `moe_weighted_reduction_top8` 0.87 s per 2 passes, total **23.2 s vs 16.5 s**
   (`-25 %` end-to-end, 1600 vs 2143 tok/s at 16K).
3. Raising that cap to **16384** (env `LLAMA_HIP_QWEN4_MOE_FFN_MAX_TOKENS`) restores
   `moe_lds` at 16K-token ubatches: **pp16384 2207 tok/s** (was 1600 with the
   fallback), 32K **+3.5 %**, 64K **+2.6 %**, 8K neutral (ABBA, same binary).
4. Already-present Gufo guard: the fused attention projection **already uses
   `GroupedRasterTile`** (`kGroupTiles = 4096/128` in `qwen4-attn-proj.cu`).
   Delayed-HC-residual is not needed for the measured bottleneck (HC is flat);
   `qwen4-dense-lds` is default-off.

## Stage 1 — where the time goes

### Method

* `rocprofv3 --kernel-trace` for `-p 8192 -ub 1024/1536/2048/4096`, one pass each,
  aggregated by kernel class (2 passes per trace normalised).
* A temporary per-op HIP-event profiler (`LLAMA_HIP_QWEN4_OP_PROF=1`, off by
  default, `GGML_CUDA_DISABLE_GRAPHS=1` for steady-state evals) attributing GPU
  time to graph nodes — it groups the hipBLASLt GEMMs into their owning op
  (`QWEN4_GDN_CONV`, `QWEN4_ATTN_PROJ`, `MOE_FFN_QWEN4`), which the kernel trace
  cannot do.

### Class table, pp8192, ms per pass (2-pass kernel sums / 2)

| class | ub1024 | ub1536 | ub2048 | ub4096 | 4096-1024 |
|---|---:|---:|---:|---:|---:|
| MoE | 1878 | 1709 | 1548 | 1459 | **-419** |
| hipBLASLt | 1689 | 1781 | 1669 | 1960 | +271 |
| GDN | 1146 | 1357 | 1715 | 1750 | **+604** |
| HC | 867 | 858 | 859 | 855 | -12 |
| attn/FA+QSA | 556 | 520 | 554 | 534 | -22 |
| MMQ | 546 | 552 | 517 | 538 | -7 |
| attn_proj | 257 | 253 | 273 | 332 | +75 |
| dense_lds | 238 | 224 | 252 | 212 | -27 |
| convert/quant | 167 | 180 | 196 | 212 | +45 |
| rms_norm | 132 | 127 | 128 | 122 | -10 |
| **total** | **7604** | **7699** | **7837** | **8073** | **+469** |

The GDN column is a **kernel-path switch**, not MALL thrash: at `n_tokens >= 2048`
`select_gdn_mma_path()` (RDNA3.5 branch, `gated-delta-net-mma.cu:445`) replaces
`gated_delta_net_cuda<128,...>` with `gdn_single<16,64,1>`. ABBA with
`LLAMA_HIP_QWEN4_GDN_MMA=0` (same binary):

| ub | MMA on | force AR | delta |
|---|---:|---:|---:|
| 4096 | 2221.5 (median) | 2212.3 | -0.4 % |
| 2048 | 2144.3 | 2159.8 | +0.7 % |

i.e. the switch is neutral at the wall; the kernel-trace delta is an artefact of
comparing different launches. (Kept as an env kill-switch, default unchanged.)

### Per-op steady state (HIP-event profiler), ms per 1k tokens, pp8192

| op | ub4096 | ub8192 | delta |
|---|---:|---:|---:|
| MoE | 88.9 | 85.8 | -3.5 % |
| GDN conv (projection+conv+silu) | 63.7 | 65.2 | +2.3 % |
| MUL_MAT (HC/dense) | 50.6 | 48.8 | -3.5 % |
| attention (QSA FA) | 36.4 | 28.9 | -21 % |
| attn_proj | 19.3 | 19.0 | ~0 |
| **total** | **270.1** | **258.8** | **-4.2 %** |

GPU busy time per token improves with ub, but the wall stays flat at 8K because
~40 % of each pass is host/allocator time outside the per-op brackets.

### The cliff: `op->ne[1] > 8192`

`ggml_cuda_moe_ffn_qwen4_supported()` (`moe-ffn-qwen4.cu:410`) has
`op->ne[1] < 128 || op->ne[1] > 8192` since the op was introduced (`fe13852`).
At pp16384 `-ub 16384` this rejects every layer, so `qwen4exp.cpp:1889`
(`if (!moe_out)`) builds the generic `build_moe_ffn` graph:

| kernel | ub8192 | ub16384 |
|---|---:|---:|
| `moe_lds_pair_q4k` / `moe_lds_down` | 2.3 s | 0 |
| `mul_mat_q<Q4_K>` (ids) | 0 | 4.87 s |
| `mm_ids_helper<8>` | 0 | 2.48 s |
| `moe_weighted_reduction_top8` | 0.23 s | 0.87 s |
| trace total (2 passes) | 16.5 s | 23.2 s |
| pp16384 wall | 2143 tok/s | **1600 tok/s** |

That is the +25 % "wide chunk is slower" cliff; it is a graph dispatch limit, not
RAM/MALL traffic. (0.5-1 s of the rest is the generic path's id sort/scatter and
the F32 `down_data` materialisation.)

## Stage 2 — changes (uncommitted, env-gated)

1. **`LLAMA_HIP_QWEN4_MOE_FFN_MAX_TOKENS` (default 16384)** —
   `ggml/src/ggml-cuda/moe-ffn-qwen4.cu:410`: the fused-op token cap is now
   `16384` instead of `8192`. At `<= 8192` nothing changes; above it the op stays
   on `moe_lds` instead of falling back to `MUL_MAT_ID`. Value-exact for the same
   path; the load-time FP32 LDS reference check is unchanged.
2. **`LLAMA_HIP_QWEN4_GDN_MMA=0` / `LLAMA_HIP_QWEN4_GDN_MMA_MIN=<n>`** —
   `gated-delta-net-mma.cu:445`. Rollback switch for the RDNA3.5 GDN MMA path
   (default still 2048 tokens). Measured neutral; useful for bisecting.
3. **`LLAMA_HIP_QWEN4_OP_PROF=1`** — temporary per-op HIP-event profiler in
   `ggml-cuda.cu` (+ `cudaEventCreate/ElapsedTime` aliases in `vendors/hip.h`).
   Off by default; cheap diagnostic replacement for rocprof on this box. Remove
   before upstreaming if unwanted.

Not changed: `attn_proj` already has the Gufo `GroupedRasterTile`; `qwen4-dense-lds`
(default off) still uses a plain grid; no delayed-HC merge — measurement shows HC is
flat and the MoE epilogue is already fused (v1.x).

## Speed (same binary, ABBA, medians)

| prompt | ub1536 (canonical) | ub16384 (new default) | ub32768 (fast preset) |
|---|---:|---:|---:|
| 8192 | 2193 | 2209.6 (**+0.8 %**) | – (one 8K batch) |
| 32768 | 2064 | 2135.7 (**+3.5 %**) | 2205.2 (**+6.8 %**) |
| 65536 | 2004 | 2056.8 (**+2.6 %**) | 2096.4 (**+4.6 %**) |

vs the canonical clean numbers in the task (`2155 / 2035 / 1980` at 8K/32K/64K):
ub16384 gives **+2.5 % / +5.0 % / +3.9 %**, ub32768 gives **+8.4 % / +5.9 %**
at 32K/64K. 64K is still below target: the remaining gap is attention/QSA, not
MoE/activation traffic.

`ub4096` (conservative, `-b 8192`) is +1.8 % at 32K / +0.7 % at 64K over `ub1536`
and needs ~1.3 GB less scratch; `ub8192` sits between 4096 and 16384.

Peak RSS: **16.1 GB** at pp65536 ub16384, **17.3 GB** at ub32768 (model mmap
included, 124 GB box). Note: `llama-perplexity -c 32768 -ub 32768` goes **OOM**
before any MoE kernel runs (it keeps logits for every token); that is a perplexity
tool limit, not a kernel fault — `llama-bench` pp65536 ub32768 is fine. Keep the
default at 16384 and use 32768 only for `llama-bench`-style prefill throughput.

## Quality

| check | result |
|---|---|
| PPL en, 16K, `ub512 -> ub16384` | 5.7792 -> 5.7849 (**+0.10 %**, 1σ 1.4 %) |
| PPL zh, 16K | 12.3778 -> 12.4225 (**+0.36 %**, 1σ 1.7 %) |
| PPL en, 32K | 6.8879 -> 6.8873 (**-0.01 %**) |
| 32-case gate (llama-server, ub512) | **31/32** (tools 12/12, json 7/8, code 8/8, needle 4/4); only `json/string_array`, the same pristine failure. AR decode measured 42.0 tok/s during the gate |
| AR/MTP decode | unaffected by construction: the changed cap only applies at `n_tokens > 8192`; decode stays on `n_tokens=1` (`gated_delta_net` AR path at <2048 tokens, as before) |

## Remaining work

* `ub32768` already measured (32K +6.8 %, 64K +4.6 %) but needs a logits-memory
  guard for `llama-perplexity`-style consumers (OOM above) and a check of the
  F32 residual/compute-buffer peak (17.3 GB RSS here); promote only with a
  gate run at ub32768 (`llama-server` keeps ub512 for the canonical gate).
* 64K is attention/indexer dominated (~0.9 s of a 2.9 s ubatch at ub16384); the
  wide-chunk work cannot move it — that is P0/P1 territory.
* `GroupedRasterTile` for `qwen4-dense-lds` + `half_stride = cols + 32` (Gufo
  `executor.cpp:3408`) if `SE_LDS`/`ATTN_OUT_LDS` are ever defaulted on; today
  they are parity, not wins.
* Delayed HC residual merge is not justified by these measurements (HC is 855 ms
  flat, and the MoE epilogue already absorbs the shared expert); revisit only if
  ub > 16K becomes the target.
