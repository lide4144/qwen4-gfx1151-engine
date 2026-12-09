# QSA sparse attention for Qwen4-35B-A3B on gfx1151 — Phase 1

Status: **Phase 1 complete, no llama.cpp changes landed.** All instrumentation
lives in a scratch worktree (`llama-qsa-instr`) and the probe lives in
`qsa-probe/`. Recommendation: **go** (see §6).

Box: `lide@100.85.52.102`, gfx1151 / Ryzen AI Max+ 395, ROCm 10.0,
model `Qwen4-35B-A3B-Q4_K_M.gguf`. Main fork HEAD `bd2ede2`; the existing
`build-hip` binary is `2385f31` (Q8 i4r loader commit only, identical Qwen4
graph path). All measurements below on that binary.

---

## TL;DR

1. **Qwen4 is natively a sparse-attention model.** The GGUF says
   `indexer.top_k = 2048` cells, `compress_ratios = 4` on layers
   `3,7,...,39` (10 of 40), indexer `4 heads x 128`. llama.cpp already
   implements the *exact* QSA selection — but it evaluates the selection as a
   dense `[n_kv, n_tokens]` mask, so attention still costs `O(n_kv^2)` and the
   mask itself is `2*n_kv*n_tokens` bytes per layer per ubatch.
2. **Long context is attention-bound.** FlashAttention is ~12 % of the 8K
   prefill and grows to **25 %** at 32K and **48 %** of the prefill wall time
   at 64K; indexer + selection add ~2-4 %, so the QSA path is ~30 % at 32K and
   ~53 % at 64K. At 128K it is ~61 %. The measured curve is
   1490 / 1321 / 1113 / 861 / 634 tok/s (8K → 128K, prefill only).
3. **The native top-512-block selection is highly local.** At 64K each token
   picks 512 of 16384 pools (3.12 %); the union over just **4 consecutive
   queries** is **759 pools (1.57x the budget)**, i.e. **9.26 % of the dense
   KV work** — the reference engine's 4-token union granularity is the right
   choice. Union over 8/16 tokens costs 13.1 % / 17.7 %.
4. **Projected with the real profile:** 32K ~1.41k tok/s (+26 %), 64K
   ~1.49k tok/s (+73 %), 128K ~1.46k tok/s (+130 %). Long-context throughput
   converges to the 8K rate (~1.5k), which is the ceiling while the dense/MoE
   path is unchanged. The reference engine's 64K ~2.46k still needs its faster
   dense GEMM path (~1.8x ours); this work does not address that.
5. **Quality risk is low by construction**: the sparse kernel computes the
   same selected cells that the current mask computes. This is not an
   approximation of dense attention; it is the model's native sparse
   attention, already the semantics llama.cpp uses today.

---

## 1. Architecture: what the model expects and what llama.cpp does

### 1.1 Model metadata (from the GGUF)

| key | value |
|---|---|
| `block_count` | 40 |
| `attention.head_count` / `head_count_kv` | 16 / 2 (GQA 8:1) |
| `embedding_length` / head dim | 2048 / 128 |
| `attention.indexer.head_count` | 4 |
| `attention.indexer.key_length` | 128 |
| `attention.indexer.top_k` | **2048 cells** |
| `attention.compress_ratios` | 0 everywhere except **4** on layers 3,7,11,...,39 (10 layers) |
| experts | 256, top-8, ffn 512 |

So QSA is **per-layer**, not shared: every one of the 10 full-attention layers
has its own small indexer (`index_q_proj`, `index_k_proj`, `index_q_norm`,
`index_k_norm`, created at `src/models/qwen4exp.cpp:277-281`). The indexer
cache is a separate KV cache (`llama_memory_hybrid_idx`, `src/llama-memory-hybrid-idx.{h,cpp}`)
that tracks the attention cache cell-for-cell (`qwen4exp.cpp:488-495`).

Indexer key layout per cell: `raw key | pooled key` (2 x 128 values,
`indexer_kpool_row = 2`, `qwen4exp.cpp:83`). A *pool* is 4 consecutive cells
(`compress_ratio`), i.e. 4 tokens in sequence order. The pooled key is the mean
of the 4 raw keys, RMS-normed and RoPE-rotated to the position of the pool's
first member; the pooled key lives in the cache row of the block's last member
(`llama-memory-hybrid-idx.cpp`, `set_input_kpool`, pools/`rep` logic around
line 900).

### 1.2 Selection

`llama_model_qwen4exp::graph::build_qsa_sel` (`src/models/qwen4exp.cpp:840`)
builds, per layer and per ubatch:

1. `index_k_proj` on the layer input -> raw 128-d key, written into the
   indexer cache together with a zero pooled half (`cpy_k`, line 861).
2. Re-pool the blocks this ubatch completes/regroups (mean of 4, RMS norm,
   RoPE) and scatter into the persistent pooled slots (lines 869-889).
3. `index_q_proj` -> `index_q_norm` -> RoPE (lines 892-894).
4. `ggml_lightning_indexer(q, pooled, weights, pool_mask)` -> scores
   `[n_pool, n_tokens]` F32 (line 901). The lightning-indexer kernel supports
   4 heads on CUDA/ROCm (`ggml/src/ggml-cuda/lightning-indexer.cu`,
   `..._supported`, `neq1 == 4` case).
5. `ggml_top_k(score, n_top_pool)` -> **`top_k` `[512, n_tokens]` I32 on
   device** (`n_top_pool = min(n_pool, 2048/4)`).
6. The selected cells are materialised as a **dense mask**:
   - fast path `ggml_top_k_mask` (`ggml/src/ggml-cuda/top-k-mask.cu`,
     `ggml_cuda_op_top_k_mask`): fill row with `-inf`, scatter `0` for the
     4 cells of each picked pool plus the up-to-3 tail cells;
   - fallback: `set_rows`/`get_rows` composition (`qwen4exp.cpp:923-974`).
   The result is `sel` `[n_kv, n_tokens]` F16 (F32 if FA is off).

The visibility/causality filter is built on the host in
`set_input_kpool` (`llama-memory-hybrid-idx.cpp:750-1003`): a pool is visible
to a token iff it belongs to the token's sequence and ends at or before it
(`pool_mask`, F16, filled on host, uploaded as a graph input). This is why the
selected set can never contain future tokens and why the mask path does not
need the normal causal `kq_mask`.

### 1.3 Attention (the current dense-mask path)

`build_attn_qsa` (`qwen4exp.cpp:978`) is called from `build_layer_attn`
(`qwen4exp.cpp:1037`, branch at 1093-1096 when `sel != nullptr`). It:

- rotates q/k/v for the quantized-cache convention (Hadamard) and stores k/v;
- reads the whole K/V cache view `[head_dim, n_head_kv, n_kv, n_stream]`;
- reshapes `sel` to the stream layout and passes it to `build_attn_mha`
  (`src/llama-graph.cpp:3197`) as the `kq_mask`;
- `build_attn_mha` lowers to `ggml_flash_attn_ext` over the **entire**
  `n_kv`, with `n_kv_max` and the mask. Selected cells have mask 0, the rest
  `-inf`.

So *semantically* the model is already sparse; *computationally* it is dense:
`O(n_tokens * n_kv)` QK/PV plus `O(n_kv*n_tokens)` mask bytes, every one of
the 10 layers.

### 1.4 Prefill batching

Prefill is chunked into ubatches (`-ub 1024`): each decode call runs the whole
40-layer graph for 1024 tokens against the KV cache accumulated so far. The
cache grows monotonically; for ubatch `u` the attention is over
`n_kv = (u+1)*1024` cells. `sel`/`top_k`/`kq_mask` are rebuilt per ubatch.
FA is launched as 2 kernels per layer-ubatch on gfx1151 (2-Q-subtile split),
which is why the 32K trace has 640 `flash_attn_ext` calls for 32 ubatches x
10 layers.

**Answer to the phase-1 questions:**

- *Is there a QSA indexer already?* Yes — fully implemented upstream
  (base commit `59b7165`, llama.cpp b12973), per-layer, with a separate indexer
  cache. Our fork did not add it; it only added perf kernels around it.
- *Does the model expect sparse attention natively?* Yes. `top_k=2048` and
  `compress_ratio=4` are model metadata, and the reference engine implements
  the same "512 complete 4-token blocks + tail" rule.
- *How does llama.cpp compute attention at prefill?* Chunked FA over the full
  growing cache with a full-size sparse mask; there is no block skipping and no
  compacted KV.

---

## 2. Long-context profile

### 2.1 Prefill curve

`llama-bench -p <N> -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on`,
single run per point. The box's ACPI platform profile was set to **balanced**
for thermal safety (the 128K run reached 91 C edge at the default
`performance` profile and was aborted). Balanced costs ~5-7 % versus the
standing performance-profile numbers (pp8192 1571-1606, pp16384 ~1360).

| ctx | tok/s (balanced) | time / pass | notes |
|---|---:|---:|---|
| 8192 | 1490 | 5.50 s | performance profile: 1571-1606 |
| 16384 | 1321 | 12.40 s | performance profile: ~1360 |
| 32768 | 1113 | 29.44 s | |
| 65536 | 861 | 76.1 s | |
| 131072 | 634 | 206.8 s | |

Scaling: 16K->32K -15.7 %, 32K->64K -22.7 %, 64K->128K -26.4 %. The curve is
clearly super-linear; a pure GEMM (linear) workload would be flat per token.

### 2.2 Kernel shares (rocprofv3 `--kernel-trace`, one pass, `--no-warmup`)

Kernel time (share of total kernel time). The FA row also gives its share of
the *unprofiled* prefill wall time in brackets — that is the number used for
the speed projection. At 8K the profiler adds ~80 % overhead spread over 19k
launches, so the 8K kernel-share column is indicative only; the FA kernel time
itself is reliable (160 launches).

| category | 8K | 32K | 64K |
|---|---:|---:|---:|
| flash attention (`flash_attn_ext_f16`) | 0.648 s (6.5 %) **[~12 % wall]** | 7.414 s (26.9 %) **[25.2 % wall]** | 36.25 s (44.3 %) **[47.6 % wall]** |
| indexer (`lightning_indexer_kernel_tile`) | 0.089 s (0.9 %) | 0.541 s (2.0 %) | 2.537 s (3.1 %) |
| selection/mask (`top_k_radix_*`, `top_k_mask`, `set_rows`) | 0.130 s (1.3 %) | 0.336 s (1.2 %) | 1.448 s (1.8 %) |
| **QSA subtotal** | **0.867 s (8.7 %)** | **8.291 s (30.0 %)** | **40.235 s (49.2 %)** |
| GEMM (`mul_mat_q`, `Cijk_*`, dequant) | 6.44 s (64.5 %) | ~11.0 s (~40 %) | 27.5 s (33.6 %) |
| GDN | 0.85 s (8.5 %) | 2.44 s (8.9 %) | 5.50 s (6.7 %) |
| HC | 0.72 s (7.2 %) | 1.85 s (6.7 %) | 3.85 s (4.7 %) |
| convert/copy/glue | 0.70 s (7.0 %) | 1.10 s (4.0 %) | 2.29 s (2.8 %) |
| MoE reduce | 0.22 s (2.2 %) | 0.81 s (2.9 %) | 1.67 s (2.0 %) |
| total kernel time | 9.99 s | 27.6 s | 81.8 s |
| prefill wall time (llama-bench) | 5.50 s | 29.44 s | 76.1 s |

Growth: FA grows **11.4x** from 8K to 32K (4x tokens) and **4.9x** from 32K to
64K (2x tokens) — quadratic, as expected. Indexer+selection grows **6.1x** from
8K to 32K and **4.7x** from 32K to 64K because the score matrix is
`n_pool x n_tokens` (also quadratic, but ~1/10 of FA's cost at 64K). At 128K
the QSA path is ~61 % of wall time: FA ~126 s of 207 s, extrapolated from the
64K share and the measured 128K wall (the 128K indexer+selection is ~16 s, ~8 %).

**Where the cost explodes:** the dense mask FA. Every token pays for all
`n_kv` cells, while the model's own selection keeps only 2048 cells
(6.25 % at 32K, 3.12 % at 64K, 1.56 % at 128K).

---

## 3. Sparse design

### 3.1 Granularity: 4-token union

The kernel cannot use one union for a whole 1024-token ubatch: at 64K the
union over 128 queries is 3248 pools = 39.6 % of dense, which would destroy
most of the win. The measured trade-off (real indexer, all 10 layers averaged):

| union tile (queries) | 32K union pools | 32K dense work | 64K union pools | 64K dense work |
|---:|---:|---:|---:|---:|
| 1 (per token) | 512 | 6.25 % | 512 | 3.12 % |
| **4** | **616.5** | **15.05 %** | **759.0** | **9.26 %** |
| 8 | 807.8 | 19.72 % | 1075.3 | 13.12 % |
| 16 | 1006.5 | 24.56 % | 1450.1 | 17.70 % |
| 32 | 1222.9 | 29.83 % | 1887.9 | 23.03 % |
| 128 | 1995.7 | 48.53 % | 3247.6 | 39.57 % |

(4-token union at the *end* of the sequence: 765.7 / 12.46 % at 32K,
902.4 / 7.34 % at 64K.) This reproduces the reference engine's numbers — it
groups 4 tokens per block and reports "union overlap ~2/3, gather ~1/3".

Design choice: **TQ = 4 queries per union**, exactly the indexer pool size.
The union is still a *superset* of each query's selection, so the per-query
mask keeps the result exact.

### 3.2 Data flow (all device-side)

```
top_k      [512, n_tokens] I32   (already on device from build_qsa_sel)
pool_idxs  [4, n_pool]     I32   (host-filled graph input, uploaded)
tail_idxs  [3, n_tokens]   I32   (host-filled graph input, uploaded)
                     |
                     v
        GGML_OP_QSA_UNION  (new, CUDA/HIP kernel)
        per (stream, 4-token tile):
          - merge the 4 sorted top_k lists + tails -> union pool ids
          - write union[ntile][U_max] I32 (sorted), U[ntile] I32
          - write per-query bitmask [ntile][4][U_max/64] u64
                     |
                     v
        GGML_OP_FLASH_ATTN_EXT_QSA  (new kernel)
        block = (tile, KV head); warps = query heads of that KV head
        for each union pool: load 4 K rows, 4 queries x QK, per-query
        membership test, online softmax, 4 V rows; causal handled by the
        indexer visibility (no future pools), tail cells appended.
```

Why a new op rather than reusing `flash_attn_ext`: the existing kernel assumes
one K/V tensor shared by all queries in a stream. QSA needs a *different union
per 4-query tile*. A batched/per-tile gather inside the FA kernel is the only
way to keep K/V traffic proportional to the union.

The selection buffer is device-side from start to finish (`top_k` is already
produced by a GPU kernel); no host round-trip, so the CUDA/HIP graph stays
valid and capture-safe.

### 3.3 Budget / block size

- Block = indexer pool = 4 cells (fixed by `compress_ratio` in the GGUF).
- Budget = `indexer_top_k = 2048` cells = 512 pools (native, no change).
- Union bound: `U_max = 4 * 512 = 2048` pools worst case (4 queries with
  disjoint selections). Measured p90 is 1256 at 64K, max 1548 in the dump;
  2048 is a safe compile-time bound (8 KiB per tile I32).
- At 128K: `ceil(131072/4) = 32768` tiles x 8 KiB = 268 MiB if the whole
  union list is materialised for the layer. This is transient and can be
  reduced by processing the ubatch in tiles inside the union op; the current
  KV cache at 128K is only ~1.34 GiB (10 layers x 2 KV heads x 128 x 2 x 2 B),
  so 268 MiB is acceptable but worth noting.

### 3.4 Why this should be quality-neutral

Current path: softmax over cells with mask 0 (selected + tail), everything
else `-inf`. Sparse path: softmax over exactly those same cells (union is
masked per query). Difference is floating-point summation order only.
There is no top-k approximation being introduced: the selection is the
model's own, already used by the baseline.

The only ways to lose quality are implementation bugs or an intentional
budget reduction (e.g. 256 pools). Phase 2 can test a smaller budget as a
speed/quality knob; Phase 1 does not.

---

## 4. Prototype: `qsa-probe/`

```
qsa-probe/
  instr/apply_qsa_dump.py       scratch-build instrumentation (top-k dump)
  analysis/analyze_selection.py union/overlap statistics from dumps
  analysis/analyze_trace.py     rocprof CSV -> category shares
  bench/qsa_bench.cpp           standalone HIP dense-vs-sparse FA microbench
  bench/qsa_bench               compiled gfx1151 binary
  results/                      raw measurement JSON/logs
```

### 4.1 Instrumentation (scratch only)

`llama.cpp` is untouched. `llama-qsa-instr` is `git worktree add` of HEAD +
one helper in `ggml/src/ggml-cuda/ggml-cuda.cu`: after `GGML_OP_TOP_K`, if
`QSA_DUMP_DIR` is set, stream-sync and write `top_k` to a binary file
(header `{n_top, n_tokens}` + I32 payload). Two lessons:

- the backend may run under HIP graph capture, so a host copy must be preceded
  by `cudaStreamSynchronize(ctx.stream())` **and** graphs must be disabled
  (`GGML_CUDA_DISABLE_GRAPHS=1`), otherwise the buffer is overwritten by later
  nodes and you dump float score bits (first attempt);
- early ubatches have `n_top = min(n_pool, 512)`, so files have variable width
  and the analysis pads them.

### 4.2 Real indexer statistics

Dumps: 32K and 64K prompts, one pass each, 10 layers, single sequence.
Numbers are averages over all 10 layers; "dense work" = union-pool count /
visible-pool count for the tile (the same factor applies to QK, PV and K/V
traffic).

| metric | 32K | 64K |
|---|---:|---:|
| visible pools at end | 8192 | 16384 |
| picks per token (valid) | 512 (6.25 %) | 512 (3.12 %) |
| union pools, 4-token tile | 616.5 (1.31x budget) | 759.0 (1.57x) |
| union / dense work, 4-token | **15.05 %** | **9.26 %** |
| union / dense work, 8-token | 19.72 % | 13.12 % |
| union / dense work, 16-token | 24.56 % | 17.70 % |
| Jaccard, adjacent tokens | 0.282 | 0.218 |
| Jaccard, stride 64 | 0.141 | 0.101 |

The low Jaccard is why a per-token union would be wasteful and why the
4-token tile is the sweet spot: 4 x 512 = 2048 picks collapse to 616-759
unique pools (2.7-3.3x compression).

"Recall" in the usual sparse-attention sense is **1.0 by construction** here:
the sparse kernel keeps exactly the cells the model's own indexer selected
(the same set the current mask keeps), so there is no recall/quality trade to
measure. The meaningful cost metric is the union overhead above. What is not
verified in Phase 1 is whether the indexer's *choice* is good (it is the
model's native choice, already used by the 31/32 baseline); that is a property
of the model, not of this optimisation.

Extrapolation to 128K (union/dense ratio scales ~`n^-0.6` between 32K and
64K): **~5.5-6 %**. This is the number used in §5.

### 4.3 Dense vs sparse FA microbench

`hipcc -O3 -std=c++17 --offload-arch=gfx1151 -o qsa_bench qsa_bench.cpp`.
Shapes: 16 q heads, 2 KV heads, dim 128, f16, 4 queries per tile, real union
sizes from the dump. One kernel is dense (all visible cells), one iterates the
union with a per-query bitmask. Both use the same flash body, so the ratio is
meaningful; absolute times are not (the microbench has 16x K/V re-read because
each q head block reads its own K/V, while production FA uses much larger
query tiles).

| ctx | U (pools) | dense | sparse | time ratio | key ratio |
|---|---:|---:|---:|---:|---:|
| 32K | 617 | 5.82 ms | 0.725 ms | 0.125 | 14.7 % |
| 64K | 759 | 27.25 ms | 0.889 ms | 0.033 | 9.2 % |
| 128K | 900 | 54.17 ms | 2.17 ms | 0.040 | 5.5 % |

Sparse time is nearly flat in context (0.73 -> 2.2 ms) while dense grows
quadratically. This is the expected shape of the win.

Negative result: the "shared K/V via LDS" variant (one block per tile/KV head,
8 warps sharing staged K/V) was **slower** (3.9 ms vs 2.5 ms at 32K): the
re-reads hit the 32 MB Infinity Cache / L2, so the per-pool block barriers cost
more than the saved traffic. A production kernel should not copy the reference
engine's staging blindly; profile LDS vs direct reads on gfx1151.

### 4.4 Projected throughput

Anchored on the unprofiled wall time, with the rocprof *share* (kernel times
under rocprof are inflated; only shares are used), and a +20 % overhead on the
sparse FA for union build, per-query masking and tail handling:

| ctx | wall | FA share | FA time | union/dense | sparse FA | new wall | tok/s | speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 29.4 s | 25.2 % | 7.41 s | 15.05 % | 1.34 s | 23.3 s | **1406** | **+26 %** |
| 64K | 76.1 s | 47.6 % | 36.25 s | 9.26 % | 4.03 s | 43.9 s | **1493** | **+73 %** |
| 128K | 206.8 s | ~61 % | 126 s | ~5.8 % | 8.8 s | 89.6 s | **1463** | **+130 %** |

At 128K the indexer/selection (~8 %, ~16 s) becomes the second-largest
QSA cost; it is not removed by this work. Even so, long-context throughput
converges to ~1.4-1.5k tok/s, i.e. the 8K rate, which is the ceiling while
the dense/MoE path itself is unchanged.

---

## 5. Integration plan for llama.cpp

### 5.1 Files / functions

| file | change |
|---|---|
| `ggml/include/ggml.h`, `ggml/src/ggml.c` | new ops `GGML_OP_QSA_UNION`, `GGML_OP_FLASH_ATTN_EXT_QSA`; constructors; op names |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | dispatch; `ggml_cuda_op_supports` cases |
| **new** `ggml/src/ggml-cuda/qsa-union.cu/.cuh` | union builder kernel (merge 4 sorted lists + tail, bitmask) |
| **new** `ggml/src/ggml-cuda/fattn-qsa.cu/.cuh` | sparse FA kernel, gfx1151-gated |
| `ggml/src/ggml-cuda/CMakeLists.txt` | new sources |
| `src/models/qwen4exp.cpp` | `build_qsa_sel` (840): return a struct with `sel` + device `top_k`/`pool_idxs`/`tail_idxs`; new `build_qsa_union`; `build_attn_qsa` (978): branch to the new op; `build_layer_attn` (1037): env gate + fallback |
| `src/llama-cparams.h`, `src/llama-context.cpp` | `cparams.qsa_sparse` resolved from env (pattern: `cparams.auto_ftkm` / `fused_top_k_mask` at `llama-context.cpp:713-718`) |
| `src/llama-graph.{h,cpp}` | only if the op needs graph-level shape checks; `build_attn_mha` (3197) stays the dense path |
| `src/llama-model.cpp` | reject the sparse path when indexer tensors / `indexer_top_k` are absent (already validated at load, `qwen4exp.cpp:58-85`) |

No change to `llama-memory-hybrid-idx.cpp` is required: `pool_idxs`,
`tail_idxs`, `pool_mask` are already graph inputs and are uploaded to the
device before compute. `top_k` is already a device tensor.

### 5.2 Keeping the graph valid (data-dependent selection)

- Selection is **already data-dependent and on-device** (`top_k` is produced
  by `GGML_OP_TOP_K` on the GPU). Do not move it to host.
- The union builder is a normal graph node: device in, device out. No
  `llama_synchronize`, no host scalar (`n_sel` is compile-time
  `4*U_max`), so HIP graph capture and the scheduler stay valid.
- Shape stability: allocate `U_max=2048` slots per tile and carry a runtime
  `U[ntile]`; pad unused slots (never read). The FA kernel loops `pi < U`.
- `n_tokens` per ubatch is already a graph parameter; the number of tiles is
  `ceil(n_tokens/4)`. The last tile is padded (tokens beyond `n_tokens` get
  `-inf`), exactly like the mask path pads rows.

### 5.3 Fallbacks (v1)

Use dense mask when any of:
- `LLAMA_QWEN4_QSA_SPARSE` unset (default **off**);
- decode (`n_tokens == 1`) — keep the current path; a sparse decode kernel is
  a separate win, not Phase 1;
- `n_kv < 8192` (sparse overhead not worth it; measured union ratio is high
  for short contexts);
- KV cache type other than F16/BF16 (Q8/Q4 cache), or FA off;
- more than one sequence stream in the ubatch (v1 restriction; the union
  builder must tile per stream and per sequence — implement it, but validate
  separately);
- MTP/draft context (separate ubatch shapes).

The env gate should also expose a budget override
(`LLAMA_QWEN4_QSA_TOPK=1024`) for experiments, defaulting to the GGUF value.

### 5.4 Quality validation

Because the selection is unchanged, the bar is "same as dense mask, within
numerical noise":

1. **Op-level parity**: random Q/K/V + random selections; compare sparse FA
   against the existing dense-mask FA. Target max abs diff < 2e-3 (f16) and
   relative L2 < 1e-3. Include: all-masked query, single selected pool,
   tail-only, `U=1`, full-union (dense-equivalent), multi-stream.
2. **Backend-ops tests** (`tests/test-backend-ops`) for the new ops, CPU
   reference vs HIP.
3. **PPL**: WikiText-2 en + zh, 8 x 2048, f16 KV, `-fa on`, compare
   `LLAMA_QWEN4_QSA_SPARSE=0/1` on the same binary. Accept |ΔPPL| < 0.1 %.
4. **Needle**: the existing 4-case suite (up to 131072). All 4 must pass; this
   is the test that would catch a wrong union/tail/stream.
5. **Quality gate**: 31/32 (the known `json/string_array` failure is in the
   pristine baseline too); no new failures.
6. **Long-context greedy parity**: 64K prompt, compare first 128 greedy
   tokens dense vs sparse; expect identical or near-tie-only differences
   (the HC-up fusion precedent used this method).

### 5.5 Risks

| risk | severity | mitigation |
|---|---|---|
| Kernel complexity (per-query mask + union + tail + streams) | high | build the union op first and validate it against the mask (`sel` reconstruction) before writing FA |
| Numerical drift from online-softmax order | low | op parity + PPL + needle; f32 accumulation |
| LDS/occupancy on gfx1151 (128-d f16, 4 queries) | medium | start from the existing `fattn-mma-f16` gfx11 path; profile LDS vs direct reads (see negative result in §4.3) |
| Union buffer memory at 128K (268 MiB) | low | tile the ubatch inside the union op / reuse a per-ubatch buffer |
| HIP graph capture with data-dependent sizes | medium | fixed `U_max`, runtime counts; keep everything device-side |
| Multi-seq prefill | medium | v1 gate to single stream; add per-stream tiling later |
| Indexer cost at 128K (~8 %) | medium | separate phase: chunked indexer + MALL-aware partitioning (reference commit `3cd12890`), do not block sparse FA on it |
| Regression on short prompts | low | env off by default; `n_kv < 8192` fallback |

### 5.6 Effort

- Union builder + graph plumbing: **3-5 days**
- Sparse FA kernel (gfx1151, f16 KV, 4-token tiles, per-query mask, tails,
  streams) + tuning: **2-3 weeks**
- Fallbacks / env / op tests: **3-5 days**
- Quality + long-context validation + docs: **1 week**
- **Total: ~4-6 weeks** for one engineer familiar with the fork (3-4 weeks if
  the reference kernel's layout lessons are reused, without copying code).

---

## 6. Go / no-go

**Go.** The conditions that would have made this a no-go are not present:

- the model is natively sparse (`top_k=2048`, ratio 4) and llama.cpp already
  implements the exact selection, so this is not a quality gamble;
- attention is 25 % of 32K and 48 % of 64K prefill and grows quadratically —
  the roofline says removing it is worth +26 % / +73 % / +130 %;
- the 4-token union measured with the real indexer is 1.3-1.6x the budget
  (9-15 % of dense), matching the reference engine's design;
- there is a working reference on the same box at 64K 2460 tok/s, proving the
  kernel is implementable on gfx1151.

The main cost is kernel engineering, not research. Recommended sequencing:
(1) union op + parity harness, (2) sparse FA kernel for single-stream f16
prefill, (3) long-context validation, (4) decode + multi-stream, (5) indexer
long-context optimisation.

---

## 7. Reproduction

```bash
# 1) selection dump (scratch worktree, never the main fork)
cd llama.cpp && git worktree add --detach ../llama-qsa-instr HEAD
cd ../llama-qsa-instr && python3 ../qsa-probe/instr/apply_qsa_dump.py .
cmake -B build-hip -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-hip --target llama-bench -j 24

QSA_DUMP_DIR=/tmp/qsa-dump32 GGML_CUDA_DISABLE_GRAPHS=1 \
  ./build-hip/bin/llama-bench -m .../Qwen4-35B-A3B-Q4_K_M.gguf \
  -p 32768 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on --no-warmup

python3 qsa-probe/analysis/analyze_selection.py /tmp/qsa-dump32 --tokens 32768 --json sel32.json

# 2) profile
rocprofv3 --kernel-trace -f csv -d /tmp/prof32 -- \
  ./build-hip/bin/llama-bench -m ... -p 32768 -n 0 -r 1 -ngl 999 -t 8 \
  -b 4096 -ub 1024 -fa on --no-warmup
python3 qsa-probe/analysis/analyze_trace.py /tmp/prof32/**/…_kernel_trace.csv

# 3) microbench
cd qsa-probe/bench
hipcc -O3 -std=c++17 --offload-arch=gfx1151 -o qsa_bench qsa_bench.cpp
LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:/opt/rocm/lib \
  ./qsa_bench --n 65536 --union 759 --samples 32 --reps 3
```

GPU safety: all runs used the `balanced` ACPI profile; 64K/128K stayed at
76-79 C (rocm-smi edge), fan max. The 128K run at the `performance` profile hit
91 C and was killed; it is not included.

## 8. Artifacts

- `qsa-probe/instr/apply_qsa_dump.py`
- `qsa-probe/analysis/analyze_selection.py`, `analyze_trace.py`
- `qsa-probe/bench/qsa_bench.cpp` (+ compiled binary on the box)
- `qsa-probe/results/{8192,16384,32768,65536,131072}.json` (llama-bench)
- `qsa-probe/results/sel{32,64}.json` (union/overlap statistics)
- `qsa-probe/results/trace{8,32,64}.json` (kernel category shares)
- `qsa-probe/results/qsa-mb.log` (microbench output)
- scratch worktree: `/home/lide/Projects/qwen4-gfx1151-engine/llama-qsa-instr`
