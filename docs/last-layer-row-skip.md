# Last-layer non-logit row skip (Gufo P4 / A7.3)

Status: implemented, uncommitted on tag `v2.4-qsa-2048` (e28cb03), built in `llama.cpp/build-hip`.
Env gate: `LLAMA_QWEN4_SKIP_LAST_ROWS` (default **on**, `=0` restores the old graph).
Debug: `LLAMA_QWEN4_SKIP_LAST_ROWS_DEBUG=1` logs every decision (`-v` needed for llama-bench).

## What llama.cpp already did

`graph::graph()` already cropped the last layer to `inp_out_ids` *after* `build_layer_attn()`
(src/models/qwen4exp.cpp:639-647), so the FFN/MoE, the second HC combine and the head mixer ran on
`n_outputs` rows only. The attention output path (Q/gate projection use, FA, sigmoid gate,
`attn_out` == wo) still ran on **all** `n_tokens` rows, including chunks with `n_outputs == 0`
(intermediate prefill chunks), where the whole layer-39 output is dead.

## What is computed now (last layer only, `il == n_layer - 1`, QSA layers)

| stage | before | after |
|---|---|---|
| Q/K/V projection (fused op) | all rows | all rows (K/V needed for the cache) |
| KV cache write, indexer KV + pooled-key write | all rows | all rows (unchanged) |
| indexer selection (top-k / union / mask) | all rows | all rows when `n_outputs > 0`; dead-code-eliminated when `n_outputs == 0` |
| flash attention (QSA bits / union / dense sel) | all rows | trailing `n_keep = GGML_PAD(n_outputs, 128)` rows, tile-aligned (`qsa_start_pos += off`, `dense_until -= off`, mask/union token-sliced) |
| gate sigmoid/mul, `attn_out` (wo) | all rows | the same `n_keep` rows |
| FFN/MoE, HC combines, head | `n_outputs` rows (already cropped) | unchanged |

When `n_outputs == 0` the cache writes still happen and layer 39 returns a zero block; the existing
`inp_out_ids` crop removes all of it, so the layer costs only the Q/K/V + indexer writes.
When `0 < n_outputs < n_tokens` the attention output is computed for a 128-aligned suffix and the
leading rows are zero-padded back to `n_tokens` (also dropped by the crop).

## Safety gates (skip disabled when any fails)

`n_outputs > n_tokens` / `== n_tokens`; `ubatch.n_seqs != 1` or `n_seq_tokens != n_tokens`;
`embeddings_nextn && !embeddings_nextn_masked` (unmasked MTP target needs the full hidden state);
`cparams.embeddings`, `cparams.training`, `!cparams.flash_attn`; outputs not a trailing suffix;
`n_keep >= n_tokens`. `build_inp_out_ids(true)` marks the graph suffix-only and
`llm_graph_input_out_ids::can_reuse()` refuses to reuse it for a ubatch with scattered outputs.
The `sel`/`qsa` paths are exercised by q8_0 KV (gate server) and f16 KV (bench), the `qsa_bits`
WMMA path only on the f16 sparse path.

## Validation

* Logits bit-exactness (server `/v1/completions`, greedy, top-8 logprobs, prompts 3.7K/7.3K/15.9K),
  f16 KV and q8_0 KV, skip 1 vs 0: identical tokens, `max|dlogprob| = 0.000e+00` in all 6 pairs.
* PPL (skip 1 vs 0, same binary): 16K en 5.7802 / zh 12.3931, 32K en 6.8885 / zh 12.8521,
  64K en 6.6844 -- identical to 4 decimals. (64K zh corpus is 124,780 tokens < 131,072, not runnable.)
* AR: tg128 44.60 vs 44.51 tok/s (unchanged).
* MTP (draft-mtp, n-max 2): 65.8/51.4 tok/s, acceptance 0.72/0.53; with a 3.7K prompt 56.0 tok/s.
  In MTP the target runs `embeddings_nextn && !masked`, so the skip never fires (verified: 0 log lines).
* 32-case gate (q8_0 KV, `-c 131072`): 30/32, tools 12/12, json 7/8, code 7/8, needle 4/4 --
  case-for-case identical to the stored baseline (`results-quality-baseline-keep.json`).

## Speed (ABBA, `-b 8192 -ub 1536`, `-p 8192,16384,32768,65536`, cooled starts 60-63 C)

Medians over two A (skip off) and two B (skip on) passes:

| pp | A | B | delta |
|---|---|---|---|
| 8192 | 2055.9 | 2055.3 | -0.0% (matched-temperature runs: +0.4..1.0%) |
| 16384 | 2021.4 | 2034.3 | +0.6% |
| 32768 | 1952.0 | 1971.4 | +1.0% |
| 65536 | 1847.5 | 1874.0 | +1.4% (matched: +1.5..2.2%) |

Thermal sensitivity is ~0.5%/C of start temperature on this box, larger than the effect at 8K; the
gain grows with context as expected (one layer's attention-output share grows). This is the
"FFN was already sliced" case: the remaining win is the attention output/gate/wo and the
dead-chunk indexer selection.
