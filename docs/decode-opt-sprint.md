# Decode sprint 2026-12-07 — mmvf-splitk batch, MTP shortlist, HIP graphs

Work tree: `/home/lide/Projects/qwen4-gfx1151-engine/llama-decode-opt` (fork at `v1.3-attn-fused`,
2 files modified, uncommitted). All numbers: one GPU job at a time, `LD_LIBRARY_PATH` = snapshot dir +
ROCm 10.1, medians of 3 reps per prompt, ABBA ordering, temps logged.

## 1. MTP was completely broken at v1.3 HEAD (fixed here)

Any `--spec-type draft-mtp` run aborted at context creation:

```
ggml-backend.cpp:1725: GGML_ASSERT(*cur_backend_id != -1) failed
node QWEN4_ATTN_PROJ ... ROCm0 supports=0, CPU supports=0
```

The default-on fused attention projection is emitted for the MTP draft graph during
`graph_reserve` (512-token ubatch), but `ggml_cuda_qwen4_attn_proj_supported` accepts only
Q4_K/Q6_K weights and the MTP sidecar block is Q8_0, so no backend can take the node.
Fix in `src/models/qwen4exp.cpp`: only fuse when `wq/wk/wv` are Q4_K or Q6_K.
Without this no MTP measurement (and no MTP use) is possible on this HEAD.

## 2. mmvf-splitk extended to ncols_dst 2..8 — correct, but no measurable win

`ggml/src/ggml-cuda/mmvf-splitk.cu`: both shape classes now take up to 8 input columns and
share each weight load across them (per-column accumulators; the wide class stages the input
columns in dynamic LDS; the split-K reduce walks rows x cols).

- Correctness: `test-backend-ops -o MUL_MAT` all OK; PPL identical to baseline (below).
- Dispatch confirmed with a debug counter: e.g. 161x `wide K=256 N=8192 C=3` per step.
- A/B (`build-t0` = v1.3+MTP fix, `build-t1` = +this): MTP n_max=2 medians
  code 48.62/48.30 vs 48.6/47.7, prose 42.16/42.44 vs 43.1/42.2 -> within noise.
- Why: at C>=2 the generic MMVF kernel already reuses the weight row across columns and has
  3x the work per block, so the split-K latency advantage that helps C=1 disappears. The
  analysis's "213 FP matvecs fall back to a slow kernel" cost does not exist at 3 tokens.

## 3. MTP draft-vocabulary shortlist (default on, 98304 rows) — the real MTP win

`src/models/qwen4exp.cpp` (graph_mtp): the draft head multiplies only the leading
`LLAMA_QWEN4_MTP_SHORTLIST` rows of `output.weight` (default 98304, 0/unset -> 0 disables...
note: default is now 98304; set `LLAMA_QWEN4_MTP_SHORTLIST=0` to turn it off) and pads the
logits back to the full vocabulary with -inf. Verification stays full-vocabulary, so the
accepted distribution is unchanged; only draft traffic drops (Q8_0 head 540 MB -> 213 MB).

MTP n_max=2, ABBA (`build-t2`, env on/off):
| prompt | shortlist off | 98304 | delta | acceptance off -> on |
| --- | ---: | ---: | ---: | --- |
| code_list | 48.62 / 48.30 | 54.39 (and 54.05 at 64K) | **+11.5%** | 0.68 -> 0.68-0.74 |
| en_prose | 42.16 / 42.44 | 46.06 (47.61 at 64K) | **+9-12%** | 0.53 -> 0.55 |

Confirmation on the shipped `build-final` (default on vs `=0`, 61-63 C):
code 50.06 -> 52.26 (+4.4%), prose 43.01 -> 46.94 (+9.1%) — the higher-temperature runs are
conservative; the earlier ABBA is the cleaner estimate. 64K and 96K rows measured equal
within noise; 98304 is the default (keeps more CJK coverage).

## 4. n_max above 2 is a loss (adaptive gamma to 5-6 is a dead end here)

`build-t1`, pre-shortlist, medians (code / prose):

| n_max | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 49.82 | 49.35 | 47.45 | 36.11 | 32.50 | 28.75 |
| prose | 43.48 | 43.10 | 38.91 | 31.32 | 29.27 | 27.61 |
| acceptance code | 0.926 | 0.714 | 0.563 | 0.369 | 0.304 | 0.227 |

Draft tokens beyond the second do not pay for themselves (and at C>=4 the verify leaves the
MMVF path, since BF16 MMVF is capped at ne11<=3). A confidence-based early stop would at best
recover the n_max=1/2 numbers, not beat them.

Re-checked with the shortlist on (`build-final`): n_max=1 51.18 / 47.54, n_max=2 51.46 / 48.36,
n_max=3 49.66 / 42.59 (code / prose) -> n_max=2 is still the optimum, so the existing default
is kept and no adaptive-gamma code was added. AR on the same build: tg128 36.82 (baseline
36.81 / 34.94), i.e. no AR change.

## 5. HIP graphs on ROCm 10.1: +1.1-1.3%, below the bar

`GGML_CUDA_ENABLE_GRAPHS=1` on `build-t2`, AR tg128, two alternations:
35.32 / 35.17 with graphs vs 34.84 / 34.86 without (+1.3%). That bounds the real per-token
launch gap at <=0.4 ms, not the 4.5-6 ms assumed in the analysis, so the static segmented
graph + device-side parameter buffer would be chasing ~0.3 ms. Not pursued.

## Quality evidence

- PPL (8192 ctx, 1 chunk, `-b 4096 -ub 1024 -fa on`): wiki.test.raw 7.6927, zh.txt 10.1078 —
  identical to 4 decimals for pristine v1.3, v1.3+MTP fix, and +splitk.
- MTP losslessness: full-vocabulary verification unchanged; the shortlist only restricts
  proposals (-inf on excluded logits). Greedy output cannot be altered by the draft.
- 32-case gate: not obtainable in this environment. Every `/chat/completions` call returns
  `content=""` because the model spends the whole `max_tokens` in `reasoning_content`
  (thinking on; `--reasoning-budget 0` does not stop it here). Reproduced with the shortlist
  on and off, so it is a template/server-config issue, not a kernel regression. The gate must
  be re-run with thinking disabled properly (e.g. `chat_template_kwargs.enable_thinking=false`).

## Snapshots / files

- `llama-decode-opt/build-final` — shipped build (splitk batch + MTP fix + shortlist default on)
- `build-t0` v1.3+fix, `build-t1` +splitk, `build-t2` +shortlist, `build-base` pristine v1.3
- `patches/decode-opt-task1-3.patch` — the two-file diff
- `patches/decode-opt-prev-task34.patch` — the previous agent's lm_head-Q4 + shortlist draft
  (lm_head Q4 measured by it at PPL +0.6%/+1.0%; not pursued here)

## Remaining

1. Quality gate with thinking off (server/template).
2. Profile the MTP verify step: after the shortlist, ~19-21 ms/token remains at n_max=2;
   the draft block and the 3-token verify split are still unmeasured.
3. Task 4: HC BF16->Q8_0 at load (685 MB -> 364 MB, ~1.8-2.0 ms/token) and/or lm_head Q4.
