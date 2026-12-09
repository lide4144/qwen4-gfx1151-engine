# Qwen4-35B-A3B on gfx1151 — status (2026-12-05)

## What this is
A llama.cpp fork tuned for Qwen4-35B-A3B Q4_K_M on AMD Strix Halo (gfx1151,
Ryzen AI Max+ 395, 124 GB UMA, ROCm 10.0). Base: llama.cpp b12973 (commit
59b7165). All changes are gfx1151-gated and documented; failed experiments are
kept in the docs with their measurements.

## Verified numbers (same box, snapshot + cooldown + counterbalanced ABBA)
| test | pristine | our fork (default) | i4r opt-in (`LLAMA_HIP_QWEN4_I4R=1`) |
| --- | --- | --- | --- |
| pp8192 tok/s | ~1095 | **1390-1416 (+27-29%)** | 1625 (+16.8% over default) |
| pp16384 tok/s | ~1005 | 1255-1270 (+25%) | 1468 |
| tg128 tok/s | 32.5 | 35-40 (+20%) | ~37 |
| quality gate (32 cases) | 31/32 | 31/32 | 30/32, Shakespeare PPL +7% |

MTP speculative decoding (opt-in, `mtp-*.gguf` + `--spec-type draft-mtp`): 50-52
tok/s on code prompts, quality 30/32.

## Accepted kernel commits (llama.cpp fork)
- `4a53e79` conv concat fusion
- `bddc5ca` top-8 MoE reduction
- `fe13852` fused GGML_OP_MOE_FFN_QWEN4
- `bdcc94c` GDN conv + PLE im2col fusion
- `cca47b8` HC post scatter fusion
- `5f8b8af` tall-skinny decode matvec (FP matvec -33%)
- `f2b5967` HIP graphs default-off on gfx1151 (+0.5-2.6% decode)
- `664721b` HC identity+RMSNorm fusion, tiled PLE transpose, float2 hc_pre
- `2ad6718` 2-Q-subtile q_share FlashAttention (-19.4% FA, pp16384 +3.5-4.1%)
- `f6fdea2` fused Qwen4 HC pre/post with bf16 casts (+2.0%, bit-exact)
- `8dc18ba` cut prefill conversion/quant glue (+2.2%, pp16384 +2.5%)
- `02a8309` opt-in i4r int4 MoE (env-gated; +16.8% prefill at documented quality cost)

## Rejected with data (see docs-m2-progress.md / docs/)
W4A16 experts, gate+up merge, MoE fusion commits, MMQ J/I sweep, libstrix-style
padding skip, register-prefetch pipeline, FA/MTP/KV sweeps, W4A4 full experts.

## Gap to the stretch target
Stretch target was prefill 1800 / decode 75. Current default 1390-1416 / 35-40.
A reference engine (Qwenox feat/qwen4-35b-a3b) reaches 2329 pp8192 / 2138 pp16384
on the same model and box; its advantage is in the dense-layer path (tuned
hipBLASLt tiles + fused HC/GDN/norm kernels, 8.33 s vs 12.54 s kernel time).
The roadmap is to port that dense-path structure, not the int4 experts.

## Next (big bet)
1. Inventory dense ops by shape/time in our prefill profile; map to the reference
   engine's kernels (hipBLASLt MT96x128x64/MT128x64x64/MT64x48x64/MT96x96x32 and
   custom k_gemm_wmma).
2. Implement tuned hipBLASLt selection for the 35B projection shapes
   (8192x2048, 4096x2048, 2048x4096, 1024x2048, 2048x512, 256x8192) and/or custom
   WMMA kernels for the ones hipBLASLt handles badly.
3. Fuse GDN (conv+recurrence+gate) and attention-side glue; retune MoE tails.
4. Re-run the full quality/parity gate after each step.

## Remote box notes
- host 100.85.52.102 (user lide). The APU hard-hung once under heavy GPU load
  (amdgpu GPU reset + no clean shutdown log). A health monitor is installed:
  /var/log/strix-monitor.log (30 s cadence, temps/power/fans/load/battery),
  /var/log/strix-boot-history.log (previous-boot kernel log), persistent journal.
  Run one GPU job at a time; keep GPU < 92 C.

## Repo layout
- `llama.cpp/` GPU fork (all accepted commits above; `git log`).
- `docs-m0-findings.md`, `docs-m1-llamacpp-profile.md`, `docs-m2-progress.md`,
  `docs-m3-decode-profile.md`, `docs-m4-decode-diagnosis.md`, `docs-m4-mtp.md`,
  `docs/research-open-source-engines.md`, `docs/qwenox-kernel-comparison.md`,
  `docs/i4r-moe-feasibility.md`, this file.
- `results/` raw measurements, `scripts/` bench + quality harness.
- `i4r-moe/` standalone int4-WMMA MoE feasibility bench (own code, reusable).
- `qwenox-ref/` external AGPL reference checkout (gitignored; measurements only).
## i4r opt-in preset confirmed (2026-12-05)

The best quality/speed point of the int4 expert path is:
`LLAMA_HIP_QWEN4_I4R=1 LLAMA_HIP_QWEN4_I4R_MODE=gu LLAMA_HIP_QWEN4_I4R_DOWN_MOD=2`

| metric | HEAD | opt-in preset |
| --- | --- | --- |
| pp8192 | ~1388-1459 | ~1604 (+15.6% median; conservative +12% if the measurement picked up later dense fusions) |
| pp16384 | ~1263 | ~1399 (+11.6%) |
| quality gate (f16 KV) | 30/32 | 31/32 twice (only string_array, same as HEAD) |
| WikiText-2 PPL | 6.6464 | +0.78% |
| Tiny Shakespeare PPL | 1.8005 | +6.30% (fails the +1.5% bar; the corpus is small so relative shifts inflate) |

The A4 activation quantisation is the quality wall: gu alone already costs +3.79%
on Shakespeare. Default stays off; the preset is documented for users who accept
the small-corpus quality trade for the speed.
## Q8-source i4r patch validation (2026-12-05)

Patch generated from unsloth UD-Q8_K_XL (sha256 0d71718e..., 15.469 GiB, rel-L2 0.09688)
and validated on the reference engine (gfx1151):

| metric | no patch | Q4-src patch | Q8-src patch |
| --- | --- | --- | --- |
| WikiText-2 PPL (A4=0 / A4=3) | 6.805446 | +0.69% / +1.19% | **+0.46% / +0.92%** |
| Tiny Shakespeare PPL (A4=0 / A4=3) | 1.902067 | n/a | **+0.88% / +2.88%** |
| prefill 8K/16K/64K | 2858/2870/2685 | 3180/3160/2912 | 3139/3115/2920 (same speed) |
| KLD vs no-patch (A4=0 / A4=3) | - | 0.077 / 0.123 | 0.099 / 0.136* |

*KLD reference is the Q4_K_M engine itself, so it structurally favours the Q4-sourced patch; not a quality regression.

Conclusion: Q8 source reduces the i4r quality cost by ~20-30% at identical speed. If the
int4 path is adopted in llama.cpp, repack from a Q8 source (the loader repacks from the
loaded GGUF, so the Q8_K_XL GGUF would need to be present; it was deleted after patch
generation and is being re-downloaded).
## Custom WMMA dense GEMM: parity, not a win (2026-12-06)

Standalone probe `wmma-gemm-probe/` (correct kernel, 15 tile configs, gfx11 WMMA
operand layout reverse-engineered, 199-213 VGPR, no spills) measured at the real
prefill shapes with the same f32 output ggml requires:

| | TF/s |
| --- | --- |
| hipBLASLt f16-out (earlier probe's measurement basis) | 23-29 |
| hipBLASLt f32-out (what the graph needs) | 16-23 |
| custom kernel f32-out | 16-21 |

So the "Lt is only 17-23 in-graph vs 22.7-31.9 isolated" gap was largely an
output-dtype artefact: at f32-out the custom kernel is 0.89-1.02x of Lt, i.e.
parity, not a 1.2-1.5x opportunity. Verdict: do not integrate a custom dense path.
Ablation: mma-only 60-71 TF/s, dropping global staging 25-28, full 16-18 -> the
limit is the LDS->VGPR operand channel and the accumulator VGPR budget, not DRAM.

**One real win found**: fusing the HC-up gate epilogue (sigmoid/mix/mean) into the
WMMA GEMM: 0.222-0.229 ms/call vs 0.372-0.397 unfused (1.62-1.79x), correctness
1.7e-07. But the rocprof trace shows only 160 dispatches per pp8192 pass, so the
whole HC-up budget is 64 ms (1.2%); the fusion recovers ~23-28 ms/pass = +0.44-0.53%.
Integration point: `ggml/src/ggml-cuda/dsv4-hc.cu`, `ggml_cuda_op_qwen4_hc_gate_mix()`
(replace the gate GEMM + pre_gated pair; no weight repack - gate rows permuted at
staging time).

Also corrected: dot2c is a dead end on gfx1151 (10 TF/s ceiling, no bf16 support);
v_wmma register-only ceiling is 48-54 TF/s (the earlier 10.8 figure was a
memory-bound kernel, not the instruction).

## Final state (2026-12-06) — prefill target effectively reached with the opt-in preset

Verified numbers on the box (same model Q4_K_M, counterbalanced ABBA / fresh quality gates):

| config | pp8192 | pp16384 | quality gate (f16 KV) | notes |
| --- | --- | --- | --- | --- |
| pristine llama.cpp b12973 | ~1095 | ~1005 | 31/32 | baseline |
| **default (all accepted commits)** | **~1571-1606 (+45-47%)** | ~1360 | **31/32** | parity-safe, default |
| opt-in 4bit: `LLAMA_HIP_QWEN4_I4R=1 MODE=gu DOWN_MOD=2` (Q4 trunk) | **~1769-1785 (+61-63%)** | ~1600 | **31/32** | fast preset; Tiny Shakespeare PPL +6.3% |
| opt-in 4bit with Q8 trunk | ~1537 (+29% over Q8 base) | ~1403 | 31/32 | quality-first preset; Shakespeare +4.89%; needs ~80 GB RAM |

Decode: 35-40 tok/s serial, 50-52 with MTP (n_max=2) — the original 75 target is not met.

Accepted commits after the earlier 10 (llama.cpp fork):
`5f8b8af` tall-skinny decode matvec, `2ad6718` 2-Q-subtile FA, `f6fdea2` HC pre/post fusion,
`8dc18ba` conversion-glue cut, `02a8309` opt-in i4r int4 experts, `8697543` dense wins
(hipBLASLt HC-down, bf16 router, merged SE gate/up), `4d24437` qkv+gate f16 shadow,
`2385f31` HC normalized streams bf16, `cb0a41b` fused HC-up WMMA gated epilogue,
`bd2ede2` Q8_0 expert source for the i4r repack.

Final quality gates (this run, f16 KV, 131072 ctx): default 31/32, i4r preset 31/32
(both fail only json/string_array, which the pristine ROCm baseline also fails).

## Long-context sparse attention (QSA, tag v1.1-qsa)

Qwen4 is natively sparse: each of the 10 full-attention layers has an indexer
that selects 2048 cells per token, but llama.cpp was still computing dense
attention over the whole cache with a dense mask. `GGML_OP_QSA_UNION` builds the
per-4-query-tile union on device, and `GGML_OP_FLASH_ATTN_EXT_QSA` runs the tuned
gfx1151 MMA FlashAttention only over the selected KV rows (exact selected-set
equivalence; recall 1.0 verified at 32K/64K).

Prefill (single stream, f16 KV, counterbalanced A/B vs the pristine tree):

| prompt | pristine | sparse | delta |
| --- | --- | --- | --- |
| 8192 | 1497.6 | 1487.6 | -0.7% |
| 16384 | 1335.8 | 1391.6 | +4.2% |
| 32768 | 1105.9 | 1305.4 | +18.1% |
| 65536 | 848.7 | 1207.4 | +42.3% |
| 131072 | 587.3 | 1123.7 | +91.3% |

Quality: PPL en -0.045%, zh +0.065%; 32-case gate 31/32 (same knife-edge case
as the dense baseline); needle 8192/32768/65536/131072 all pass. Greedy output
is not bit-identical (1e-4 logit deltas flip near ties) though the selected cell
set is exact. Env gate `LLAMA_QWEN4_QSA_SPARSE=1` (default off), gfx1151 only,
single-stream f16 prefill; everything else falls back to the dense path.

Remaining QSA work: 64K per-cell efficiency (in-kernel qmask, wider union over
8/16 queries), bit-identical greedy, multi-stream and sparse decode tiling,
quantized/BF16 K/V.

## Borrowing Gufo kernels (2026-12-06)

Gufo v0.40.0 (MIT) was cloned read-only to `gufo-ref/` and its Qwen4 kernels
inventoried against our dirty areas. Port #1 is the fused MoE epilogue
(routed top-8 sum + sigmoid-gated shared expert in one reduction, adapted from
gufo `MoeEpilogue*`): PPL en −0.09 % / zh −0.13 %, greedy bit-identical,
quality 31/32, pp8192 +0.3–0.9 % (small: the reduction absorbs the shared read).
Env switch `LLAMA_HIP_QWEN4_MOE_EPILOGUE=0` restores the old graph; attribution in
`llama.cpp/NOTICE`. Full inventory, expected gains and the remaining candidates
(routed F16-WMMA experts +6–13 %, fused attention projection +3–4 %,
SSM+conv +1.5–2.3 %, one-launch decode HC mixer tg +3.6–4.6 %) are in
`llama.cpp/docs/gufo-port-report.md`.

## v1.3 — fused attention projection (2026-12-07)

Ported Gufo's `AttentionF16Gemm` idea (MIT): QKV(+gate) GEMM with head norm, RoPE
and the K write folded into the epilogue → one op replacing mul_mat + norm + rope
+ KV copies. Adapted for our silicon: Gufo's `BK=1` stage was a 0% wash (its
F16-WMMA GEMM is 15% slower than our int8 MMQ), `BK=2` (48 KB LDS, half the
barriers) reaches 21.5 TF/s and the fusion pays.

| test | before | after |
| --- | --- | --- |
| pp8192 | 1753-1784 | **1814 tok/s** |
| pp32768 (auto QSA) | ~1490 | **1520 tok/s** |

Parity: WikiText-2 PPL +0.03%, zh +0.12% (within 1σ), greedy 32-token identical,
32-case quality gate 31/32 (only json/string_array, same as HEAD), needle 4/4.
Memory: Q8_0 shadows of attn_q/k/v, 19.1 MiB x 10 layers = +191 MiB (allocated
with cudaMalloc — the backend allocator overlaps side allocations with the model
arena, which caused a latent MEMORY_FAULT in later hipBLASLt GEMMs). Default on
(`LLAMA_HIP_QWEN4_ATTN_PROJ_FUSED=0` disables).

Current default on the Q4_K_M model: **pp8192 1814 (+66% vs pristine 1095)**,
pp16384 ~1620, pp32768 1520 (+37%), pp65536 ~1400; AR 39-40, MTP 50-52; quality
gate 31/32. Remaining known headroom: int8-MMQ tiled attention projection with
the same epilogue (keeps 19.8 TF/s, drops the 191 MiB shadow, +1.5-2%), K/V write
straight into the cache (+0.5%), MoE down re-read (1-2%), decode-side work.

### Attention projection: dug out (2026-12-07)

The fused attention projection (v1.3, default on) is the end of this thread.
Two follow-ups were implemented, validated and rejected:
- `ATTN_PROJ_MMQ` (int8-MMQ tiled QKV+gate, no weight shadow): 1659 vs 1807 tok/s
  (-8.2%) - on gfx1151 int8 and f16 WMMA both issue 16x16x16, so int8 adds the
  per-32-block scale/min correction (~86 ms/pass) without any MMA gain.
- `ATTN_PROJ_RAW` (Q4_K/Q6_K rows decoded to F16 in the F16-WMMA loader, shadow-free):
  1777-1779 vs 1788-1790 tok/s (-0.6%, inside noise), PPL within 1σ, gate 31/32 on
  repeat - a memory/quality win (191 MiB saved) but no speed.
Reason: the whole projection is ~140 ms of a ~4.5 s pass (3%), and it is not
weight-bandwidth-bound (1.22 GB in 140 ms = 8.7 GB/s), so the +1.5-2% target
equalled the ceiling of making it twice as fast.

**Validation methodology note**: greedy token comparison is NOT a reliable parity
test on this build - two identical runs of the default path differ inside the
reasoning block (generation is not bit-reproducible). Use PPL + the 32-case
quality gate; treat "greedy identical" as a bonus, not proof.

## v1.5 — fused HC decode chain (opt-in) + HC Q8 gate attribution corrected (2026-12-07)

Ported gufo's one-launch HC decode mixer idea (`HcMixQ8Fused`, MIT). Per HC module the
decode chain is now two launches instead of eight: combine + grouped RMSNorm + Q8_1
quantize, then HC down + SiLU + Q8_1 quantize + HC up + gated mix (a 64-block persistent
kernel with two device-counter phases). Opt-in `LLAMA_HIP_QWEN4_HC_FUSED=1`; the per-op
graph stays as the fallback and is used for the first module of a graph and the head mixer
(78 of 80 modules fuse).

| check | result |
| --- | --- |
| decode PPL `-b 1` (2048 tokens) | unfused 6.1515 +/- 0.501, fused 6.1436 +/- 0.501 (-0.13 %, reproduced twice per arm) |
| greedy 32-token text | identical |
| AR tg128, same-binary ABBA (8 runs) | 40.855 -> 41.291 tok/s (**+1.06 %**) |
| AR vs pristine snapshot binary | 38.28 -> 41.42 tok/s (**+8.2 %** with `HC_Q8=1 LLAMA_HIP_QWEN4_HC_FUSED=1`) |
| 32-case gate (fused + Q8) | see `docs-hc-fused-results.md` |

The 45 tok/s AR target is not met. Kernel accounting says the remaining headroom is not in
fusion: the eight kernels take 44 us/module and the two fused ones 54 us, while six launch
gaps are worth ~1.2 ms/token. The fused down/up projections run at ~106 GB/s versus MMVQ's
~140 GB/s on the same matrices, so the next step is occupancy for the 256-wide up GEMM
(split-K inside the same launch), not more fusion.

**Quality attribution corrected.** `tools/translate_zh` fails with `HC_Q8` **off** as well,
with byte-identical arguments (`formal:false`, an explicitly-defaulted optional argument the
harness's exact-equality check rejects), and the same arm that failed 3/3 passed 12/12
later in one server. Greedy decode on this build is not bit-reproducible, and that case is a
coin flip: the 30/32 vs 31/32 attribution in `docs-hc-q8-results.md` was not causal.
Recommendation: `LLAMA_HIP_QWEN4_HC_Q8` may default on (+6.6 % decode, PPL +0.45 %); if a
stable gate matters, relax the case rather than the model.

## v1.7 recommendation: run prefill with `-b 4096 -ub 1536` (2026-12-08)

A down-projection optimization pass tested the three hypothesised LDS kernel fixes
(256-row tiles, BK=1, fused atomics reduce) - all three measured worse and were
left out; the pass instead quantified the real bottleneck: the LDS MoE kernels are
**decode-instruction bound** at ub1024 because each expert gets only ~32 tokens, so
every decoded weight row feeds 2 of 8 token tiles (fit: W ~148 ms/pass per-ubatch
weight work, T ~237 ms).

Consequence: a larger ubatch is a free win. Measured on the same binary
(counterbalanced): pp8192 1947->2018 (+3.7%), pp16384 +1.6%, pp32768 +1.1%,
pp65536 +0.8%; PPL unchanged (en 5.7847->5.7794, zh +0.22% within noise); tg128 no
regression. Independent spot check: pp8192 1944.7 (ub1024) vs 1999.8 (ub1536).

Use `llama-bench ... -b 4096 -ub 1536`, and pass the same `-b/-ub` to llama-server.

Remaining prefill levers (documented in docs-lds-down-opt.md):
- Cross-ubatch MoE batching in the graph (deferred/double-buffered MoE op): ~+2.5%
  at 8K, graph change rather than kernel change - the biggest remaining lever.
- Down-only F16/Q8_0 shadow: trades 97 ms of Q6_K decode ALU for +30-140% weight
  bytes, maybe net positive at ub1024, costs +10-21 GB RAM.
- moe_lds_reduce (69 ms/pass) is within ~10% of its bandwidth floor.

## Dense LDS-decode F16 WMMA attempt (2026-12-08, uncommitted, env-gated)

Shared-expert gate/up+GLU+down and `attn_out` were converted to on-the-fly
K-quant LDS-decode F16 WMMA kernels (`ggml/src/ggml-cuda/qwen4-dense-lds.*`,
env: `LLAMA_HIP_QWEN4_SE_LDS`, `LLAMA_HIP_QWEN4_ATTN_OUT_LDS`, default off).
Correctness holds (en 5.7815 -> 5.7816, zh 12.0962 -> 12.0791, gate 31/32,
tg128 unchanged) but speed is parity, not the hoped +110-150 ms/pass: the int8
MMQ path already runs these shapes at ~20 TF/s and the 64-row LDS pair kernel
does not beat it. Full numbers, profile and the suggested Q8_0/256-row tile
follow-up are in `docs-dense-lds-f16.md`.

## v2.0 — QSA mask-free sparse attention (2026-12-08)

The QSA sparse prefill path no longer materialises the compact F16 mask
(8448x4 half per tile, rewritten every layer/ubatch) and drops the mask-length
scan. Per 4-query tile the expand kernel now emits a 4-bit-per-column keep map
(1 byte instead of 4 halves), the live cells as a dense prefix (padded union
slots no longer walked: 8448 -> ~5400 columns at 64K, -35%) and a per-tile KV
column bound; the MMA FA tile derives its mask from the keep byte in-kernel and
stops at its own live count.

| prompt | before (v1.9) | after (v2.0) |
| --- | --- | --- |
| pp8192 | ~2050-2090 | ~1940-2090 (noise; sparse inactive at 8K) |
| pp32768 | 1614 | **~1665 (+4.0%)** |
| pp65536 | 1456 | **~1553 (+6.6%)** |

Sparse FA kernel itself: 19.58 s -> 15.43 s at 64K (-21%). The 8-query union tile
is implemented (`LLAMA_QWEN4_QSA_TILE_Q=8`) but neutral (32K 1676 vs 1661, 64K
1551 vs 1551). Quality: test-qsa-fa 6/6 PARITY, backend-ops OK, PPL en +0.04%,
32-case gate **31/32** at ub512 (only the baseline `json/string_array`), needle 4/4.

**Important caveat found while validating**: running the quality gate with the
throughput config `-b 8192 -ub 1536` makes the `tools/file_limit` case fail
deterministically (3/3 tools runs 11/12), while the same build at default ub512
passes it 12/12. ub1536 is a prefill-throughput option (+3.7% at 8K) with a known
batch-numerics knife-edge flip; keep the canonical quality gate at ub512.

## v2.2 — QSA sparse path from 8K context (2026-12-08)

The sparse path now engages from n_kv >= 8192 instead of 16384 (mask-free FA +
fused indexer/top-k make it cheaper at short context too). Measured on a clean
box (no stray servers, GPU idle) with `-b 8192 -ub 1536`:

| prompt | pristine b12973 | v2.2 |
| --- | --- | --- |
| pp8192 | 1095 | **2108.8 (+93%)** |
| pp16384 | 1005 | **1905.6 (+90%)** |
| pp32768 | 1106 | **1797.1 (+62%)** |
| pp65536 | 849 | **1686.4 (+99%)** |
| tg128 | 32-35 | **43.46** |

MTP (n_max=2 + draft shortlist + multi-token HC fusion): 62 tok/s code prompts,
54 prose. Quality: needle 4/4 at every size; the 32-case gate now reads 30/32 for
BOTH the pristine v2.0 build and v2.2 (the `tools/file_limit` knife-edge case
fails deterministically in the current environment while `json/string_array` is
the known baseline failure) - i.e. quality parity between the two builds, and the
earlier 31/32 result was within that case's environment-dependent noise.

vs reference Gufo native (2564 pp8192 / 2458 pp64K / 55 AR): we are at 82% / 69% /
79% of it, with a different weight quant (Q4_K_M vs UD-Q4_K_XL).

## v2.3 — Gufo-style in-kernel sparse QSA (2026-12-08)

Ported the reference engine's in-kernel sparse attention design (MIT, attributed):
4 queries x 8 GQA heads = 32 rows per block, in-kernel LDS union (block id | 4-bit
members in one uint32), direct KV addressing (blk*4 + r%4), 2-level software
pipeline with independent K/V LDS buffers, block-level mask test, per-tile live
count (no 256-column padding) and a fused sigmoid-gate epilogue. On the sparse
path QSA_UNION / qsa_expand / rows[] / keep[] / kvmax are all gone.

| prompt | old path | v2.3 | body |
| --- | --- | --- | --- |
| pp8192 | 1964.7 | 1984.9 | +1.0% |
| pp16384 | 1858.5 | 2000.4 | +7.6% |
| pp32768 | 1753.6 | 1944.2 | +10.9% |
| pp65536 | 1656.7 | 1875.1 | +13.2% |

8K->64K attenuation: **-15.7% -> -5.5%** (reference Gufo -4.1%).
Microbench: sparse FA 1.415 -> 0.980 ms/call at 64K (-31%), parity vs dense
max|d| 5.0e-4 / rel-L2 3.6e-3. PPL 32K en -0.10% / zh +0.23% (ordering), 64K en
+0.02%; 32-case gate 31/32 + needle 4/4; decode unchanged.

Still open from the Gufo analysis: P2 sparse threshold at indexer_top_k=2048
(8K +2-5%), P1 indexer scratch chunked to <=20 MiB MALL (64K +2-3%), P4 last-layer
non-logit row skip (~2%), P3 wide prefill chunks (14208) with grouped raster and
delayed HC combine (8K +4-7%, 64K +7-11%). Expected after P0-P4: 8K ~2300-2400,
32K ~2150-2280, 64K ~2080-2220, attenuation -6~9%.

## v2.6 — wide prefill chunk (2026-12-09)

The P3 "wide prefill" investigation found the `ub1024 -> ub4096` non-MoE +443 ms
does not reproduce on v2.5 (MoE -419 ms vs non-MoE +887 ms in kernel sums, and
most of the non-MoE delta is a neutral GDN path switch); the real wide-chunk
cliff is the fused-MoE op rejecting `n_tokens > 8192`, which drops ub16384 to the
generic MUL_MAT_ID MoE path (-25 % at 16K). Raising the fused-op cap to 16384
(`LLAMA_HIP_QWEN4_MOE_FFN_MAX_TOKENS`, default 16384) gives, ABBA vs ub1536:
8K +0.8 %, 32K +3.5 %, 64K +2.6 %; PPL 16K en +0.10 % / zh +0.36 %, 32K en
-0.01 %. Recommended harness defaults: `-b 16384 -ub 16384` for prefill
(`-b 8192 -ub 4096` when memory is tight), decode stays ub512 and the quality
gate keeps ub512. Full data: `docs/p3-wide-prefill-report.md`.

## v2.6 — wide prefill unlocked (2026-12-09)

The historical "ub1024 -> ub4096 non-MoE +443 ms" does not reproduce on v2.5;
the real wide-chunk cliff was a hard dispatch cap: the fused MoE op rejected
n_tokens > 8192, so ub1024/16384 prefill fell back to generic MUL_MAT_ID (-25% at
16K). Raising the cap to 16384 (and keeping llama-perplexity at ub<=8192 because
of logits memory) unlocks wide prefill.

Recommended prefill config: **`-b 16384 -ub 16384`** (memory-tight: `-b 8192 -ub 4096`);
decode stays ub512, canonical quality gate stays ub512.

Clean numbers on the final build (GPU cooled, one job at a time):

| prompt | pristine b12973 | v2.6 `-ub 16384` | delta | vs Gufo native |
| --- | --- | --- | --- | --- |
| pp8192 | 1095 | **2388** | **+118%** | 93% |
| pp16384 | 1005 | **2214** | **+120%** | - |
| pp32768 | 1106 | **2121** | **+92%** | 86% |
| pp65536 | 849 | **2040** | **+140%** | 83% |
| tg128 | 32-35 | 42-44 | +30% | 79% (55) |
| MTP | - | 62 code / 54 prose | - | 84% / 73% (74) |

Quality: 32-case gate 31/32 (only the pristine-baseline `json/string_array`),
needle 4/4; PPL 16K en +0.10% / zh +0.36% (1 sigma 1.7%), 32K en -0.01%.
Peak RSS 16.1 GB at ub16384 (64K context). Decode path untouched.
