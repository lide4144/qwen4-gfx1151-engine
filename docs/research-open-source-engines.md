# Open-source engine/kernel survey (2026-12-05)

Surveyed implementations with gfx1151/RDNA3.5-relevant kernels and what we can
borrow for Qwen4-35B-A3B on Strix Halo.

## asf0/libstrix — HIP kernel library + vLLM plugin for gfx1151
https://github.com/asf0/libstrix (docs/kernels.md)

Directly targets our box. Kernels relevant to our gaps:
- MoE prefill: `moe_gemm_bf16` (tile 64x128 up to 1024 tokens, then 128x128;
  16-row fragments holding only padding are skipped; A/W offsets hoisted before
  the K loop; occupancy from LDS) — +6..17% prefill on their models.
  `moe_w8a8_prefill` (int8 WMMA over the int8 experts, per-token activation
  quant, fused silu_and_mul into w13, 16-row padding skip) for >=1024-token
  batches; `moe_w4a8` (int4->int8 at the LDS commit) for W4 checkpoints.
- MoE decode: `moe_w4a16_decode` (wave owns 16 rows of one expert, 512-byte
  contiguous loads, routing from topk_ids without align_block_size) and
  `moe_w8a8_decode`/`moe_fp8_decode` (each touched expert streamed once for all
  its tokens).
- Qwen4 QSA sparse attention: `qsa_union_attn_bf16` / `qsa_rows_attn_bf16` —
  1.5x the gfx1151 Triton kernel on real selections; Qwen4-35B-A3B 8k prefill
  4.486 s -> 2.387 s (vLLM kernel -> strix). Precedent that the indexer/QSA path
  is a large lever.
- GDN: `gdn_chunk_fwd_k128_v128_c64_bf16` (FLA-style chunk prefill, hand-tuned
  geometry), `gdn_conv`, `gdn_post_conv`, `gdn_recoverssm` (GDN verify for
  speculative decoding — relevant to our MTP quality issue).
- Dense/decode: `w8a8_decode` (bf16 activations x int8 weights, no activation
  quant) on Qwen4-35B-A3B: decode 29.6 -> 50.2 tok/s at 1 seq, 81.9 -> 110.4 at
  4 (vs their stock path); `w8a16_skinny_gemm`, `w4a16_skinny_gemm`,
  `w4a16_stream_gemm`.
- Attention prefill/decode HIP kernels for head_dim 256 GQA 2/6/8.
- **NPU (XDNA2) prefill offload**: runs GDN `in_proj_qkvz`+`in_proj_ba` and QSA
  `qkv_proj` int8 GEMMs on the NPU while the GPU runs the rest of the layer;
  chain GEMM assembly + `libstrix_npu.so`; on by default where usable. A lever
  we have never used (the XDNA2 NPU sits idle today).
- Hardware notes that shaped their kernels: rows 4-16 KiB apart read at the same
  column offset camp on the same DRAM channels (4-8x slower) -> pad weight row
  pitch; use `ext_vector_type` staging and check
  `-Rpass-analysis=kernel-resource-usage` (uint4 arrays spilled); `strix::barrier()`
  with explicit `lgkmcnt(0)` for LDS hand-offs.

## lablup/mlxcel — PR #2098 HIP ports of fused MoE decode kernels
https://github.com/lablup/mlxcel (TECHNICAL_REPORTS/0.8/2098-rocm-fused-moe-hip-port-20261005.en.md)

HIP ports of CUDA fused gate-up + down decode MoE kernels on gfx1151:
Qwen3-30B-A3B-4bit decode 61.29 -> 62.51 tok/s (+2.0%); lesson: expert GEMV is
already ~181 GB/s so only activation/weighted-sum/index-building dispatches are
recoverable; SGY default had to drop 8 -> 2; wave32 `#error` guards are inert with
AMD clang 23 (explicit `__shfl_down(v, o, 32)` is what keeps it correct).

## warpfront/hipfire — Qwen4 MoE route on gfx1151
Already forked in this project. Its grouped symmetric-IU4 route for Qwen4 arch
gfx1151 reports pp8192 ~1775 tok/s vs ~1459 on the F16 route (GPTQ3 artifact,
BF16-reference KLD 0.1027 vs 0.0661). Kernel generators live in the Rust
`peacemaker-isa` crate (`qwen4_moe_sym`, grouped IU4 GEMM) — a reference for a
grouped, tensor-core prompt GEMM with A4 gate/down activations.

## Niko1221/Strata — RDNA3 WMMA kernels for prefill
Commit bd534a5 adds `src/prefill/wmma_gemm.{cu,h}`: dense GEMM over the RDNA3
WMMA 16x16x16 wave32 "doubled" fragment layout, templated for f16/bf16, plus
native prompt attention replacing the FP32 fallback on gfx11. Useful as a
template-writing reference (fragment layout, gfx11 ISA caveats).

## Recommended directions for our fork (mapped to measured profile)
1. **Repair the two reverted MoE fusions** (in flight): the gate+up+SwiGLU+Q8_1
   single launch previously showed +13% locally; the earlier regression was
   arg/register pressure in the generic `mul_mat_q`. If repaired: ~+10% prefill.
2. **MoE prefill tile/padding: borrow libstrix's 64x128 + padding-row-skip
   design** for the Q4_K `mul_mat_id`/fused op (~2-4 days, est +3-8% prefill).
3. **GDN chunk kernel: borrow the k128/v128/c64 chunk design** (FLA-style) to
   replace our AR-bound kernel; previously our MMA path lost on LDS/occupancy —
   their geometry may fit (2-4 days, est +2-5% prefill).
4. **QSA/indexer kernel check** against libstrix qsa_rows design (1-3 days,
   est +1-4% prefill at long context).
5. **Decode int8 W8A16 kernels** (`w8a8_decode` pattern: bf16 activations x
   int8 weights, no activation quantisation) for the dense/attention linears
   (not experts); libstrix measured 29.6 -> 50.2 tok/s on Qwen4 (their stack).
   Requires converting selected dense weights to int8 in our GGUF (quality gate
   needed). 3-5 days.
6. **NPU prefill offload** (XDNA2, 32 TOPS idle): biggest new lever but the
   largest effort (NPU driver/runtime, chain programs); libstrix is the only
   open reference. 1-2 weeks.
7. **MTP verify quality**: libstrix `gdn_recoverssm` shows a GDN-aware
   speculative verify design; our MTP loses one quality case from batch numerics.
## Bilibili lead: 防爆键盘 / Qwenox engine (2026-12-05)

Video: "继续来玩Qwen3.8-FN，Qwen4-35B有点牢" (BV1nkCwzeEAR, 14:28, up
防爆键盘, tags include `qwenox`, `gfx1151`, `qwen4`). Description literally "懒得说。";
the useful artifacts are the author's engine and its docs, not the video.

### Qwenox (github.com/IIIIIllllIIIIIlllll/Qwenox, AGPL-3.0, C++, 154 stars)
An engine customized for AI MAX 395 (Linux + Windows), currently deploys
Qwen3.8-Flash-Next only. Docs reveal the techniques behind its prefill/decode:
- **i4r expert patch**: keeps the GGUF trunk, converts only the routed experts to
  int4 with H128 rotation + per-128 f16 scales, fused gate+up, so MoE prefill runs
  on `v_wmma_i32_16x16x16_iu4` (A4 x W4 int4 WMMA, `QWENOX_MOE_A4`). Patch sizes:
  58.0 GiB for 3.8 (48L/512E), **15.47 GiB for 35B (40L/256E, dims [1024,2048])**.
  This is the same conclusion as hipfire's grouped symmetric-IU4 route
  (pp8192 ~1775 vs 1459 on gfx1151): int4-WMMA experts are the high-prefill path,
  our Q4_K MMQ (~1350 pp8192) cannot reach it by tuning.
- **MTP**: adaptive gamma (auto: up to 4 greedy drafts with confidence early stop
  theta=0.9; up to 7 sampled), plus a **draft shortlist vocabulary (QDV1)**: draft
  lm_head runs on a 151K-id shortlist (98,304 prefix + CJK + specials, 61% of 248K
  vocab), gathered rows quantized to IQ4_NL at load, verification uses the full
  lm_head (lossless). Cuts draft lm_head memory traffic on GPU.
- **NGRAM**: ngram+MTP chain drafter (off by default; only helps repetitive text).
- **PLE prefetch** (`src/ple_prefetch.h`), **YARN 512K**, KV-cache/concurrency docs,
  `PREFILL_CHUNK` env (bench uses 4096), power/Windows tuning docs.
- Weight formats: native HGN (halogen .hgn) and GGUF with an `i4r` embedded variant
  (custom GGUF tensor type 256, HGN payload layout) - i.e. a halogen-style engine.

Comments on the video (only 3): one says switching Flash-Next -> 35B "almost doubles
the speed, but capability is lacking, especially deep web research"; nothing about
engines/commands. This matches the title ("Qwen4-35B 有点牢").

### Other gfx1151 engines found in the same search
- shawnshekari/strixite (AGPL, C++, from-scratch HIP, FN to 492k context, ~50 tok/s)
- nsbradley88/talus-public (MIT, Rust, Strata fork with ggml/llama.cpp HIP kernels)
- Heretek-AI/chlorine-server (AGPL, clean-room reimplementation of halogen 0.1.3)

### Actionable implications for this project
1. **To approach the 1800 prefill target, an int4-WMMA (A4xW4) grouped expert path
   is required** - both independent projects (hipfire, Qwenox) converge on it, with
   rotation + per-128 scales to keep quality. This is a multi-week format+kernel
   project, not a tuning exercise.
2. Cheap decode win: **draft shortlist vocabulary** for the MTP head (cuts draft
   lm_head traffic ~40% on gfx1151, verification stays full-vocab/lossless).
3. Cheap prefill win: MoE register-prefetch pipelining of the K loop (the one
   untested idea from the MoE investigation, est ~+3% pp8192).
4. PLE prefetch idea can be evaluated against our 160M-row Q8 PLE table.
## gfx1151-tools / Qwenox `feat/qwen4-35b-a3b` branch — Qwen4 adaptation blueprint

The video author maintains github.com/IIIIIllllIIIIIlllll/gfx1151-tools (a
mirror of Qwenox, AGPL). Its branch `feat/qwen4-35b-a3b` (20+ commits, 2026-12-03
..12-05) is his in-progress Qwen4-35B-A3B port; commit messages document exactly
where the 35B model is "牢" and what he changed:

- `297e6e4b` dynamic GGUF detection/run for Qwen4-35B-A3B
- `1d34dbe2` enable the Prefill/Decode fusion paths that were gated on the 3.8
  shapes (d=2560/hq=24): k_gemm_wmma (gemm_k64/gw_d9/gw_d9n), hc_up_fused
  (N=8192,K=256), se_gate_up_merged (mid=512,d=2048), qsa_union, k_qsa_prep_p1;
  without them HC/dense projections fall back to hipBLASLt and QSA to per-token.
- `46041309` fix native-GGUF prefill for 35B: hipBLASLt BF16 heuristic buffer was
  only 4 entries and missed the best algo for 8192x2048, 4096x2048, 2048x4096,
  1024x2048, 2048x512, 256x8192 (extended to 32 + direct per-Pb selection);
  k_moe_gg only had BN=64 tiles; router_topk only topk=10; GGUF lacked
  hc2_skip_xb + shared-expert BF16 path; hc_down (256x8192) used slow k_gemm_wmma_v2.
- `d1f0c64d` GGUF -> i4r expert patch for 35B (40L/256E/topk8/d2048/mid512),
  deterministic +/-1 Rademacher su/sv sidecars, topk=8 templates (patch 15.47 GiB).
- `32b61208` small-P path: q8g32 multi-row GEMV LPR 16 -> 32 for cols>=2048;
  256-expert router; MoE tail fusion (dropped extra k_axpy_sg + D2D memcpy).
- `08bb5b12`/`5781701c` MTP for 35B: fix hardcoded 3.8 verify/rollback strides,
  q8g32 draft memory-conflict fix, greedy draft early stop.
- `3cd12890` long-context prefill: QSA MALL partition merge + chunked indexer -
  the sparse indexer was writing a full [count x nb] FP16 score matrix to DRAM and
  re-reading it twice (tens of GiB), and QSA union cost grew with context.
- `bd8423b3`/`391e2870` GGUF dense-layer load-time IQ4_NL quantization option
  (`QWENOX_GGUF_DENSE_Q4`) + faster dense Q4 load/decode (the UD-Q4_K_M
  "fake 4-bit" problem: dense layers + lm_head are still Q8_0 and dominate traffic).
- `cffd181c`/`bbf42ece` auto-detect embedded BF16 MTP head; auto high-frequency
  shortlist vocabulary for GGUF+MTP (QDV1).
- QSA indexer budget knob `QSA_INDEXER_BUDGET` (default 2048 tokens), PREFILL_CHUNK
  (8k default on Windows, 0=platform default), MTP_GAMMA 0=auto (greedy up to 4,
  sampled up to 7 with confidence gates 0.95/0.98), NGRAM=0 default (pure MTP).

Their docs slide (screenshot from the video) recommends for 35B:
UD-Q8_K_XL (58 GiB: PLE n-gram table 20.3 GiB = 35%, model body 37.7 GiB; dense
layers re-packed q8g32; built-in BF16 MTP head; "Q8's bandwidth cost buys only
~12% speed vs Q4, quality clearly more stable", PPL 62.12) over UD-Q4_K_M
("fake 4-bit": 80% of traffic dense+lm_head still Q8_0; PPL 59.35).

Implications for our fork:
1. Dense-layer bottleneck confirmed: for Q4_K_M the traffic is dominated by
   Q8/Q6 dense tensors + lm_head, not experts. Load-time IQ4_NL re-quantization of
   dense weights is a promising prefill/decode lever independent of MoE.
2. QSA/indexer long-context DRAM waste likely present in llama.cpp too - check
   pp65536 profile (indexer was ~0.5% at 8k but may grow with context).
3. MTP draft shortlist vocab + q8g32 bank-conflict fixes are portable decode wins.
4. The i4r route is what he uses for 35B prefill; our standalone bench validates
   1.73x on the MoE block.
