# P6 (Q8-trunk i4r) + P4 (HC-up fused epilogue) — results

Tree: `llama.cpp` @ `2385f31` + uncommitted changes (5 files, see §1). Pristine
snapshot: `llama-pristine-2385f31/build-hip` (`git archive` of 2385f31).
Date: 2026-12-06. Host: `lide-ROG-Flow-Z13-GZ302EA` (gfx1151, 124 GB UMA, ROCm 10.0).

TL;DR

1. **P4 lands**: HC-up gate GEMM + sigmoid/mix/mean epilogue as one WMMA kernel.
   pp8192 **+1.77 %** vs pristine (median, paired +1.24/+1.83/+2.18), env-off control
   **+2.02 %**. PPL parity clean (within ±0.22 %), backend ops pass, greedy differs only
   in near-tie word choices. Default **on**, `LLAMA_HIP_QWEN4_HC_UP_FUSED=0` disables.
2. **Q8-sourced i4r works and is better than Q4-sourced**: quality gate **31/32 twice**
   (only `json/string_array`), WikiText en **+0.74 %**, zh **+1.16 %**, Tiny Shakespeare
   **+4.89 %** (was +6.30 % with the Q4-sourced repack; −22 %). Prefill **+29.2 %**
   (pp8192) / **+26.4 %** (pp16384) over the Q8 trunk. Absolute quality beats the Q4
   trunk default on en and Shakespeare. It is still ~13-14 % slower than Q4-trunk i4r
   at equal context and needs ~80 GB of RAM, so the preset stays opt-in.

## 1. Files changed (uncommitted)

| file | change |
|---|---|
| `ggml/src/ggml-cuda/dsv4-hc.cu` | +229: `qwen4_hc_up_gate_mix_kernel` (128x128 w4x2 f2x4 k32 t256, single LDS buffer, branch permutation in the staging path) + gfx1151-gated dispatch in `ggml_cuda_op_qwen4_hc_gate_mix()` |
| `ggml/src/ggml-cuda/moe-i4r.cu` | +41/−? : `original_value(block_q8_0)`, block-size-generic `source_value<>()`, Q8_0/Q4_K/Q6_K repack dispatch |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | i4r prepare accepts Q8_0 experts (only when i4r is on) |
| `ggml/src/ggml-cuda/moe-ffn-qwen4.cu` | `ggml_cuda_moe_ffn_qwen4_supported()` accepts Q8_0 experts |
| `src/models/qwen4exp.cpp` | fused MoE op offered for a Q8_0 trunk **only when `LLAMA_HIP_QWEN4_I4R=1`**, so the default Q8 graph is unchanged |

No weight repack is needed for P4. For P6 the int4 experts are repacked from whatever the
GGUF holds (Q4_K/Q6_K as before, or Q8_0 from a UD-Q8_K_XL trunk).

Build: `cmake --build build-hip --target llama-bench llama-cli llama-perplexity llama-server -j 24`
(clean, no compile fixes).

## 2. P4: counterbalanced pp8192 (pristine vs patched)

`llama-bench -p 8192 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on`, A/B/B/A/A/B,
temp ≤ 58 C inside the runs, `foreign=0` at every start/end, medians.

| arm | tok/s | median |
|---|---|---|
| A pristine 2385f31 | 1576.81, 1582.76, 1577.71 | 1577.71 |
| B patched (P4 on) | 1605.61, 1617.28, 1597.26 | **1605.61** |

Median **+1.77 %**, paired +1.83 / +2.18 / +1.24 %. Attribution (same binary, env off):
on 1632.87 / 1606.17 / 1606.12 (median 1606.17), off 1574.34 / 1571.23 / 1583.75 (median
1574.34) → **+2.02 %**; the off arm matches pristine (0.2 %, noise).

Kernel evidence (`rocprofv3 --kernel-trace`, pp2048): 316 dispatches of
`hc_up_wmma::qwen4_hc_up_gate_mix_kernel` at **0.285 ms/call**; the old
`qwen4_hc_pre_gated_bf16` (0.372-0.397 ms/call with the hipBLAS gate GEMM) is gone.
Per-pass saving ≈ 640 calls × 0.09-0.11 ms ≈ 60-70 ms, i.e. the measured ~+1.8 %.

## 3. P4 parity

PPL, wikitext-2 en + zh, 8 x 2048, f16 KV, `-fa on` (each cell reproduced exactly twice):

| arm | en | zh |
|---|---|---|
| P4 off | 5.4188 | 32.2883 |
| P4 on | **5.4152 (−0.066 %)** | **32.2163 (−0.223 %)** |

Slightly *better*, not a regression: the old path rounded the gate tensor to bf16 before
`sigmoid`; the fused epilogue uses the f32 accumulator (matches the CPU reference at
1.7e-07, see `wmma-gemm-probe/`). Same reason the greedy outputs are not byte-identical:
en/zh differ only in the banner/loading spinner, `long` in one near-tie phrase
("all winter" vs "over the winter"), `code` in reasoning wording; content and structure
identical on all four prompts.

`test-backend-ops test -b ROCm0`: `DSV4_HC_PRE` 2/2, `DSV4_HC_POST` 2/2,
`MUL_MAT type_a=q4_K|q6_K|bf16` 2/2 each — all OK. (P4 is a graph fusion, so the
model-level gates above are its correctness check.)

**Verdict: land (+1.8-2.0 % ≫ +0.4 % bar), default on.**

## 4. P6: Q8 trunk + i4r

Model: `UD-Q8_K_XL` shards 1+2 (62 GB, 58 GiB, experts Q8_0). Preset:
`LLAMA_HIP_QWEN4_I4R=1 LLAMA_HIP_QWEN4_I4R_MODE=gu LLAMA_HIP_QWEN4_I4R_DOWN_MOD=2`.
Load-time repack: 40 layers, **13 200.86 MiB in 7.35 s**.

### 4a. PPL (8 x 2048 wiki / 16 x 2048 Shakespeare, f16 KV, `-fa on`)

Every value reproduced exactly twice.

| corpus | Q4 trunk default | Q8 base | Q8 i4r gu | **Q8 i4r gu+down/2** | Q8 i4r full | Q4-trunk i4r, documented Δ |
|---|---|---|---|---|---|---|
| WikiText en (8x2048) | 5.4188 | 5.3338 | 5.3493 (+0.29 %) | **5.3734 (+0.74 %)** | 5.3967 (+1.18 %) | +0.78 % |
| WikiText zh (8x2048) | 32.2883 | 32.1655 | – | **32.5395 (+1.16 %)** | – | +0.78 % (en-relative) |
| Tiny Shakespeare (16x2048) | 1.8005 | 1.6403 | 1.7231 (+5.05 %) | **1.7205 (+4.89 %)** | 1.7540 (+6.93 %) | +6.30 % |

Reading:

* The int4 cost drops from **+6.30 % → +4.89 %** on Tiny Shakespeare (−22 % of the cost,
  in line with the external +6.3 %→+4.9 % validation) and from +0.78 % → +0.74 % on
  WikiText en. (The Q4-trunk i4r column is the documented 02a8309-era delta; it was not
  re-measured on an absolute PPL basis.)
* **Absolute** Q8+i4r quality is better than the Q4-trunk default on en (5.3734 vs 5.4188)
  and Shakespeare (1.7205 vs 1.8005); zh is 0.78 % worse than Q4 default.
* gu-only is the best WikiText point (+0.29 %) but is not better on Shakespeare
  (+5.05 %) and gives up speed; full int4 down is worse on every corpus. **gu+down/2 is
  the best speed/quality point.**
* The A4 activation quantisation is still the wall on Tiny Shakespeare (down/2 and gu
  are within 0.16 pp of each other there), exactly as in the Q4 analysis.

### 4b. 32-case quality gate (llama-server, f16 KV, 131072 ctx, `-fa on`)

| arm | run 1 | run 2 | failures |
|---|---|---|---|
| Q8 + i4r gu+down/2 | **31/32** | **31/32** | `json/string_array` (gate-flaky case HEAD also fails) |
| Q8 base | 30/32 | – | `tools/file_limit`, `json/string_array` |

Meets the ≥ 31/32 bar, twice, on the arm that matters.

### 4c. Prefill / decode (Q8 base vs i4r, ABBA ×3, `-p 8192,16384 -n 0`)

| test | Q8 base | Q8 + i4r | delta |
|---|---:|---:|---:|
| pp8192 | 1201.30, 1189.41, 1189.47 (med 1189.47) | 1535.40, 1537.22, 1538.14 (med 1537.22) | **+29.2 %** |
| pp16384 | 1112.23, 1106.82, 1110.03 (med 1110.03) | 1403.03, 1403.36, 1402.64 (med 1403.03) | **+26.4 %** |
| pp128 | 396.03, 598.15, 596.18 (med 596.18) | 683.55, 679.91, 689.42 (med 683.55) | +14.7 % |
| tg128 | 20.21, 23.98, 24.34 (med 23.98) | 23.92, 23.96, 23.89 (med 23.92) | −0.2 % (no regression) |

Same-binary Q4 trunk reference (`-m Q4_K_M`, env on):
pp8192 1790.11 / 1786.76 / 1788.43 (med **1788.43**, +11.4 % over the Q4 default 1605.61),
pp16384 1611.62 / 1610.52 / 1612.44 (med **1611.62**). The old 1604/1399 numbers predate the
dense-path fusions, so i4r's relative gain shrank from +15.6 % to +11.4 % while absolute
throughput grew.

**Q8+i4r vs Q4+i4r (same binary): −14.0 % pp8192, −12.9 % pp16384.** vs the Q4 *default*
(no i4r): −4.3 % pp8192, ~parity pp16384. Q8 base is −26 % pp8192 vs Q4 base, so i4r
recovers most of the Q8 penalty but not all of it.

### 4d. Memory (124 GB UMA)

* Weight buffers from the load log: `ROCm0 model buffer 36 488 MiB` +
  `ROCm_Host model buffer 21 268 MiB` (= 58 GiB trunk) + **I4R packed 13 200.86 MiB**.
* Peak system use during the 131072-ctx quality gate: **84.6 GB used**, `MemAvailable`
  min **36.4 GB** (idle baseline 116.5 GB) — i.e. ~80 GB footprint incl. KV/compute.
  Buffer split for the gate server: 85 GB used / 29 GB free.
* Process max RSS (Q8, i4r on and off): 22.5 GB — the UMA device allocations are not in
  RSS, so use the system numbers above.
* 131072-ctx quality gate pushed the edge sensor to 95-96 C (same class as earlier gate
  runs on this box); all timing runs started at ≤ 50 C and stayed < 70 C.

## 5. Recommendation

* **P4: keep, default on.** +1.8-2.0 % pp8192, parity clean, no layout/repack cost.
* **i4r on the Q8 trunk: recommend as the opt-in 4-bit preset, default stays off.**
  Preset: `LLAMA_HIP_QWEN4_I4R=1 LLAMA_HIP_QWEN4_I4R_MODE=gu LLAMA_HIP_QWEN4_I4R_DOWN_MOD=2`.
  It passes the quality gate twice, cuts the sensitive-corpus cost by ~22 % vs the
  Q4-sourced repack, and gives +29 % prefill on the same trunk.
* Caveats to document for users: Q8 trunk needs ~80 GB RAM, is 13-14 % slower than the
  Q4 trunk i4r at equal context (4 % slower at 8K vs Q4 default, parity at 16K), and the
  +1.5 % small-corpus PPL bar on Tiny Shakespeare is still missed (+4.89 %). The local
  default therefore remains Q4_K_M without i4r; Q8+i4r is the quality-first opt-in.

## 6. Repro

```
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:/opt/rocm/lib
# P4 A/B
build-hip/bin/llama-bench -m Q4_K_M -p 8192 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on
LLAMA_HIP_QWEN4_HC_UP_FUSED=0 ...   # off control
# Q8 i4r
LLAMA_HIP_QWEN4_I4R=1 LLAMA_HIP_QWEN4_I4R_MODE=gu LLAMA_HIP_QWEN4_I4R_DOWN_MOD=2 \
  build-hip/bin/llama-bench -m <UD-Q8_K_XL-00001-of-00002.gguf> -p 8192,16384 -n 0 -r 1 \
  -ngl 999 -t 8 -b 4096 -ub 1024 -fa on
```

Artifacts: `results/p6-p4-q8/` (`ab_p8192.csv`, `abenv_p8192.csv`, `ppl_a.txt`,
`backend.txt`, `ppl_q8.txt`, `bench_q8.csv`, `dec_q8.csv`, `q4i4r.csv`, `quality-q8*.json`,
scripts). Binary snapshots: patched `llama.cpp/build-hip`, pristine
`llama-pristine-2385f31/build-hip` (built from `git archive 2385f31`).
