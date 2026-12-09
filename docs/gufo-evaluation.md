# Gufo v0.40.0 on Strix Halo (gfx1151) — install, benchmark, quality gate

Date: 2026-12-06. Host: `lide-ROG-Flow-Z13-GZ302EA` (Ryzen AI Max+ 395, 40 CU
gfx1151, 121 GiB LPDDR5X, kernel 7.0.0-34-generic, host ROCm `amdrocm` 10.0.0
pre4). Model: `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (two shards, 24.72 +
11.52 GB). Engine: Gufo **v0.40.0** (`gufo_0.40.0-1_amd64.deb`,
commit `37f2000`, released 2026-12-04), run from the official
`gufo-runtime` container (ROCm 10.1.0 userspace).

**Verdict in one line:** Gufo works on this box, matches llama.cpp on our quality
gate (31/32, same single failure), and is the faster engine when it runs — but
the install path is a container-only workaround here, and its numbers land at
75–90 % of the published table. Not yet the recommended default; see §9.

---

## 1. Install path

### 1.1 What did not work: the `.deb`

`dpkg -i gufo_0.40.0-1_amd64.deb` unpacks but cannot configure on Ubuntu 24.04 +
ROCm 10.0:

```
gufo depends on amdrocm-blas-host10.1 (>= 10.1.0~pre3)        -> not installed
gufo depends on amdrocm-runtime10.1 (>= 10.1.0~pre3)          -> not installed
gufo depends on libicu76 (>= 76.1-1~)                         -> not installed
gufo depends on libwebp7 (>= 1.5.0)                           -> have 1.3.2
gufo depends on amdrocm-runtime10.1 (>= 10.1.0-3)             -> not installed
gufo depends on amdrocm-blas10.1-gfx1151 (>= 10.1.0-3)        -> not installed
/usr/bin/gufo: error while loading shared libraries: libicuuc.so.76
```

No candidate exists in the configured repos (`rocmradeon/26.14`, Ubuntu noble);
the package is built for Debian 13 / Ubuntu 26.04 against ROCm 10.1. Installing
ROCm 10.1 system-wide would replace the 10.0 runtime that our existing llama.cpp
builds link against, so this route was abandoned deliberately.

### 1.2 What worked: the official runtime container

```sh
git clone --depth 1 https://github.com/gufo-org/gufo.git ~/Projects/gufo-src
docker pull --platform linux/amd64 ghcr.io/gufo-org/toolboxes/gufo-runtime:latest   # 3.77 GB
```

`gufo diagnose` inside the container (GPU passthrough via `/dev/kfd`,
`/dev/dri`, `/dev/accel/accel0`, `--group-add 44 --group-add 992`):

```
Engine Revision : 0.1.0         Pinned Toolchain : ROCm 10.1.0
GPU Architecture: AMD Radeon 8060S Graphics [gfx1151, 40 CUs]
System Memory   : 121 GiB        ROCm Version     : 10.1.0
Compatibility Verdict: [supported]   (platform, gpu, kernel_driver all PASS)
Overall Status  : [WARN]
  [WARN] gtt: GTT limit 112.0 GiB is well below RAM less 4 GiB (117.5 GiB);
         boot with amdgpu.gttsize=120316 ttm.pages_limit=30800896
```

The wrapper used for every command below:

```sh
#!/usr/bin/env bash   # /home/lide/gufo.sh
IMG=ghcr.io/gufo-org/toolboxes/gufo-runtime:latest
exec docker run --rm -i --network host \
  --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
  --group-add 44 --group-add 992 --security-opt seccomp=unconfined \
  --ulimit memlock=-1 \
  -v /home/lide/models/qwen4-q4xl:/models:ro \
  "$IMG" gufo "$@"
```

### 1.3 Serve (documented configuration)

```sh
docker run -d --name gufo-serve --network host \
  --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
  --group-add 44 --group-add 992 --security-opt seccomp=unconfined \
  --ulimit memlock=-1 -v /home/lide/models/qwen4-q4xl:/models:ro \
  ghcr.io/gufo-org/toolboxes/gufo-runtime:latest \
  gufo serve llm --host 127.0.0.1 --port 18090 \
    --model /models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --speculative mtp --sessions 2 --context 32768 \
    --served-model-name qwen4-gufo
```

Startup log (10.4 s to ready):

```
[gpu]   event=queue_budget kind=llm observed=5 budget=8 expected_max=3 cap=2
[loader] event=load_started kind=text artifact=...-00001-of-00002.gguf rss_mib=123
[loader] event=load_phase phase=sessions rss_mib=5820 host_available_mib=43087
[cache] event=configured sessions=2 capacity_bytes=17298974720 ram_cache=on
[sampling] event=defaults thinking=on temperature=1 top_k=20 top_p=0.95
           repeat_penalty=1 repeat_last_n=64
[loader] event=load_completed elapsed_ms=10448 model=qwen4-gufo sessions=2
         context_tokens=32768 speculative=mtp draft_limit=7 disk_cache=off
         rss_mib=7799 gpu_device_used_mib=75451 gpu_device_total_mib=114688
[server] event=listening address=http://127.0.0.1:18090
```

A second instance was started for the full-context gate with
`--sessions 1 --context 131072` on port 18091 (load 15.2 s,
`gpu_device_used_mib=81997`).

---

## 2. Benchmarks

`gufo bench -p <n> -n 128 -r 2` (greedy, thinking off, model reloaded per run).
Our numbers are the median of the clean runs; the box was otherwise idle and
GPU temperature stayed at 66–81 °C (no throttle).

### 2.1 Gufo vs its own published table

| Workload | pp tok/s | tg tok/s | drafts kept | Doc pp | Doc tg | pp % | tg % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR, p2048 | 2,495 | 53.9 | – | 3,336 | 58.2 | 75 % | 93 % |
| AR, p8192 | 2,527 | 53.8 | – | 3,280 | 56.3 | 77 % | 96 % |
| AR, p32768 | 2,469 | 52.8 | – | 3,123 | 56.2 | 79 % | 94 % |
| MTP, p2048 | 2,378 | 71.6 | 56/100 (56 %) | – | 82.1 | – | 87 % |
| MTP, p8192 | 2,378 | 74.0 | 56/100 (56 %) | – | – | – | – |
| MTP, p32768 | 2,311 | 74.3 | 56/100 (56 %) | – | – | – | – |

Reference points: `-p 2048 -n 128 -r 1` gave 2,617/54.2, `-r 3` 2,525/55.1, so
run-to-run spread is ≈±3 %. `-p 4096 -n 64` gave 2,552/54.7. The built-in MTP
head is the one in `blk.40` (Q5_K re-encoded to Q8_0 at load); acceptance (56 %)
reproduces the doc exactly, generation speed is 87–90 % of it.

### 2.2 Gufo vs our llama.cpp fork (same box, same weights family)

| Metric | our fork (measured earlier) | Gufo v0.40.0 | Delta |
| --- | ---: | ---: | ---: |
| pp8192 tok/s | 1,571–1,606 | 2,527 | **+58–61 %** |
| pp16384 tok/s | 1,360 | ~2,500 (p32768 2,469) | **+82 %** |
| AR decode tok/s | 39–40 | 52.8–53.9 | **+35 %** |
| MTP decode tok/s | 50–52 (`n_max2`) | 71.6–74.3 | **+38–43 %** |
| quality gate | 31/32 | 31/32 | tie |

Caveat: the fork numbers were taken on a different day and context setting
(131k KV f16); the comparison is indicative, not a counterbalanced ABBA run.

### 2.3 A trap worth knowing: memory pressure poisons the numbers

The first two bench runs after stopping a server read **1,799/30.4** and
**1,801/30.4**, and MTP at depth read 43.5/36.8 in one window. They were not
real: a just-stopped Gufo server leaves ~45–82 GB of GTT mapped, and the next
process starts against ~20–26 GiB of available RAM. With memory settled
(~60 GiB available) the same commands reproduce 2,500/54 and 74 MTP. **Leave
≥60 GiB free and wait ~30 s between Gufo processes**, otherwise measurements
(and real serving) are heavily degraded. This is the single most important
operational caveat found.

---

## 3. Quality gate (our 32 cases)

`/home/lide/Projects/strix-halo-qwen4/quality/run_quality.py`, default sampling,
thinking on, `--timeout 900`.

| Section | Gufo @32k / 2 sessions | Gufo @131k / 1 session | llama.cpp baseline |
| --- | ---: | ---: | ---: |
| tools (12) | 12/12 | 12/12 | 12/12 |
| json (8) | 7/8 | 7/8 | 7/8 |
| code (8) | 8/8 | 8/8 | 8/8 |
| needle (4 sizes) | 2/2 (32k ctx limit) | 4/4 | 4/4 |
| **total** | **29/30** | **31/32 (96.9 %)** | **31/32 (96.9 %)** |
| avg s/case | 2.18 | 4.88 | 13.20 |

Reports: `docs/gufo-quality-32k.json`, `docs/gufo-quality-131k.json`.

Both engines fail the **same** case, `json/string_array`
("JSON values differ from request") — a harness strictness edge case, not an
engine regression. Gufo is actually ~2.7× faster per case than the baseline
(4.9 s vs 13.2 s), partly MTP, partly a much shorter average thinking budget.

Flags that matter for this comparison: Gufo has **no KV-cache quantization
option at all** (no equivalent of `--cache-type-k/v`); KV is whatever the engine
uses internally (f16). `--cache-ram-bytes` defaults to half of free RAM capped
at 32 GiB (17.3 GB granted here). Reasoning defaults are `--think on`,
`--reasoning-effort auto` (= the model's `high`).

---

## 4. Sanity prompts (en / zh / code)

- **en** (why UMA helps an MoE on a laptop APU): three correct, non-repetitive
  sentences, 577 tokens in 13.2 s (44.6 tok/s, 62 % drafts kept).
- **zh** (同一问题中文): coherent, no repetition, 44.1 tok/s. One factual slip:
  it attributed the memory bandwidth to "Apple 这类平台" instead of the APU.
- **code** (merge_intervals with doctest): with `max_tokens` 900 the request
  ended at `finish=length` with **zero visible content** — all 900 tokens went to
  reasoning. With 3,000 tokens it produced a correct implementation, but the
  first draft contained a mangled doctest fragment (`[]  [:0] or [20, 25]`) and
  the model then rewrote the function cleanly. Sampling defaults are
  `temperature=1, top_p=0.95`, i.e. not greedy, so this is partly sampling noise.

Chat-template / reasoning notes: Qwen4 uses `low`/`high`/`xhigh`; Gufo maps
`minimal`/`low → low`, `medium`/`high → high`, above that `→ xhigh`, and accepts
`reasoning_effort` per request (verified: `low`/`high`/`xhigh` accepted, no
error; the trivial prompt made the effect invisible). `--max-tokens` /
`max_tokens` counts reasoning tokens, so clients must budget 2–3× what they
expect for the answer.

---

## 5. Memory

| Configuration | GPU-visible (`gpu_device_used_mib`) | Container RSS | Host available |
| --- | ---: | ---: | ---: |
| `--sessions 2 --context 32768` | 75,451 / 114,688 MiB (66 %) | 10.9 GiB | 71 → 26 GiB |
| `--sessions 1 --context 131072` | 81,997 / 114,688 MiB (72 %) | 12.9 GiB | 32 → 20 GiB |

Gufo maps the weights into GPU-visible GTT instead of `mmap`-ing them into the
process, so `docker stats` (≈11–13 GiB) understates the footprint — the real
number is the 40–82 GB of GTT the task description predicted. The 112 GiB GTT
cap reported by `gufo diagnose` is the binding limit: 131k × 1 session fits,
131k × 2 sessions would not without the boot parameters it suggests
(`amdgpu.gttsize=120316 ttm.pages_limit=30800896`).

---

## 6. 8K / 32K prompt cross-check

Done as part of §2 (`gufo bench -p 8192`, `-p 32768` with `--context 32768` on
the server side; bench itself reloads the model at native context). Results:
pp 2,527 → 2,469 tok/s and AR 53.8 → 52.8 tok/s from 8k to 32k depth, MTP
74.0 → 74.3 tok/s. Gufo's long-context decay is much flatter than llama.cpp's
(our fork: pp8192 1,571 → pp16384 1,360 = −13 %). Serving 131k worked: the four
needle cases (8k/32k/64k/128k tokens) averaged 17.7 s each, all passed, and no
request hit the context limit.

---

## 7. Caveats

1. **Container-only install here.** The `.deb` needs ROCm 10.1 and Debian-13+
   libs. The container runs ROCm 10.1 *userspace* on the host's 10.0 *kernel
   driver*; the 75 % prefill gap to the published table may well be that
   mismatch, not the engine.
2. **Memory sensitivity** (§2.3) — the difference between 74 and 37 tok/s MTP.
3. **GTT cap** 112 GiB, below RAM−4 GiB; only one 131k session fits.
4. **No KV quant flag**, no `--cache-type` equivalent; f16 KV only.
5. **Default sampling is not greedy** (T=1, top_p=0.95) and thinking is on, so
   the quality gate is not deterministic run-to-run.
6. First-run numbers were contaminated by another agent's leftover
   `llama-server` holding the GPU; all numbers reported above are from clean,
   idle-GPU runs (verified 66–81 °C, ≤52 W package, no other engine process).
7. Bench pp for MTP at 32k had ±525 tok/s variance in one window (memory
   pressure again); the clean isolated re-run is the one reported.

---

## 8. What is reusable for our MIT-licensed work

Gufo is MIT (`Copyright (c) 2026 gufo contributors`). Copying code requires
keeping the copyright + permission notice (root `LICENSE`, plus
`THIRD_PARTY_NOTICES.md` and `licenses/` for its own vendored bits); a
file-level "adapted from gufo-org/gufo v0.40.0, MIT" header is the practical
way to comply. Note that `src/families/qwen/qwen4exp_mmq/` is itself **adapted
from llama.cpp** (`ggml/src/ggml-cuda`, commit `5c0e946`), so that part is
effectively upstream code and can be taken back with no new obligation.

Worth reading/porting, in rough order of value:

- **WMMA causal attention with packed sparse rows** (`qwen4exp_engine/rocm/
  kernels_attention.hip.cpp`, QSA indexer + block selection): their ablation
  says pp2048 +10 %, +18 % at depth 8192. Directly relevant to the QSA work.
- **Fused attention / SSM+conv / HC-down / HC-mix prefill GEMMs** at Qwen4
  widths (+7 % pp) and the **Q5_K routed-down kernel** (+15 % pp, and KL to F32
  0.0348 → 0.0289).
- **One-launch decode HC mixer at rank 256** (+3.6–4.6 % tg) and **native Q6_K
  output head** (+3 % tg).
- **Sparse-mask word compaction** (`kListCapacity` 4×512 → 2×512): measured
  *negative* — keep as evidence of what not to try.
- **MTP integration**: built-in `blk.40` head, Q5_K→Q8_0 re-encode at load,
  `draft_limit=7`, per-request `draft_tokens`/`draft_tokens_accepted`
  accounting (56 % here — a very useful acceptance benchmark for MTP work).
- **Component/continuation cache** with SDMA restore and RAM/disk checkpoints —
  built for agents that resend long conversations; a different axis from raw
  tok/s and the obvious thing for our fork to borrow next.
- `docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md` — ~50 measured
  accept/reject ablations on this exact box; worth reading before repeating
  experiments.

---

## 9. Verdict

**Do not make Gufo the default runtime yet; keep it as the reference
implementation and the performance target.**

For it:
- It runs on this box without touching the system ROCm, in one container.
- Quality is equal to llama.cpp on our gate (31/32, same failing case) and it
  serves the same case ~2.7× faster.
- It is materially faster than our fork: +58–61 % prefill at 8k, +35 % AR
  decode, +38–43 % MTP decode, with flat long-context decay.
- MTP acceptance matches the published 56 %; the built-in head needs no sidecar.

Against it:
- Container-only install on this OS/ROCm combination; the `.deb` is unusable.
- 75 % of the published prefill (likely the 10.1-userspace-on-10.0-kernel
  mismatch — worth re-testing if the host ever moves to ROCm 10.1).
- Performance collapses if memory has not settled (74 → 37 tok/s), which makes
  it a fragile choice for an unattended server on a shared box.
- GTT cap allows only one 131k session; no KV quantization.
- Default non-greedy sampling + thinking-on-by-default need explicit client
  handling.

Next steps if we want to adopt it: (a) benchmark on a host with ROCm 10.1
matching the kernel driver, (b) pin the boot GTT parameters from `gufo diagnose`,
(c) re-run an ABBA against our fork with counterbalanced ordering, (d) decide
whether to port the QSA/WMMA attention and the HC mixer rather than depend on
the package.

---

## Appendix: exact commands

```sh
# download (36.2 GB)
/home/lide/.venvs/hf/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --local-dir /home/lide/models/qwen4-q4xl

# bench (AR / MTP)
M=/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
/home/lide/gufo.sh bench --model $M -p 2048 -n 128 -r 2
/home/lide/gufo.sh bench --model $M -p 8192  -n 128 -r 2 --speculative mtp --mtp-model $M -v

# quality (32 cases, 131k context)
python3 ~/Projects/strix-halo-qwen4/quality/run_quality.py \
  --base http://127.0.0.1:18091/v1 --model qwen4-gufo-131k --timeout 900 \
  --out ~/Projects/qwen4-gfx1151-engine/docs/gufo-quality-131k.json
```

## ROCm 10.1 upgrade + native Gufo (2026-12-06)

The box now runs ROCm 10.1 (26.16 repo): `/opt/rocm/core-10.1`, HIP 7.16 /
LLVM 24; the llama.cpp fork was rebuilt against it and performs within noise of
the 10.0 build (pp8192 ~1460-1610 depending on thermal state). The 26.17 repo
only ships 10.2 and the Gufo deb needs 10.1, hence 26.16.

Native Gufo v0.40 install eventually worked after: installing `libicu76` and
`libwebp7`/`libsharpyuv0` 1.5.0 (plucky debs; older noble versions blocked the
deb), and killing a leftover Lemonade `loom-serve` process that was holding
~83 GB and 100% GPU (it was corrupting every benchmark with a 900 tok/s ceiling).

Gufo native numbers on our box (UD-Q4_K_XL, one session, 2K/8K prompt):
| test | AR | MTP (built-in head) |
| --- | --- | --- |
| pp2048 | 2785 | 2567 |
| pp8192 | 2564 | 2401 |
| tg128 | 55.1 | **74.2** |

That is 77-83% of Gufo's published table (3336 pp, 58.2 AR, 82.1 MTP) but
+55-60% over our fork's prefill and +43% over its MTP. Container numbers were
lower (2495/53.9/74). Native install notes: `LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib`,
`--speculative mtp --mtp-model <first shard>` for the built-in MTP head.
