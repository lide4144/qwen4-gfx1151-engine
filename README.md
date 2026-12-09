# qwen4-gfx1151-engine

Hardware-specialised inference engine work for **Qwen4-35B-A3B** on AMD
**Strix Halo** (Ryzen AI Max+ 395, Radeon 8060S, gfx1151, RDNA3.5, 124 GB unified
memory, ROCm 10.x). A deep **llama.cpp fork** (upstream b12973 + 42 patches,
20+ kernel-level optimizations) with reproducible measurements, quality gates and
a web dashboard.

面向 AMD Strix Halo（gfx1151）的 Qwen4-35B-A3B 推理优化：llama.cpp 深度 fork，
42 个 patch、20+ 项 kernel 级优化，带快照对比测量、质量门禁、Web 状态看板和多平台部署。

## Results (same box, same model; counterbalanced A/B + quality gates)

Model: `Qwen4-35B-A3B-Q4_K_M.gguf` (36 GB). Prefill flags `-b 16384 -ub 16384 -fa on`.

| metric | pristine llama.cpp b12973 | **this fork (v2.6)** | delta | vs Gufo* |
| --- | --- | --- | --- | --- |
| prefill 8K | 1,095 tok/s | **2,388** | **+118%** | 93% |
| prefill 16K | 1,005 | **2,214** | **+120%** | – |
| prefill 32K | 1,106 | **2,121** | **+92%** | 86% |
| prefill 64K | 849 | **2,040** | **+140%** | 83% |
| decode (AR) | 32–35 tok/s | **42–44** | +30% | 79% |
| MTP speculative | – | **62 code / 54 prose** | – | 84% / 73% |
| 8K→64K attenuation | -22% | **-5.5%** (after QSA work) | – | -4.1% |
| 32-case quality gate | 31/32 | **31/32** (same failing case) | parity | parity |

\* Gufo v0.40 (MIT reference engine) on the same machine, measured by us; it uses a
different weight quant (UD-Q4_K_XL), so treat it as a reference point, not a like-for-like.
Absolute numbers move with temperature (~0.5%/°C); every delta above is from
counterbalanced A/B runs, not single measurements.

## Quick start

```bash
# 1) upstream + patches
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 59b7165 && git am /path/to/qwen4-gfx1151-engine/fork-patches/*.patch

# 2) build (ROCm reference target; see docs/INSTALL.md for CUDA/Vulkan/CPU/macOS/Windows)
cmake -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --target llama-server llama-bench -j"$(nproc)"

# 3) run (agent preset: 131k ctx, f16 KV, wide prefill, dashboard on :8090)
MODEL=/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  BIN=$PWD/build-hip/bin scripts/serve.sh --dashboard
```

Benchmark the same config:

```bash
scripts/serve.sh --bench          # llama-bench 8K/32K/64K, cooled-box measurements
```

## Web dashboard

![dashboard](docs/assets/dashboard.png)

`scripts/dashboard.py` is a **zero-dependency** (stdlib only) web UI on `:8090`:
live health, model/context, backend, busy slots, prompt/decode token counters,
tokens/s sparkline, auto-refresh. Start with `scripts/serve.sh --dashboard` or as a
service (below).

## Connect agents

llama-server exposes an OpenAI-compatible API (`/v1/chat/completions`,
`/v1/models`, `/slots`, `/metrics`), so any OpenAI-compatible agent/UI can use it.
See **[docs/AGENT_INTEGRATION.md](docs/AGENT_INTEGRATION.md)** for tested recipes:
Codex CLI, Cline/Continue, Open WebUI/LobeChat, DSH/OpenClaw, MCP tool use, routing.

## Install on other platforms

See **[docs/INSTALL.md](docs/INSTALL.md)**: Linux + ROCm (reference), Linux + CUDA,
Windows (Vulkan / HIP SDK), macOS Metal, CPU, and Docker (Vulkan/ROCm images).

## Autostart

```bash
scripts/install-autostart.sh systemd   # Linux: systemd --user units (engine + dashboard)
scripts/install-autostart.sh launchd   # macOS: LaunchAgent
# Windows: deploy/windows/install-service.ps1 (NSSM services)
# Docker:  docker compose -f deploy/docker/docker-compose.yml up -d
```

## Repository layout

```
fork-patches/        42 patches on llama.cpp b12973 (the actual engine changes)
docs/                per-stage reports, INSTALL, AGENT_INTEGRATION, STATUS, RESUME
scripts/             serve.sh, dashboard.py, install-autostart.sh, bench helpers
deploy/              systemd / launchd / Windows / Docker launch configs
i4r-moe/             standalone int4-WMMA MoE feasibility benchmark (source only)
patches/             archived experimental patches (rejected variants, kept for evidence)
```

## What is implemented

All features are on by default on gfx1151 and each has an environment kill switch
(see `docs/STATUS.md`):

- **LDS-decoding grouped MoE** (Q4_K/Q6_K stay compressed, decoded per lane in
  shared memory, fused gate+up/SwiGLU and down+reduction) — MoE 1.77x, +17% e2e.
- **QSA sparse attention**: mask-free sparse FA, fused exact indexer/top-k,
  in-kernel union with direct KV addressing and a 2-level software pipeline —
  32K +10.9%, 64K +13.2%, attenuation -20% -> -5.5%.
- **Wide prefill** (fused MoE cap raised to 16K tokens) — `-ub 16384` supported.
- **Fused GDN projection + 4-tap conv + SiLU**, **fused attention projection**
  (QKV+norm+RoPE+KV write), **hyper-connection decode chain** (single launch,
  Q8_0 weights), **MTP draft shortlist** + multi-token verification fusion.
- **Last-layer non-logit row skip** (bit-exact).
- **Measurement/quality tooling**: snapshot A/B, cooldown, counterbalanced ABBA,
  PPL/KLD, 32-case quality gate, long-context needle; ~half of candidate
  optimizations were rejected by these gates (data kept in `docs/`).

## Docs

`docs/STATUS.md` is the single-page state; `docs/INSTALL.md` and
`docs/AGENT_INTEGRATION.md` are the deployment guides; per-stage reports live next
to them (`p3-wide-prefill-report.md`, `qsa-*.md`, `gufo-longctx-analysis.md`, ...).
`docs/RESUME.md` is a plain-language project summary for CV/interview use.

## License and attribution

MIT (see `LICENSE`). The fork is based on llama.cpp (MIT). The QSA in-kernel union
and last-layer row-skip designs are adapted from GuFo v0.40 (MIT); attribution is
in `NOTICE`. The repository does **not** include model weights. Qwen4 model weights
are distributed by their publisher under their own license.

## Status

Reference results were produced on ROCm 10.1 / HIP 7.16, gfx1151, kernel 6.16.
Builds on other backends are supported by llama.cpp but the tuned kernels are
gfx1151-gated and fall back to upstream code paths.
