# i4r-moe — int4-WMMA (A4 x W4) grouped-expert GEMM feasibility benchmark for Qwen4-35B-A3B on gfx1151

Standalone HIP benchmark for the Qwen4-35B-A3B routed MoE (256 experts, top-8, D=2048,
H=512) on Strix Halo. It does **not** touch the llama.cpp tree. It answers one question with
measurements:

> can an A4 x W4 int4-WMMA (`v_wmma_i32_16x16x16_iu4`) grouped-expert GEMM beat the current
> Q4_K MMQ MoE path on Strix Halo enough to justify a port, and what does it cost in accuracy?

Short answer (measured, T=8192, 40 layers): **~580 ms vs 1700 ms per pass = 2.9x**
(gate+up 3.36x, down 3.87x, reduce 2.83x), end-to-end pp8192 ~1.22x; real trained experts
give a full-block rel-L2 of 0.205-0.230 vs the Q4_K fp32 dequant (synthetic Gaussian: 0.244)
and a synthetic-softmax top-1 of 71-74 % (synthetic: 66 %). See `REPORT.md`.

## Layout

```
src/wmma_probe.hip   empirically discovers the IU4 operand / accumulator fragment map
src/peak.hip         raw i4 WMMA throughput ceiling (+ peak_f16.hip for fp16)
src/peak_chains.hip  how many independent WMMA chains per wave are needed for that ceiling
src/i4r_bench.hip    the pipeline: weight conversion, A4 quant, gate/up + down GEMMs,
                     SwiGLU/unrotate/re-quant, weighted reduce, CPU fp32 validation,
                     GEMM variant sweep, real-weight mode
scripts/dump_real_weights.py   Q4_K GGUF -> raw fp32 expert weights (gguf.quants.dequantize)
scripts/run_all.sh   rebuild + regenerate every number in REPORT.md into results/
real/L00, real/L20   dumped fp32 weights (16 experts each, 385 MB; regenerate with the script)
build.sh             builds all binaries and runs the fragment probe
```

## Build & run

```bash
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:/opt/rocm/lib
bash build.sh
./build/i4r_bench bench  8192 5            # 14.2-14.9 ms/layer -> ~580 ms/pass (best of 5)
./build/i4r_bench bench  1024 5            # 3.0-3.1 ms/layer -> ~124 ms/pass (ub=1024 regime)
./build/i4r_bench verify 1024 3            # CPU fp32 reference: rel-L2, max err, top-1
./build/i4r_bench tune   8192 3            # sweep all GEMM variants, bit-exact vs variant 0
./build/i4r_bench real   real/L00 1024 3   # real-weight accuracy (16 experts, layer 0)
./build/peak_chains 100000 320             # accumulator chains vs TOPS
```

`bench`/`verify` take optional overrides: `bench T reps [gu_var] [dn_var] [f16]`
(defaults 8 / 3 / 1, see `GU_VARS`/`DN_VARS` in the source and `results/variants_*.txt`).
`real DIR T [reps] [nexp]` uses the experts found in `DIR` and runs the same validation
against a reference built from those exact fp32 weights.
`verify` is disabled above T=4096 (the CPU reference is O(T) minutes there); `bench` and
`real` still work above that. Weight conversion is synthetic + offline (1.3 s on this host with 32 threads); the
kernel timings are what matter. In `real` mode the weights are the dequantized Q4_K
experts, so the reference is "the model we already ship".

## Measured peak (src/peak.hip, src/peak_chains.hip)

| instruction | TOPS | note |
|---|---:|---|
| `v_wmma_i32_16x16x16_iu4` | **94.6** | 8 independent 16x16 accumulators/wave, VGPR operands only |
| `v_wmma_f32_16x16x16_f16` | 47.1 | exactly half -> "int4 = 2x fp16" holds on gfx1151 |

One WMMA = 16x16x16 = 8192 FLOP. The WMMA pipe is fully pipelined even with a *single*
accumulator chain (1 chain already measures 90-97 TOPS), so accumulator ILP is not a
constraint — the GEMMs are limited by the operand load path and the per-epoch int32->fp32
fold.

## The i4r scheme (exact math, as implemented)

Symmetric signed int4, per-128-group **f16** scale, H128 (Sylvester) rotation on both
sides of the weight, ±1 sign sidecars `su` (length K) and `sv` (length O) that are
**shared by all experts of a role** (this is what keeps the top-8 weighted reduce linear).

```
Hn  = H / sqrt(128),  H = Sylvester-128 (H H = 128 I, H symmetric, block-diag per 128)
G   = Hn . diag(sv) . W . diag(su) . Hn          # rotated weight, O x K
u   = Hn . diag(su) . x                          # rotated activation, K
Z   = G u = Hn . diag(sv) . (W x)                # kernel output (rotated domain)
y   = W x = diag(sv) . Hn . Z                    # one more Hn per 128-block of O
```
For gate/up the O blocks of 128 never cross the gate|up boundary at 512; for down the
same holds for the 16 blocks of the 2048-wide output. `su`/`sv` are ±1, so the
rotation basis is a fixed orthogonal matrix and the reduce can sum expert outputs
before the final unrotation.

Encoding one 128-group (mirrors Qwenox `tools/gguf/v2enc.py`):

```
ext = max |x_i|
for m in {1.0, 0.97, 0.94, 0.91, 0.88, 0.85}:        # least-squares scale search
    s   = f16(-ext/8 * m)                            # signed scale, extreme -> code 0
    q_i = clip(round(x_i / float(s)) + 8, 0, 15)
    e   = sum ((q_i - 8) * float(s) - x_i)^2
keep the m with the smallest e;  nibble = q_i XOR 8  (two's complement, -8..+7)
decode: x_i = (nibble_signed) * float(s)             # per-128 group
```
The `XOR 8` is the signed rebias the WMMA needs (`neg_lo:[1,1,0]`, both operands
signed); it is the same trick as hipfire's `REBIAS = 0x88888888`. The 6 candidates are
evaluated with independent accumulators and reduced in one 5-step shuffle sweep.

## WMMA fragment layout (measured, not assumed)

`src/wmma_probe.hip` builds operands from an explicit index convention, runs one WMMA, and
reconstructs the map from basis probes. Result on gfx1151 (wave32):

* **A operand** (2 dwords/lane, 16 signed nibbles): lane `l` carries row `l % 16`,
  nibble `s` of dword `d` = K element `16*step + 8*d + s`. Lanes 16..31 duplicate 0..15.
* **B operand** (2 dwords/lane): lane `l` carries column `l % 16`, same K order.
  A/B nibble order is *identical*, verified with a 16x16 one-hot sweep and a random
  int4 matmul (`max |err| = 0`).
* **Accumulator** (8 dwords/lane): element `(row, col)` = `(2*reg + lane/16, lane % 16)`.
  This is the transposed-looking gfx11 C fragment; the epilogue stores are written for it.

## Data layouts

Weights are stored **pre-swizzled into WMMA operand order**, so each lane's operand is
8 contiguous bytes and a 16-lane tile is one 128-B cache line:

```
B[expert][ntile][kstep][lane 0..15][2 dwords]        (== /2 nibbles, no padding)
scales: Wsc[expert][O][K/128] f16
```
Grouped-expert routing uses a `moe_align`-style layout: per-expert row offsets are
padded to a multiple of 16 (`eoff`), so a 16-row WMMA tile and its scale block always
coincide. Activations are indexed by *token* for the gate/up input (a token appears in
8 slots) and the GEMM takes one `tok[row]` indirection instead of a gathered copy; the
down input is written by the SwiGLU epilogue in slot order, so no gather is needed there.

Inter-stage buffers (`Zgu` 134 MB, `Zdn` 256 MB) are **fp16**: they are pure intermediates,
the fp16 rounding shows up as 2e-4 in the exactness probe and is invisible in the block
rel-L2, and halving them is worth ~1.4 ms/layer.

## Kernels

| kernel | what it does |
|---|---|
| `quant_a4_kernel` | `Hn diag(su) x` (warp FWHT-128, 4 consecutive elements/lane) + 6-candidate scale search + int4 pack, one warp per token row, output token-indexed |
| `gather_asc_kernel` | token order -> grouped-expert slot order for the 16 f16 scales/row (2 MB) |
| `gemm_i4_cta_kernel<KS,EP,NG,NT,WAVES,MTW,LDS,EPC>` | grouped-expert GEMM: a CTA is `WAVES` waves that split M (16 rows each); the weight operand for `EPC` K128 epochs and 4 n-tiles is staged in LDS (16 KB) and shared by all waves; int32 WMMA chain over 8 K16 steps, one fold `sum += (dw[col][ep]*da[row][ep]) * C` per K128 epoch |
| `gemm_i4_kernel` | the v1 one-wave CTA, kept as variant 0 / reference |
| `post_swiglu_kernel<f16>` | per 128-block: unrotate gate/up (`Hn`, `sv`), SwiGLU, rotate h (`Hn`, `su_dn`), A4 quantize |
| `reduce_kernel<f16>` | top-8 weighted sum of the down outputs + final `Hn`, `sv` unrotation |

No spills, no scratch, no dynamic stack anywhere. LDS is 16 KB/block on both GEMMs
(the down GEMM stages its entire K; gate/up stages 4 of 16 K-epochs and refills).

## Results

See `REPORT.md`, and the raw outputs in `results/`:
`bench_T8192.txt`, `bench_T1024.txt`, `verify_T1024.txt`, `variants_T8192.txt`,
`variants_T1024.txt`, `real_L00.txt`, `real_L20.txt`, `peak_chains.txt`, `rocprof_*`.
