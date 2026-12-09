// i4r-moe: standalone HIP feasibility benchmark for an int4-WMMA (A4 x W4)
// grouped-expert GEMM on gfx1151 (Strix Halo, RDNA3.5, wave32).
//
// Pipeline benchmarked (one MoE layer per call, real Qwen4-35B-A3B shapes):
//
//   x[T][2048] --(gather by expert, H128 rotate, A4 quant)--> A4up
//   A4up x W4_gu  --> Zgu[slots][1024]              (gate||up, int4 WMMA, int32 acc)
//   Zgu --(unrotate gate/up, SwiGLU, H128 rotate, A4 quant)--> A4dn
//   A4dn x W4_dn  --> Zdn[slots][2048]
//   Zdn --(weighted reduce over top-8, unrotate)--> out[T][2048]
//
// Numerics follow the Qwenox "i4r" scheme (see README): symmetric per-128-group
// signed int4, f16 scales, H128 Sylvester rotation applied on both sides of the
// weight and on the activation, with +/-1 sign sidecars (`su` on K, `sv` on O,
// shared across all experts of a role so the top-8 weighted reduce stays linear).
//
// Subcommands:
//   ./i4r_bench bench  [T] [reps]     time the block at T tokens
//   ./i4r_bench verify [T]            CPU-fp32 reference comparison
//   ./i4r_bench all    [T] [reps]     verify (if T<=2048) then bench
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>
#include <thread>
#include <atomic>
#include <string>
#include <cstdio>
#include <dirent.h>

#define HIPCHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1);} } while (0)

// ---------------------------------------------------------------- problem shape
static int NEXP = 256;            // routed experts (runtime: real-weight mode uses fewer)
static const int TOPK = 8;
static const int LAYERS = 40;     // model layers (for per-pass normalisation)
static const int D = 2048;        // hidden / gate+up K
static const int H = 512;         // expert intermediate: gate+up N, down K
static const int OD = 2048;       // down N
static const int NGU = 2 * H;     // fused gate+up rows
static const int NGU_TILES = NGU / 16;   // 64
static const int NDN_TILES = OD / 16;    // 128
static const int KS_GU = D / 16;         // 128 k-steps
static const int KS_DN = H / 16;         // 32
static const int EP_GU = D / 128;        // 16 epochs
static const int EP_DN = H / 128;        // 4
static const int NG_GU = D / 128;
static const int NG_DN = H / 128;
static const int MT_CTA = 16;            // 16-row WMMA m-tile

// ---------------------------------------------------------------- f16 helpers
static __host__ __device__ inline uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static __host__ __device__ inline float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }

// inter-stage buffer element type: fp32 (exact) or fp16 (half the DRAM traffic;
// relative error 5e-4, i.e. irrelevant next to the 0.22 A4 error).  Selected at
// runtime with a warp-uniform branch so one binary measures both.
static __host__ __device__ inline void zstore(void* Z, size_t i, float v, int zf16) {
  if (zf16) ((_Float16*)Z)[i] = (_Float16)v; else ((float*)Z)[i] = v;
}
static __device__ __forceinline__ void zload4(const float* p, float* v) {
  *(float4*)v = *(const float4*)p;
}
static __device__ __forceinline__ void zload4(const _Float16* p, float* v) {
  ushort4 h = *(const ushort4*)p;
  v[0] = h2f(h.x); v[1] = h2f(h.y); v[2] = h2f(h.z); v[3] = h2f(h.w);
}

// ---------------------------------------------------------------- H128 (Sylvester)
static const float INV_SQRT128 = 0.08838834764831845f;  // 1/sqrt(128)

// in-place unnormalised fast Walsh-Hadamard transform, natural (Sylvester) order
static inline void fwht(float* x, int n) {
  for (int h = 1; h < n; h <<= 1)
    for (int i = 0; i < n; i += 2 * h)
      for (int j = i; j < i + h; j++) {
        float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
}

// Hn * x  (Hn = H/sqrt(128)) for one 128-block
static inline void h128(float* x) { fwht(x, 128); for (int i = 0; i < 128; i++) x[i] *= INV_SQRT128; }

// ---------------------------------------------------------------- host-side i4r conversion
// rotate:  G = Hn . diag(sv) . W . diag(su) . Hn      (su = 1/suh, sv = 1/svh)
// W is [O][K]; su has length K, sv length O (both +/-1)
static void rotate_w(const float* W, float* G, int O, int K,
                     const float* su, const float* sv) {
  // X = W * su (K side) then Hn on the K blocks
  for (int o = 0; o < O; o++) {
    float* g = G + (size_t)o * K;
    const float* w = W + (size_t)o * K;
    for (int kb = 0; kb < K / 128; kb++) {
      for (int i = 0; i < 128; i++)
        g[kb * 128 + i] = w[kb * 128 + i] * su[kb * 128 + i] * sv[o];
      h128(g + kb * 128);
    }
  }
  // then Hn on the O blocks (columns of the current G), and apply sv
  std::vector<float> col(128);
  for (int ob = 0; ob < O / 128; ob++)
    for (int k = 0; k < K; k++) {
      for (int i = 0; i < 128; i++) col[i] = G[(size_t)(ob * 128 + i) * K + k];
      fwht(col.data(), 128);
      for (int i = 0; i < 128; i++)
        G[(size_t)(ob * 128 + i) * K + k] = col[i] * INV_SQRT128;
    }
}

// unrotate: W' = diag(sv) . Hn . G  (G already in rotated domain; used by the reference)
static void unrotate_w(const float* G, float* W, int O, int K,
                       const float* su, const float* sv) {
  // Hn on O blocks
  std::vector<float> col(128);
  for (int ob = 0; ob < O / 128; ob++)
    for (int k = 0; k < K; k++) {
      for (int i = 0; i < 128; i++) col[i] = G[(size_t)(ob * 128 + i) * K + k];
      fwht(col.data(), 128);
      for (int i = 0; i < 128; i++)
        W[(size_t)(ob * 128 + i) * K + k] = col[i] * INV_SQRT128 * sv[ob * 128 + i];
      // (sv applied here; su at the end)
    }
  // Hn on K blocks, then su
  for (int o = 0; o < O; o++) {
    float* w = W + (size_t)o * K;
    for (int kb = 0; kb < K / 128; kb++) {
      h128(w + kb * 128);
      for (int i = 0; i < 128; i++) w[kb * 128 + i] *= su[kb * 128 + i];
    }
  }
}

static const float MULTS[6] = {1.0f, 0.97f, 0.94f, 0.91f, 0.88f, 0.85f};

// i4r encode of one row group (128 values) -> signed two's complement nibbles
// returns f16 scale; writes 128 nibbles (values 0..15 == signed value & 0xf)
static inline uint16_t i4r_encode_group(const float* x, uint8_t* sq) {
  float ext = 0.f;
  int ei = 0;
  for (int i = 0; i < 128; i++) { float a = fabsf(x[i]); if (a > ext) { ext = a; ei = i; } }
  if (!(ext > 0.f)) ext = 0.f;
  float best_err = 3.4e38f; uint16_t best_s = 0; uint8_t best_q[128];
  for (int m = 0; m < 6; m++) {
    float s = h2f(f2h(-ext / 8.f * MULTS[m]));
    float sf = s;
    if (sf == 0.f) sf = 1.f;
    float err = 0.f;
    uint8_t q[128];
    for (int i = 0; i < 128; i++) {
      float v = nearbyintf(x[i] / sf) + 8.f;
      v = fminf(15.f, fmaxf(0.f, v));
      int qi = (int)v;
      q[i] = (uint8_t)qi;
      float d = ((float)(qi - 8)) * s - x[i];
      err += d * d;
    }
    if (err < best_err) { best_err = err; best_s = f2h(s); memcpy(best_q, q, 128); }
  }
  for (int i = 0; i < 128; i++) sq[i] = (uint8_t)(best_q[i] ^ 8);  // -> two's complement
  (void)ei;
  return best_s;
}

// ---------------------------------------------------------------- weight packing
// WMMA operand order:  B[ntile][kstep][lane(0..15)][2 dwords]
//   dword 0 nibble j = K element kstep*16 + j ; dword 1 nibble j = kstep*16 + 8 + j
//   lane = column within the 16-column tile
// scales: [O][K/128] f16 (row-major over output row)
struct PackedW {
  std::vector<uint32_t> op;   // 2 dwords per (ntile,kstep,lane)
  std::vector<uint16_t> sc;   // [O][K/128]
};

static void pack_weight(const float* G, int O, int K, PackedW& pw) {
  const int NT = O / 16, KS = K / 16, NG = K / 128;
  pw.op.assign((size_t)NT * KS * 16 * 2, 0);
  pw.sc.assign((size_t)O * NG, 0);
  for (int o = 0; o < O; o++) {
    const float* row = G + (size_t)o * K;
    for (int g = 0; g < NG; g++) {
      uint8_t sq[128];
      uint16_t s = i4r_encode_group(row + g * 128, sq);
      pw.sc[(size_t)o * NG + g] = s;
      int nt = o / 16, lane = o % 16;
      for (int ks = 0; ks < 8; ks++) {
        uint32_t d0 = 0, d1 = 0;
        for (int j = 0; j < 8; j++) {
          d0 |= (uint32_t)sq[ks * 16 + j] << (4 * j);
          d1 |= (uint32_t)sq[ks * 16 + 8 + j] << (4 * j);
        }
        size_t idx = (((size_t)nt * KS + (g * 8 + ks)) * 16 + lane) * 2;
        pw.op[idx] = d0;
        pw.op[idx + 1] = d1;
      }
    }
  }
}

// ================================================================ device code
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i wmma_i4(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}

// warp FWHT of 128 values held as 4 consecutive elements per lane (float4 layout)
__device__ __forceinline__ void warp_fwht128(f4& v) {
  // strides 1,2 inside the lane
  {
    float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
  }
  {
    float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
  }
  // strides 4,8,16,32,64 across lanes (element index = lane*4 + j)
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int s = 0; s < 5; s++) {
    int sh = 1 << s;   // lane xor
    bool flip = (lane & sh) != 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float o = __shfl_xor(v[j], sh);
      v[j] = flip ? (o - v[j]) : (v[j] + o);
    }
  }
}

// ---- A4 quantization: one warp per slot.
// x[slot] = x0[tok[slot]][0..K), K = 2048 (16 groups) or 512 (4 groups)
// out: A4[slot] = 1024 B (up) / 256 B (down), scales packed Asc[block][g][hi][j]
template <int K>
__global__ void quant_a4_kernel(const float* __restrict__ x0, int stride,
                                const int* __restrict__ tok,
                                const float* __restrict__ su,
                                uint16_t* __restrict__ A4,
                                uint16_t* __restrict__ Asc,
                                int nslot) {
  int slot = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (slot >= nslot) return;
  int lane = threadIdx.x & 31;
  const int NG = K / 128;
  const float* x = x0 + (size_t)tok[slot] * stride;
  for (int g = 0; g < NG; g++) {
    f4 v;
    v[0] = x[g * 128 + lane * 4 + 0] * su[g * 128 + lane * 4 + 0];
    v[1] = x[g * 128 + lane * 4 + 1] * su[g * 128 + lane * 4 + 1];
    v[2] = x[g * 128 + lane * 4 + 2] * su[g * 128 + lane * 4 + 2];
    v[3] = x[g * 128 + lane * 4 + 3] * su[g * 128 + lane * 4 + 3];
    warp_fwht128(v);
    for (int j = 0; j < 4; j++) v[j] *= INV_SQRT128;
    // group extreme (warp reduce)
    float ext = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int s = 0; s < 5; s++) ext = fmaxf(ext, __shfl_xor(ext, 1 << s));
    float err[6];
    uint8_t qq[6][4];
#pragma unroll
    for (int m = 0; m < 6; m++) {
      float s = h2f(f2h(-ext / 8.f * MULTS[m]));
      float sf = s == 0.f ? 1.f : s;
      float e = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float t = nearbyintf(v[j] / sf) + 8.f;
        t = fminf(15.f, fmaxf(0.f, t));
        qq[m][j] = (uint8_t)(int)t;
        float d = ((float)((int)qq[m][j] - 8)) * s - v[j];
        e += d * d;
      }
      err[m] = e;
    }
#pragma unroll
    for (int s2 = 0; s2 < 5; s2++)
#pragma unroll
      for (int m = 0; m < 6; m++) err[m] += __shfl_xor(err[m], 1 << s2);
    float best_err = err[0]; int bm = 0;
#pragma unroll
    for (int m = 1; m < 6; m++) if (err[m] < best_err) { best_err = err[m]; bm = m; }
    float best_s = h2f(f2h(-ext / 8.f * MULTS[bm]));
    uint8_t best_q[4];
#pragma unroll
    for (int j = 0; j < 4; j++) best_q[j] = qq[bm][j];
    // pack 4 nibbles (this lane = kstep g*8 + lane/4, byte offset 2*(lane%4))
    uint32_t nib = ((uint32_t)(best_q[0] ^ 8)) | ((uint32_t)(best_q[1] ^ 8) << 4) |
                   ((uint32_t)(best_q[2] ^ 8) << 8) | ((uint32_t)(best_q[3] ^ 8) << 12);
    size_t off = (size_t)slot * (K / 2) + (size_t)(g * 8 + (lane >> 2)) * 8 + 2 * (lane & 3);
    *(uint16_t*)((char*)A4 + off) = (uint16_t)nib;
    // scale: Asc[block][g][hi][j], block = slot/16, idx = slot%16, hi = idx&1, j = idx>>1
    if ((lane & 3) == 0) {
      int idx = slot & 15;
      size_t so = (((size_t)(slot >> 4) * NG + g) * 2 + (idx & 1)) * 8 + (idx >> 1);
      Asc[so] = f2h(best_s);
    }
  }
}

// ---- grouped-expert int4 WMMA GEMM, fused gate||up (or down)
// grid: CTA list, each CTA = 1 wave = 16 rows x 64 cols.
//   cta_e[], cta_m0[], cta_n0[] chosen host-side (expert, n-tile, m-block order)
template <int KS, int EP, int NG, int NT, int WAVES>
__global__ void gemm_i4_kernel(const uint4* __restrict__ A4,     // [slot] row: KS*8 bytes
                               const uint2* __restrict__ Bop,    // [ntile][kstep][lane]
                               const uint16_t* __restrict__ Wsc, // [O][NG]
                               const uint16_t* __restrict__ Asc, // [block][NG][2][8]
                               void* __restrict__ Z,             // [slot][NCOL_TOTAL]
                               const int* __restrict__ cta_e,
                               const int* __restrict__ cta_m0,
                               const int* __restrict__ cta_n0,
                               const int* __restrict__ eoff,
                               const int* __restrict__ aptok,   // slot -> token row (or NULL)
                               int max_row, int ntile_total, int zf16) {
  int idx = blockIdx.x;
  int e = cta_e[idx];
  int n0 = cta_n0[idx] + (threadIdx.x >> 5) * (NT * 16);
  int m0 = cta_m0[idx];
  int lane = threadIdx.x & 31;
  int l16 = lane & 15, hi = lane >> 4;

  v8i acc[NT];
  float sum[NT][8];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    acc[t] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 8; j++) sum[t][j] = 0.f;
  }

  int row = m0 + l16;
  if (row > max_row) row = max_row;
  const uint4* Arow = A4 + (size_t)(aptok ? aptok[row] : row) * (KS / 2);  // KS*8 bytes
  const uint2* B0 = Bop + (((size_t)e * ntile_total + (n0 >> 4)) * KS) * 16 + l16;
  const uint16_t* Wsc0 = Wsc + (size_t)e * (size_t)(ntile_total * 16) * NG + (size_t)(n0 + l16) * NG;
  const uint16_t* Asc0 = Asc + ((size_t)(m0 >> 4) * NG) * 16 + hi * 8;

  for (int ep = 0; ep < EP; ep++) {
    // A operand for the whole K128 epoch: 16 dwords = 64 B
    uint4 a4[4];
#pragma unroll
    for (int i = 0; i < 4; i++) a4[i] = Arow[ep * 4 + i];
    float dwf[NT];
#pragma unroll
    for (int t = 0; t < NT; t++)
      dwf[t] = (float)*(_Float16*)(Wsc0 + t * 16 * NG + ep);
    _Float16 dh[8];
    *(uint4*)dh = *(const uint4*)(Asc0 + ep * 16);    // 8 row scales for this epoch
    float daf[8];
#pragma unroll
    for (int j = 0; j < 8; j++) daf[j] = (float)dh[j];
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
      v2i a;
      if (ks & 1) { a[0] = (int)a4[ks >> 1].z; a[1] = (int)a4[ks >> 1].w; }
      else        { a[0] = (int)a4[ks >> 1].x; a[1] = (int)a4[ks >> 1].y; }
#pragma unroll
      for (int t = 0; t < NT; t++) {
        uint2 b = B0[((size_t)t * KS + ep * 8 + ks) * 16];
        v2i bv; bv[0] = (int)b.x; bv[1] = (int)b.y;
        acc[t] = wmma_i4(a, bv, acc[t]);
      }
    }
    // fold: sum += (dw[col][ep] * da[row_j][ep]) * C
#pragma unroll
    for (int t = 0; t < NT; t++)
#pragma unroll
      for (int j = 0; j < 8; j++) {
        sum[t][j] = fmaf(dwf[t] * daf[j], (float)acc[t][j], sum[t][j]);
        acc[t][j] = 0;
      }
  }
  // store: element (row_j, col) at lane/reg (j, l16)
  int ncols = ntile_total * 16;
#pragma unroll
  for (int t = 0; t < NT; t++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int r = m0 + 2 * j + hi;
      if (r < eoff[e + 1]) zstore(Z, (size_t)r * ncols + n0 + t * 16 + l16, sum[t][j], zf16);
    }
}

// ---- same GEMM, but a CTA is WAVES waves that split the M dimension (16 rows
// each), with MTW m-tiles per wave in a loop and optional LDS staging of the
// weight operand, shared by every wave of the CTA.  EPC selects how many K128
// epochs are staged in LDS at a time (EPC=0 -> all of K): for the down shape
// (K=512) that is 16 KB, for gate/up an EPC of 4 keeps the stage at 16 KB and
// still cuts the weight traffic by the number of waves.
template <int KS, int EP, int NG, int NT, int WAVES, int MTW, int LDSB, int EPC = 0>
__global__ void gemm_i4_cta_kernel(const uint4* __restrict__ A4,
                                   const uint2* __restrict__ Bop,
                                   const uint16_t* __restrict__ Wsc,
                                   const uint16_t* __restrict__ Asc,
                                   void* __restrict__ Z,
                                   const int* __restrict__ cta_e,
                                   const int* __restrict__ cta_m0,
                                   const int* __restrict__ cta_n0,
                                   const int* __restrict__ eoff,
                                   const int* __restrict__ aptok,   // slot -> token row (or NULL)
                                   int max_row, int ntile_total, int zf16) {
  constexpr int EPc = EPC ? EPC : EP;           // epochs staged per LDS chunk
  constexpr int NCH = (EP + EPc - 1) / EPc;     // number of chunks
  const int idx = blockIdx.x;
  const int e = cta_e[idx];
  const int n0 = cta_n0[idx];
  const int m0c = cta_m0[idx];
  const int lane = threadIdx.x & 31;
  const int l16 = lane & 15, hi = lane >> 4;
  const int wv = threadIdx.x >> 5;
  const int endrow = eoff[e + 1];

  __shared__ uint2 sb[(LDSB == 1) ? NT * EPc * 8 * 16 : 1];
  const uint2* Bglob = Bop + (((size_t)e * ntile_total + (n0 >> 4)) * KS) * 16;
  const uint16_t* Wsc0 = Wsc + (size_t)e * (size_t)(ntile_total * 16) * NG +
                         (size_t)(n0 + l16) * NG;
  int mbase = m0c + wv * 16;
#pragma unroll 1
  for (int mt = 0; mt < MTW; mt++, mbase += WAVES * 16) {
    const bool act = (mbase < endrow);
    const int mb = act ? mbase : m0c;
    int row = mb + l16;
    if (row > max_row) row = max_row;
    const uint4* Arow = A4 + (size_t)(aptok ? aptok[row] : row) * (KS / 2);
    const uint16_t* Asc0 = Asc + ((size_t)(mb >> 4) * NG) * 16 + hi * 8;
    v8i acc[NT];
    float sum[NT][8];
#pragma unroll
    for (int t = 0; t < NT; t++) {
      acc[t] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int j = 0; j < 8; j++) sum[t][j] = 0.f;
    }
    for (int ch = 0; ch < NCH; ch++) {
      if (LDSB == 1) {
        const int E0 = ch * EPc;
        for (int i = (int)threadIdx.x; i < NT * EPc * 8 * 16; i += WAVES * 32) {
          int t2 = i / (EPc * 8 * 16), r2 = i - t2 * (EPc * 8 * 16);
          sb[i] = Bglob[(size_t)t2 * KS * 16 + E0 * 128 + r2];
        }
        __syncthreads();
      }
      const int e0 = ch * EPc, e1 = (e0 + EPc < EP) ? e0 + EPc : EP;
      const uint2* Bb = (LDSB == 1) ? (const uint2*)sb : Bglob;
      if (act) {
        for (int ep = e0; ep < e1; ep++) {
          uint4 a4[4];
#pragma unroll
          for (int i = 0; i < 4; i++)
            a4[i] = (LDSB == 4) ? (uint4){1, 2, 3, 4} : Arow[ep * 4 + i];
          float dwf[NT];
#pragma unroll
          for (int t = 0; t < NT; t++)
            dwf[t] = (float)*(_Float16*)(Wsc0 + t * 16 * NG + ep);
          _Float16 dh[8];
          *(uint4*)dh = *(const uint4*)(Asc0 + ep * 16);
          float daf[8];
#pragma unroll
          for (int j = 0; j < 8; j++) daf[j] = (float)dh[j];
#pragma unroll
          for (int ks = 0; ks < 8; ks++) {
            v2i a;
            if (ks & 1) { a[0] = (int)a4[ks >> 1].z; a[1] = (int)a4[ks >> 1].w; }
            else        { a[0] = (int)a4[ks >> 1].x; a[1] = (int)a4[ks >> 1].y; }
#pragma unroll
            for (int t = 0; t < NT; t++) {
              uint2 b;
              if (LDSB == 3)      b = (uint2){0x11111111u, 0x22222222u};  // no-load probe
              else if (LDSB == 4) b = (uint2){0x11111111u, 0x22222222u};
              else if (LDSB) b = Bb[((size_t)t * EPc * 8 + (ep - e0) * 8 + ks) * 16 + l16];
              else      b = Bb[((size_t)t * KS + ep * 8 + ks) * 16 + l16];
              v2i bv; bv[0] = (int)b.x; bv[1] = (int)b.y;
              acc[t] = wmma_i4(a, bv, acc[t]);
            }
          }
#pragma unroll
          for (int t = 0; t < NT; t++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
              sum[t][j] = fmaf(dwf[t] * daf[j], (float)acc[t][j], sum[t][j]);
              acc[t][j] = 0;
            }
        }
      }
      if (LDSB == 1 && NCH > 1) __syncthreads();
    }
    if (act) {
      int ncols = ntile_total * 16;
#pragma unroll
      for (int t = 0; t < NT; t++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
          int r = mbase + 2 * j + hi;
          if (r < endrow) zstore(Z, (size_t)r * ncols + n0 + t * 16 + l16, sum[t][j], zf16);
        }
    }
  }
}

// ---- gather A4 rows from token order into grouped-expert slot order
// 4 slots per 256-thread block, one uint4 per thread
__global__ void gather_a4_kernel(const uint4* __restrict__ src, const int* __restrict__ rowmap,
                                 uint4* __restrict__ dst, int nslot, int per_row) {
  int s = blockIdx.x * 4 + (threadIdx.x >> 6);
  if (s >= nslot) return;
  int t = threadIdx.x & 63;
  const uint4* a = src + (size_t)rowmap[s] * per_row;
  uint4* b = dst + (size_t)s * per_row;
  b[t] = a[t];
}

// ---- gather activation scales from token-indexed to slot-indexed layout
// (one thread per slot; 16 f16 per slot)
__global__ void gather_asc_kernel(const uint16_t* __restrict__ src,
                                  const int* __restrict__ rowmap,
                                  uint16_t* __restrict__ dst, int nslot) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= nslot) return;
  // layout is [block(16 rows)][group][hi][j]; a row's 16 groups are strided by 16
  int t = rowmap[s];
  const uint16_t* a = src + (size_t)(t >> 4) * (16 * 16) + (t & 1) * 8 + ((t & 15) >> 1);
  uint16_t* b = dst + (size_t)(s >> 4) * (16 * 16) + (s & 1) * 8 + ((s & 15) >> 1);
  for (int g = 0; g < 16; g++) b[g * 16] = a[g * 16];
}

// ---- post: unrotate gate/up, SwiGLU, then H128 rotate + A4 quantize of h
// one warp per slot; Z layout [slot][1024] = gate[0..511] || up[512..1023].
// Fully block-wise: the gate/up output Hadamard and the down-input Hadamard act on
// the same 128-blocks of h, so no 512-float local array is needed.
template <typename ZT>
__global__ void post_swiglu_kernel(const ZT* __restrict__ Z,
                                   const float* __restrict__ sv_gu,
                                   const float* __restrict__ su_dn,
                                   uint16_t* __restrict__ A4,
                                   uint16_t* __restrict__ Asc,
                                   int nslot) {
  int slot = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (slot >= nslot) return;
  int lane = threadIdx.x & 31;
  const ZT* zg = Z + (size_t)slot * NGU;
  const ZT* zu = zg + H;
  for (int g = 0; g < NG_DN; g++) {
    f4 gv, uv;
    const int base = g * 128 + lane * 4;
    zload4(zg + base, (float*)&gv);
    zload4(zu + base, (float*)&uv);
    warp_fwht128(gv);
    warp_fwht128(uv);
    f4 hv;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int o = base + j;
      float gg = gv[j] * INV_SQRT128 * sv_gu[o];
      float uu = uv[j] * INV_SQRT128 * sv_gu[H + o];
      hv[j] = (gg / (1.f + __expf(-gg))) * uu;
    }
    // down-projection input rotation: Hn . diag(su_dn) . h
    f4 v;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = hv[j] * su_dn[base + j];
    warp_fwht128(v);
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= INV_SQRT128;
    float ext = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int s2 = 0; s2 < 5; s2++) ext = fmaxf(ext, __shfl_xor(ext, 1 << s2));
    float err[6];
    uint8_t qq[6][4];
#pragma unroll
    for (int m = 0; m < 6; m++) {
      float s = h2f(f2h(-ext / 8.f * MULTS[m]));
      float sf = s == 0.f ? 1.f : s;
      float e = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float t = nearbyintf(v[j] / sf) + 8.f;
        t = fminf(15.f, fmaxf(0.f, t));
        qq[m][j] = (uint8_t)(int)t;
        float d = ((float)((int)qq[m][j] - 8)) * s - v[j];
        e += d * d;
      }
      err[m] = e;
    }
#pragma unroll
    for (int s2 = 0; s2 < 5; s2++)
#pragma unroll
      for (int m = 0; m < 6; m++) err[m] += __shfl_xor(err[m], 1 << s2);
    float best_err = err[0]; int bm = 0;
#pragma unroll
    for (int m = 1; m < 6; m++) if (err[m] < best_err) { best_err = err[m]; bm = m; }
    float best_s = h2f(f2h(-ext / 8.f * MULTS[bm]));
    uint8_t best_q[4];
#pragma unroll
    for (int j = 0; j < 4; j++) best_q[j] = qq[bm][j];
    uint32_t nib = ((uint32_t)(best_q[0] ^ 8)) | ((uint32_t)(best_q[1] ^ 8) << 4) |
                   ((uint32_t)(best_q[2] ^ 8) << 8) | ((uint32_t)(best_q[3] ^ 8) << 12);
    size_t off = (size_t)slot * (H / 2) + (size_t)(g * 8 + (lane >> 2)) * 8 + 2 * (lane & 3);
    *(uint16_t*)((char*)A4 + off) = (uint16_t)nib;
    if ((lane & 3) == 0) {
      int idx = slot & 15;
      size_t so = (((size_t)(slot >> 4) * NG_DN + g) * 2 + (idx & 1)) * 8 + (idx >> 1);
      Asc[so] = f2h(best_s);
    }
  }
}

// ---- weighted reduce + output unrotate
// out[t][2048] = sv_dn * Hn ( sum_{s in slots(t)} w_s * Zdn[s] )
template <typename ZT>
__global__ void reduce_kernel(const ZT* __restrict__ Zdn,
                              const float* __restrict__ wgt,
                              const int* __restrict__ tslot,  // [T][TOPK]
                              const float* __restrict__ sv_dn,
                              float* __restrict__ out,
                              int T) {
  int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (t >= T) return;
  int lane = threadIdx.x & 31;
  f4 acc[OD / 128];
#pragma unroll
  for (int b = 0; b < OD / 128; b++) acc[b] = (f4){0, 0, 0, 0};
  for (int s = 0; s < TOPK; s++) {
    int slot = tslot[t * TOPK + s];
    float w = wgt[slot];
    const ZT* z = Zdn + (size_t)slot * OD;
    for (int b = 0; b < OD / 128; b++) {
      f4 v;
      zload4(z + b * 128 + lane * 4, (float*)&v);
#pragma unroll
      for (int j = 0; j < 4; j++) acc[b][j] += w * v[j];
    }
  }
  for (int b = 0; b < OD / 128; b++) {
    f4 v = acc[b];
    warp_fwht128(v);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int o = b * 128 + lane * 4 + j;
      out[(size_t)t * OD + o] = v[j] * INV_SQRT128 * sv_dn[o];
    }
  }
}

// ---- fp32 reference GEMM on GPU (for validation), C[M][N] = A[M][K] * B[N][K]
__global__ void ref_gemm_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                float* __restrict__ C, int M, int N, int K) {
  // each thread: 4 rows x 4 cols
  int n0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  int m0 = (blockIdx.y * blockDim.y + threadIdx.y) * 4;
  if (n0 >= N || m0 >= M) return;
  float acc[4][4] = {};
  for (int k = 0; k < K; k++) {
    float a[4], b[4];
#pragma unroll
    for (int i = 0; i < 4; i++) a[i] = (m0 + i < M) ? A[(size_t)(m0 + i) * K + k] : 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) b[i] = B[(size_t)(n0 + i) * K + k];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
      if (m0 + i < M) C[(size_t)(m0 + i) * N + n0 + j] = acc[i][j];
}

// ================================================================ host
// ---- CTA list builder: (expert, m0, n0) triples, N-group major, m-blocks inner
// so that consecutive CTAs of one expert share the same weight chunk (L2 reuse).
struct CtaList { std::vector<int> e, m, n; int waves = 1, mtw = 1, nt = 4; };
static void build_cta_list(const std::vector<int>& eoff, int ntiles, int nt, int waves, int mtw,
                           CtaList& l) {
  l.e.clear(); l.m.clear(); l.n.clear();
  l.waves = waves; l.mtw = mtw; l.nt = nt;
  int span = waves * mtw;
  for (int e = 0, ne = (int)eoff.size() - 1; e < ne; e++) {
    int mb = (eoff[e + 1] - eoff[e]) / 16;
    for (int g = 0; g < ntiles / nt; g++)
      for (int b = 0; b < mb; b += span) {
        l.e.push_back(e);
        l.m.push_back(eoff[e] + b * 16);
        l.n.push_back(g * nt * 16);
      }
  }
}
static int cta_count(const std::vector<int>& eoff, int ntiles, int nt, int waves, int mtw) {
  int span = waves * mtw, c = 0;
  for (int e = 0, ne = (int)eoff.size() - 1; e < ne; e++)
    c += (ntiles / nt) * (((eoff[e + 1] - eoff[e]) / 16 + span - 1) / span);
  return c;
}

// ---- variant dispatch (tuning).  vid -> (nt, waves, mtw, lds)
struct VarDesc { const char* name; int nt, waves, mtw, lds; int epc = 0; };
static const VarDesc DN_VARS[] = {
    {"base  nt4 w1 m1",           4, 1, 1, 0},
    {"cta   nt4 w2 m1",           4, 2, 1, 0},
    {"cta   nt4 w4 m1",           4, 4, 1, 0},
    {"cta   nt4 w4 m1 lds",       4, 4, 1, 1},
    {"cta   nt4 w4 m2 lds",       4, 4, 2, 1},
    {"cta   nt4 w2 m2 lds",       4, 2, 2, 1},
    {"cta   nt4 w8 m1 lds",       4, 8, 1, 1},
    {"cta   nt4 w1 m2 lds",       4, 1, 2, 1},
    {"cta   nt8 w4 m1 lds",       8, 4, 1, 1},
    {"cta   nt2 w4 m1 lds",       2, 4, 1, 1},
    {"cta   nt4 w4 m4 lds",       4, 4, 4, 1},
    {"cta   nt8 w2 m2 lds",       8, 2, 2, 1},
    {"cta   nt4 w2 m1 lds",       4, 2, 1, 1},
    {"cta   nt4 w4 m1 lds k2",    4, 4, 1, 2},
    {"cta   nt4 w6 m1 lds",       4, 6, 1, 1},
    {"probe nt4 w4 nob",          4, 4, 1, 3},
    {"probe nt4 w4 noab",         4, 4, 1, 4},
};
static const VarDesc GU_VARS[] = {
    {"base  nt4 w1 m1",           4, 1, 1, 0},
    {"cta   nt4 w2 m1",           4, 2, 1, 0},
    {"cta   nt4 w4 m1",           4, 4, 1, 0},
    {"cta   nt4 w4 m2",           4, 4, 2, 0},
    {"cta   nt4 w2 m2",           4, 2, 2, 0},
    {"cta   nt4 w1 m2",           4, 1, 2, 0},
    {"cta   nt4 w8 m1",           4, 8, 1, 0},
    {"cta   nt2 w4 m1 lds",       2, 4, 1, 1},
    {"cta   nt4 w4 m1 lds k4",    4, 4, 1, 2},
    {"cta   nt4 w4 m1 lds k8",    4, 4, 1, 3},
    {"cta   nt4 w8 m1 lds k4",    4, 8, 1, 2},
    {"cta   nt2 w4 m1 lds k4",    2, 4, 1, 2},
    {"cta   nt4 w2 m1 lds k4",    4, 2, 1, 2},
    {"probe nt4 w4 nob",          4, 4, 1, 3},
    {"probe nt4 w4 noab",         4, 4, 1, 4},
};
static const int N_DN_VARS = sizeof(DN_VARS) / sizeof(DN_VARS[0]);
static const int N_GU_VARS = sizeof(GU_VARS) / sizeof(GU_VARS[0]);

struct GArgs {
  const uint4* A4; const uint2* B; const uint16_t* Wsc; const uint16_t* Asc; void* Z;
  const int* de; const int* dm; const int* dn; const int* eoff; const int* aptok;
  int max_row, ntile_total; int zf16;
};

static void launch_dn_var(int vid, int grid, const GArgs& a) {
  switch (vid) {
    case 0: gemm_i4_kernel<KS_DN, EP_DN, NG_DN, 4, 1><<<grid, 32>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 1: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 2, 1, 0><<<grid, 64>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 2: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 4, 1, 0><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 3: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 4, 1, 1><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 4: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 4, 2, 1><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 5: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 2, 2, 1><<<grid, 64>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 6: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 8, 1, 1><<<grid, 256>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 7: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 1, 2, 1><<<grid, 32>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 8: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 8, 4, 1, 1><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 9: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 2, 4, 1, 1><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 10: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 4, 4, 1><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 11: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 8, 2, 2, 1><<<grid, 64>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 12: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 2, 1, 1><<<grid, 64>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 13: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 4, 1, 1, 2><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 14: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 6, 1, 1><<<grid, 192>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 15: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 4, 1, 3><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 16: gemm_i4_cta_kernel<KS_DN, EP_DN, NG_DN, 4, 4, 1, 4><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) printf("!! dn variant %d launch error: %s\n", vid, hipGetErrorString(err));
}
static void launch_gu_var(int vid, int grid, const GArgs& a) {
  switch (vid) {
    case 0: gemm_i4_kernel<KS_GU, EP_GU, NG_GU, 4, 1><<<grid, 32>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 1: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 2, 1, 0><<<grid, 64>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 2: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 4, 1, 0><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 3: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 4, 2, 0><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 4: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 2, 2, 0><<<grid, 64>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 5: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 1, 2, 0><<<grid, 32>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 6: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 8, 1, 0><<<grid, 256>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 7: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 2, 4, 1, 1><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 8: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 4, 1, 1, 4><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 9: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 4, 1, 1, 8><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 10: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 8, 1, 1, 4><<<grid, 256>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 11: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 2, 4, 1, 1, 4><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 13: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 4, 1, 3><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 14: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 4, 1, 4><<<grid, 128>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
    case 12: gemm_i4_cta_kernel<KS_GU, EP_GU, NG_GU, 4, 2, 1, 1, 8><<<grid, 64>>>(
        a.A4, a.B, a.Wsc, a.Asc, a.Z, a.de, a.dm, a.dn, a.eoff, a.aptok, a.max_row, a.ntile_total, a.zf16); break;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) printf("!! gu variant %d launch error: %s\n", vid, hipGetErrorString(err));
}

static double now_ms() {
  using namespace std::chrono;
  return duration_cast<duration<double, std::milli>>(steady_clock::now().time_since_epoch()).count();
}

template <class F>
static double bench_ms(F f, int reps) {
  f();  // warmup
  HIPCHK(hipDeviceSynchronize());
  double best = 1e30;
  for (int r = 0; r < reps; r++) {
    double t0 = now_ms();
    f();
    HIPCHK(hipDeviceSynchronize());
    double t1 = now_ms();
    best = std::min(best, t1 - t0);
  }
  return best;
}

struct Args { int T = 8192; int reps = 5; };
static void copyZ(std::vector<float>& dst, const void* src, int zf16, size_t n) {
  dst.resize(n);
  if (zf16) {
    std::vector<_Float16> tmp(n);
    HIPCHK(hipMemcpy(tmp.data(), src, n * 2, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++) dst[i] = (float)tmp[i];
  } else {
    HIPCHK(hipMemcpy(dst.data(), src, n * 4, hipMemcpyDeviceToHost));
  }
}
static int g_gu_var = 8, g_dn_var = 3;   // selected GEMM variants (see GU_VARS/DN_VARS)
static int g_f16 = 1;                    // inter-stage Zgu/Zdn in fp16 instead of fp32
static int g_fuse_gather = 1;            // gate/up A4 stays token-indexed (no slot gather)
static std::string g_real;               // real-weight dir ("" = synthetic)
static std::vector<int> g_real_exps;     // expert ids found in g_real

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "all";
  int T = 8192, reps = 5, nexp_real = 0;
  bool do_tune = false, do_real = false;
  int do_verify = 1, do_bench = 1;
  if (!strcmp(mode, "tune")) {
    do_tune = true;
    T = argc > 2 ? atoi(argv[2]) : 1024;
    reps = argc > 3 ? atoi(argv[3]) : 5;
    do_verify = 0;
  } else if (!strcmp(mode, "real")) {
    do_real = true;
    g_real = argc > 2 ? argv[2] : "";
    T = argc > 3 ? atoi(argv[3]) : 1024;
    reps = argc > 4 ? atoi(argv[4]) : 3;
    nexp_real = argc > 5 ? atoi(argv[5]) : 0;
    do_tune = false;
    do_bench = true;
  } else {
    T = argc > 2 ? atoi(argv[2]) : 8192;
    reps = argc > 3 ? atoi(argv[3]) : 5;
    g_gu_var = argc > 4 ? atoi(argv[4]) : 8;
    g_dn_var = argc > 5 ? atoi(argv[5]) : 3;
    g_f16 = argc > 6 ? atoi(argv[6]) : 1;
    do_verify = (strcmp(mode, "bench") != 0);
    do_bench = (strcmp(mode, "verify") != 0);
  }
  if (T > 4096) do_verify = 0;   // CPU reference too slow beyond this
  if (do_tune) { g_f16 = 0; g_fuse_gather = 0; }
  if (g_gu_var < 0 || g_gu_var >= N_GU_VARS) g_gu_var = 8;
  if (g_dn_var < 0 || g_dn_var >= N_DN_VARS) g_dn_var = 3;
  if (do_real) {
    DIR* dp = opendir(g_real.c_str());
    if (!dp) { printf("cannot open %s\n", g_real.c_str()); return 1; }
    struct dirent* de;
    int tmp = 0;
    while ((de = readdir(dp)))
      if (sscanf(de->d_name, "gate_e%d.f32", &tmp) == 1) g_real_exps.push_back(tmp);
    closedir(dp);
    std::sort(g_real_exps.begin(), g_real_exps.end());
    if (g_real_exps.empty()) { printf("no gate_e*.f32 in %s\n", g_real.c_str()); return 1; }
    int ne = (nexp_real > 0 && nexp_real < (int)g_real_exps.size()) ? nexp_real
                                                                   : (int)g_real_exps.size();
    NEXP = ne;
    g_real_exps.resize(ne);
    printf("real-weight mode: %d experts from %s\n", NEXP, g_real.c_str());
  }

  printf("=== i4r-moe int4-WMMA feasibility benchmark (gfx1151) ===\n");
  printf("T=%d  slots=%d  experts=%d  topk=%d\n", T, T * TOPK, NEXP, TOPK);

  // ---------------- routing (synthetic, uniform top-8, realistic softmax weights)
  int nslot = T * TOPK;
  int T_pad = ((T + 15) & ~15) + 16;   // A4 for gate/up is token-indexed
  std::vector<int> slot_tok(nslot), slot_exp(nslot);
  std::vector<float> slot_w(nslot);
  {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<std::pair<std::pair<int, int>, float>> tmp;  // ((expert,token), w)
    tmp.reserve(nslot);
    for (int t = 0; t < T; t++) {
      std::vector<char> used(NEXP, 0);
      int ex[TOPK];
      float sc[TOPK], w[TOPK];
      for (int k = 0; k < TOPK; k++) {
        int e;
        do { e = (int)(u(rng) * NEXP) % NEXP; } while (used[e]);
        used[e] = true;
        ex[k] = e;
      }
      float mx = -1e30f, wsum = 0.f;
      for (int k = 0; k < TOPK; k++) { sc[k] = 2.f * u(rng) - 1.f; mx = std::max(mx, sc[k]); }
      for (int k = 0; k < TOPK; k++) { w[k] = expf(sc[k] - mx); wsum += w[k]; }
      for (int k = 0; k < TOPK; k++) tmp.push_back({{ex[k], t}, w[k] / wsum});
    }
    std::sort(tmp.begin(), tmp.end(),
              [](const auto& a, const auto& b) {
                if (a.first.first != b.first.first) return a.first.first < b.first.first;
                return a.first.second < b.first.second;
              });
    for (int i = 0; i < nslot; i++) {
      slot_exp[i] = tmp[i].first.first;
      slot_tok[i] = tmp[i].first.second;
      slot_w[i] = tmp[i].second;
    }
  }
  // expert->row offsets, padded to a multiple of 16 rows (moe_align layout) so that
  // the 16-row WMMA tiles and the per-slot scale blocks line up exactly.
  std::vector<int> eoff(NEXP + 1, 0);
  for (int i = 0; i < nslot; i++) eoff[slot_exp[i] + 1]++;
  for (int e = 0; e < NEXP; e++) eoff[e + 1] = eoff[e] + ((eoff[e + 1] + 15) & ~15);
  int nslot_pad = eoff[NEXP] + 16;          // +1 spare tile (tail reads)
  {
    int mx = 0, mn = 1 << 30;
    for (int e = 0; e < NEXP; e++) {
      int m = eoff[e + 1] - eoff[e];
      mx = std::max(mx, m); mn = std::min(mn, m);
    }
    printf("rows/expert: mean %.1f  max %d  min %d (padded to 16)  padded slots=%d\n",
           (double)nslot / NEXP, mx, mn, eoff[NEXP]);
  }
  // real (expert-sorted) slot -> padded row
  std::vector<int> real2pad(nslot);
  {
    std::vector<int> cnt(NEXP, 0);
    for (int s = 0; s < nslot; s++) {
      int e = slot_exp[s];
      real2pad[s] = eoff[e] + cnt[e]++;
    }
  }
  std::vector<int> p_tok((size_t)nslot_pad, 0);
  for (int s = 0; s < nslot; s++) p_tok[real2pad[s]] = slot_tok[s];

  // token -> padded slot list (for the reduce)
  std::vector<int> tslot((size_t)T * TOPK, 0);
  {
    std::vector<int> cnt(T, 0);
    for (int s = 0; s < nslot; s++)
      tslot[(size_t)slot_tok[s] * TOPK + cnt[slot_tok[s]]++] = real2pad[s];
  }

  // ---------------- sign sidecars (shared across experts of a role)
  std::vector<float> su_gu(D), sv_gu(NGU), su_dn(H), sv_dn(OD);
  {
    std::mt19937 rng(999);
    auto fill = [&](std::vector<float>& v) {
      for (auto& x : v) x = (rng() & 1) ? 1.f : -1.f;
    };
    fill(su_gu); fill(sv_gu); fill(su_dn); fill(sv_dn);
  }

  // ---------------- synthetic weights + i4r conversion (host)
  printf("\n-- synthesizing + converting weights (offline path) --\n");
  double tconv0 = now_ms();
  PackedW pgu, pdn;
  double tsyn0 = now_ms();
  std::vector<float> Wgu, Wdn;
  if (!do_real) {
    Wgu.assign((size_t)NEXP * NGU * D, 0.f);
    Wdn.assign((size_t)NEXP * OD * H, 0.f);
    int nth = std::max(1, std::min(32, (int)std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int tid = 0; tid < nth; tid++)
      th.emplace_back([&, tid]() {
        // xorshift + Box-Muller: enough for synthetic weight statistics
        uint64_t st = 0x9e3779b97f4a7c15ull * (tid + 1);
        auto u01 = [&]() {
          st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
          return (float)((st * 2685821657736338717ull) >> 40) * (1.f / 16777216.f);
        };
        auto gauss = [&]() {
          float u1 = u01() + 1e-7f, u2 = u01();
          return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
        };
        for (int e = tid; e < NEXP; e += nth) {
          float* w = Wgu.data() + (size_t)e * NGU * D;
          for (int o = 0; o < NGU; o++) {
            float sc = 0.018f * (0.5f + 1.5f * u01());
            for (int k = 0; k < D; k++) w[(size_t)o * D + k] = gauss() * sc;
          }
          float* d = Wdn.data() + (size_t)e * OD * H;
          for (int o = 0; o < OD; o++) {
            float sc = 0.02f * (0.5f + 1.5f * u01());
            for (int k = 0; k < H; k++) d[(size_t)o * H + k] = gauss() * sc;
          }
        }
      });
    for (auto& t : th) t.join();
  } else {
    // ---- real routed-expert weights (raw fp32 dequant of the Q4_K GGUF)
    Wgu.assign((size_t)NEXP * NGU * D, 0.f);
    Wdn.assign((size_t)NEXP * OD * H, 0.f);
    auto rd = [&](const char* role, int e, float* dst, size_t n) {
      char fn[1024];
      snprintf(fn, sizeof(fn), "%s/%s_e%03d.f32", g_real.c_str(), role, e);
      FILE* f = fopen(fn, "rb");
      if (!f) { printf("missing %s\n", fn); exit(1); }
      if (fread(dst, 4, n, f) != n) { printf("short read %s\n", fn); exit(1); }
      fclose(f);
    };
    double ssq[3] = {0, 0, 0};
    for (int i = 0; i < NEXP; i++) {
      float* wg = Wgu.data() + (size_t)i * NGU * D;
      rd("gate", g_real_exps[i], wg, (size_t)H * D);
      rd("up", g_real_exps[i], wg + (size_t)H * D, (size_t)H * D);
      rd("down", g_real_exps[i], Wdn.data() + (size_t)i * OD * H, (size_t)OD * H);
      for (size_t j = 0; j < (size_t)H * D; j++) ssq[0] += (double)wg[j] * wg[j];
      for (size_t j = 0; j < (size_t)H * D; j++)
        ssq[1] += (double)wg[(size_t)H * D + j] * wg[(size_t)H * D + j];
      for (size_t j = 0; j < (size_t)OD * H; j++)
        ssq[2] += (double)Wdn[(size_t)i * OD * H + j] * Wdn[(size_t)i * OD * H + j];
    }
    double cnt = (double)NEXP * H * D, cntd = (double)NEXP * OD * H;
    printf("real weights: %d experts from %s  (rms gate %.5f up %.5f down %.5f)\n",
           NEXP, g_real.c_str(), sqrt(ssq[0] / cnt), sqrt(ssq[1] / cnt), sqrt(ssq[2] / cntd));
  }
  double tsyn1 = now_ms();
  if (!do_real)
    printf("weights: synthetic fp32 %.2f GiB (%.2f s)\n",
           (double)(Wgu.size() + Wdn.size()) * 4 / (1 << 30), (tsyn1 - tsyn0) / 1000.);
  double tconv0b = now_ms();
  {
    std::vector<std::vector<uint32_t>> guop(NEXP), dnov(NEXP);
    std::vector<std::vector<uint16_t>> gusc(NEXP), dnsc(NEXP);
    int nth = std::max(1, std::min(32, (int)std::thread::hardware_concurrency()));
    printf("i4r-converting with %d threads...\n", nth);
    std::vector<std::thread> th;
    for (int tid = 0; tid < nth; tid++)
      th.emplace_back([&, tid]() {
        std::vector<float> G((size_t)NGU * D), Gd((size_t)OD * H);
        for (int e = tid; e < NEXP; e += nth) {
          rotate_w(Wgu.data() + (size_t)e * NGU * D, G.data(), NGU, D,
                   su_gu.data(), sv_gu.data());
          PackedW pw;
          pack_weight(G.data(), NGU, D, pw);
          guop[e] = std::move(pw.op);
          gusc[e] = std::move(pw.sc);
          rotate_w(Wdn.data() + (size_t)e * OD * H, Gd.data(), OD, H,
                   su_dn.data(), sv_dn.data());
          PackedW pw2;
          pack_weight(Gd.data(), OD, H, pw2);
          dnov[e] = std::move(pw2.op);
          dnsc[e] = std::move(pw2.sc);
        }
      });
    for (auto& t : th) t.join();
    pgu.op.reserve((size_t)NEXP * (NGU / 16) * KS_GU * 16 * 2);
    pgu.sc.reserve((size_t)NEXP * NGU * NG_GU);
    pdn.op.reserve((size_t)NEXP * (OD / 16) * KS_DN * 16 * 2);
    pdn.sc.reserve((size_t)NEXP * OD * NG_DN);
    for (int e = 0; e < NEXP; e++) {
      pgu.op.insert(pgu.op.end(), guop[e].begin(), guop[e].end());
      pgu.sc.insert(pgu.sc.end(), gusc[e].begin(), gusc[e].end());
      pdn.op.insert(pdn.op.end(), dnov[e].begin(), dnov[e].end());
      pdn.sc.insert(pdn.sc.end(), dnsc[e].begin(), dnsc[e].end());
      std::vector<uint32_t>().swap(guop[e]);
      std::vector<uint16_t>().swap(gusc[e]);
      std::vector<uint32_t>().swap(dnov[e]);
      std::vector<uint16_t>().swap(dnsc[e]);
    }
  }
  double tconv1 = now_ms();
  printf("i4r conversion: %.2f s  (B_gu %.1f MB, B_dn %.1f MB, Wsc %.1f MB)\n",
         (tconv1 - tconv0b) / 1000., pgu.op.size() * 4 / 1e6, pdn.op.size() * 4 / 1e6,
         (pgu.sc.size() + pdn.sc.size()) * 2 / 1e6);

  // ---------------- activations
  std::vector<float> X((size_t)T_pad * D, 0.f);
  {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t i = 0; i < (size_t)T * D; i++) X[i] = nd(rng);
  }
  // synthetic router weights already in slot_w

  // ---------------- device buffers
  uint16_t *d_A4gu, *d_A4gu_slot, *d_Ascgu, *d_A4dn, *d_Ascdn, *d_Wscgu, *d_Wscdn, *d_Asctok;
  int* d_ident;
  uint32_t *d_Bgu, *d_Bdn;
  float *d_Zgu, *d_Zdn, *d_out, *d_X, *d_sugu, *d_svgu, *d_sudn, *d_svdn, *d_wgt;
  float* slot_w_pad_h = nullptr;
  int *d_tok, *d_eoff, *d_tslot;
  HIPCHK(hipMalloc(&d_A4gu, (size_t)T_pad * (D / 2)));
  HIPCHK(hipMalloc(&d_A4gu_slot, (size_t)nslot_pad * (D / 2)));
  HIPCHK(hipMalloc(&d_Asctok, (size_t)(T_pad / 16) * NG_GU * 16 * 2));
  HIPCHK(hipMalloc(&d_ident, (size_t)T_pad * 4));
  int* d_identD;
  HIPCHK(hipMalloc(&d_identD, (size_t)nslot_pad * 4));
  {
    std::vector<int> id(T_pad);
    for (int i = 0; i < T_pad; i++) id[i] = i;
    HIPCHK(hipMemcpy(d_ident, id.data(), (size_t)T_pad * 4, hipMemcpyHostToDevice));
    std::vector<int> id2(nslot_pad);
    for (int i = 0; i < nslot_pad; i++) id2[i] = i;
    HIPCHK(hipMemcpy(d_identD, id2.data(), (size_t)nslot_pad * 4, hipMemcpyHostToDevice));
  }
  HIPCHK(hipMalloc(&d_Ascgu, (size_t)(nslot_pad / 16) * NG_GU * 16 * 2));
  HIPCHK(hipMalloc(&d_A4dn, (size_t)nslot_pad * (H / 2)));
  HIPCHK(hipMalloc(&d_Ascdn, (size_t)(nslot_pad / 16) * NG_DN * 16 * 2));
  HIPCHK(hipMemset(d_A4gu, 0, (size_t)T_pad * (D / 2)));
  HIPCHK(hipMemset(d_Asctok, 0, (size_t)(T_pad / 16) * NG_GU * 16 * 2));
  HIPCHK(hipMemset(d_Ascgu, 0, (size_t)(nslot_pad / 16) * NG_GU * 16 * 2));
  HIPCHK(hipMemset(d_A4dn, 0, (size_t)nslot_pad * (H / 2)));
  HIPCHK(hipMemset(d_Ascdn, 0, (size_t)(nslot_pad / 16) * NG_DN * 16 * 2));
  HIPCHK(hipMalloc(&d_Wscgu, (size_t)pgu.sc.size() * 2));
  HIPCHK(hipMalloc(&d_Wscdn, (size_t)pdn.sc.size() * 2));
  HIPCHK(hipMalloc(&d_Bgu, (size_t)pgu.op.size() * 4));
  HIPCHK(hipMalloc(&d_Bdn, (size_t)pdn.op.size() * 4));
  size_t zesz = g_f16 ? 2 : 4;
  HIPCHK(hipMalloc(&d_Zgu, (size_t)nslot_pad * NGU * zesz));
  HIPCHK(hipMalloc(&d_Zdn, (size_t)nslot_pad * OD * zesz));
  HIPCHK(hipMalloc(&d_out, (size_t)T * OD * 4));
  HIPCHK(hipMalloc(&d_X, (size_t)T_pad * D * 4));
  HIPCHK(hipMalloc(&d_sugu, D * 4)); HIPCHK(hipMalloc(&d_svgu, NGU * 4));
  HIPCHK(hipMalloc(&d_sudn, H * 4)); HIPCHK(hipMalloc(&d_svdn, OD * 4));
  HIPCHK(hipMalloc(&d_wgt, (size_t)nslot_pad * 4));
  HIPCHK(hipMalloc(&d_tok, (size_t)nslot_pad * 4));
  HIPCHK(hipMalloc(&d_eoff, (NEXP + 1) * 4));
  HIPCHK(hipMalloc(&d_tslot, (size_t)T * TOPK * 4));
  // ---------------- CTA lists for every variant (device buffers sized to max)
  int maxc_gu = 0, maxc_dn = 0;
  for (int v = 0; v < N_GU_VARS; v++)
    maxc_gu = std::max(maxc_gu, cta_count(eoff, NGU_TILES, GU_VARS[v].nt, GU_VARS[v].waves,
                                          GU_VARS[v].mtw));
  for (int v = 0; v < N_DN_VARS; v++)
    maxc_dn = std::max(maxc_dn, cta_count(eoff, NDN_TILES, DN_VARS[v].nt, DN_VARS[v].waves,
                                           DN_VARS[v].mtw));
  int *d_ctae, *d_ctam, *d_ctan, *d_ctdae, *d_ctdam, *d_ctdan;
  HIPCHK(hipMalloc(&d_ctae, (size_t)maxc_gu * 4));
  HIPCHK(hipMalloc(&d_ctam, (size_t)maxc_gu * 4));
  HIPCHK(hipMalloc(&d_ctan, (size_t)maxc_gu * 4));
  HIPCHK(hipMalloc(&d_ctdae, (size_t)maxc_dn * 4));
  HIPCHK(hipMalloc(&d_ctdam, (size_t)maxc_dn * 4));
  HIPCHK(hipMalloc(&d_ctdan, (size_t)maxc_dn * 4));

  HIPCHK(hipMemcpy(d_Bgu, pgu.op.data(), pgu.op.size() * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_Bdn, pdn.op.data(), pdn.op.size() * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_Wscgu, pgu.sc.data(), pgu.sc.size() * 2, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_Wscdn, pdn.sc.data(), pdn.sc.size() * 2, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_X, X.data(), X.size() * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_sugu, su_gu.data(), D * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_svgu, sv_gu.data(), NGU * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_sudn, su_dn.data(), H * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_svdn, sv_dn.data(), OD * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMallocHost((void**)&slot_w_pad_h, (size_t)nslot_pad * 4));
  memset(slot_w_pad_h, 0, (size_t)nslot_pad * 4);
  for (int s = 0; s < nslot; s++) slot_w_pad_h[real2pad[s]] = slot_w[s];
  HIPCHK(hipMemcpy(d_wgt, slot_w_pad_h, (size_t)nslot_pad * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_tok, p_tok.data(), (size_t)nslot_pad * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_eoff, eoff.data(), (NEXP + 1) * 4, hipMemcpyHostToDevice));
  HIPCHK(hipMemcpy(d_tslot, tslot.data(), (size_t)T * TOPK * 4, hipMemcpyHostToDevice));

  // ---------------- launch helpers
  GArgs ga_gu = {(const uint4*)(g_fuse_gather ? d_A4gu : d_A4gu_slot), (const uint2*)d_Bgu,
                 d_Wscgu, d_Ascgu, (void*)d_Zgu, d_ctae, d_ctam, d_ctan, d_eoff,
                 g_fuse_gather ? d_tok : nullptr, nslot_pad - 1, NGU_TILES, g_f16};
  GArgs ga_dn = {(const uint4*)d_A4dn, (const uint2*)d_Bdn, d_Wscdn, d_Ascdn, (void*)d_Zdn,
                 d_ctdae, d_ctdam, d_ctdan, d_eoff, nullptr, nslot_pad - 1, NDN_TILES, g_f16};
  CtaList cl_gu, cl_dn;
  int gu_grid = 0, dn_grid = 0;
  auto cp_cta = [&](const CtaList& l, int* de, int* dm, int* dn) {
    HIPCHK(hipMemcpy(de, l.e.data(), l.e.size() * 4, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dm, l.m.data(), l.m.size() * 4, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(dn, l.n.data(), l.n.size() * 4, hipMemcpyHostToDevice));
  };
  auto select_gu = [&](int v) {
    build_cta_list(eoff, NGU_TILES, GU_VARS[v].nt, GU_VARS[v].waves, GU_VARS[v].mtw, cl_gu);
    gu_grid = (int)cl_gu.e.size();
    cp_cta(cl_gu, d_ctae, d_ctam, d_ctan);
  };
  auto select_dn = [&](int v) {
    build_cta_list(eoff, NDN_TILES, DN_VARS[v].nt, DN_VARS[v].waves, DN_VARS[v].mtw, cl_dn);
    dn_grid = (int)cl_dn.e.size();
    cp_cta(cl_dn, d_ctdae, d_ctdam, d_ctdan);
  };
  select_gu(g_gu_var);
  select_dn(g_dn_var);
  printf("CTAs: gate/up %d (%s), down %d (%s)\n", gu_grid, GU_VARS[g_gu_var].name,
         dn_grid, DN_VARS[g_dn_var].name);

  // ---------------- kernel launch lambdas
  auto launch_quant_gu = [&]() {
    int warps = 4;
    quant_a4_kernel<D><<<(T_pad + warps - 1) / warps, warps * 32>>>(
        d_X, D, d_ident, d_sugu, d_A4gu, d_Asctok, T_pad);
    if (!g_fuse_gather)
      gather_a4_kernel<<<(nslot_pad + 3) / 4, 256>>>((const uint4*)d_A4gu, d_tok,
                                                     (uint4*)d_A4gu_slot, nslot_pad, D / 32);
    gather_asc_kernel<<<(nslot_pad + 255) / 256, 256>>>(d_Asctok, d_tok, d_Ascgu, nslot_pad);
  };
  auto launch_gemm_gu = [&]() { launch_gu_var(g_gu_var, gu_grid, ga_gu); };
  auto launch_post = [&]() {
    int warps = 4;
    if (g_f16)
      post_swiglu_kernel<_Float16><<<(nslot_pad + warps - 1) / warps, warps * 32>>>(
          (const _Float16*)d_Zgu, d_svgu, d_sudn, d_A4dn, d_Ascdn, nslot_pad);
    else
      post_swiglu_kernel<float><<<(nslot_pad + warps - 1) / warps, warps * 32>>>(
          d_Zgu, d_svgu, d_sudn, d_A4dn, d_Ascdn, nslot_pad);
  };
  auto launch_gemm_dn = [&]() { launch_dn_var(g_dn_var, dn_grid, ga_dn); };
  auto launch_reduce = [&]() {
    int warps = 4;
    if (g_f16)
      reduce_kernel<_Float16><<<(T + warps - 1) / warps, warps * 32>>>(
          (const _Float16*)d_Zdn, d_wgt, d_tslot, d_svdn, d_out, T);
    else
      reduce_kernel<float><<<(T + warps - 1) / warps, warps * 32>>>(
          d_Zdn, d_wgt, d_tslot, d_svdn, d_out, T);
  };

  double t_qgu = bench_ms(launch_quant_gu, reps);
  double t_gu = bench_ms(launch_gemm_gu, reps);
  double t_post = bench_ms(launch_post, reps);
  double t_dn = bench_ms(launch_gemm_dn, reps);
  double t_red = bench_ms(launch_reduce, reps);
  double t_all = bench_ms([&]() {
    launch_quant_gu(); launch_gemm_gu(); launch_post(); launch_gemm_dn(); launch_reduce();
  }, reps);

  double flop_gu = 2.0 * nslot * NGU * D;
  double flop_dn = 2.0 * nslot * OD * H;
  printf("\n-- per-kernel times (1 layer, %d tokens, best of %d) --\n", T, reps);
  printf("A4 quant gate/up : %8.3f ms\n", t_qgu);
  printf("gemm gate+up     : %8.3f ms   %7.2f TFLOP/s\n", t_gu, flop_gu / t_gu / 1e9);
  printf("swiglu+rot+quant : %8.3f ms\n", t_post);
  printf("gemm down        : %8.3f ms   %7.2f TFLOP/s\n", t_dn, flop_dn / t_dn / 1e9);
  printf("weighted reduce  : %8.3f ms\n", t_red);
  printf("full block       : %8.3f ms   %7.2f TFLOP/s (useful)\n", t_all,
         (flop_gu + flop_dn) / t_all / 1e9);
  printf("x40 layers       : %8.3f ms  MoE per pass\n", t_all * LAYERS);

  // ---------------- variant sweep
  if (do_tune) {
    printf("\n-- GEMM variant sweep (T=%d, best of %d; vs variant 0, values must match) --\n",
           T, reps);
    std::vector<float> ref_gu((size_t)nslot_pad * NGU), ref_dn((size_t)nslot_pad * OD);
    select_gu(0);
    launch_gu_var(0, gu_grid, ga_gu);
    HIPCHK(hipDeviceSynchronize());
    HIPCHK(hipMemcpy(ref_gu.data(), d_Zgu, ref_gu.size() * 4, hipMemcpyDeviceToHost));
    double base_gu = bench_ms([&]() { launch_gu_var(0, gu_grid, ga_gu); }, reps);
    for (int v = 0; v < N_GU_VARS; v++) {
      select_gu(v);
      double t = bench_ms([&]() { launch_gu_var(v, gu_grid, ga_gu); }, reps);
      std::vector<float> got((size_t)nslot_pad * NGU);
      size_t valid = (size_t)eoff[NEXP] * NGU;
      HIPCHK(hipMemset(d_Zgu, 0x7f, valid * 4));
      launch_gu_var(v, gu_grid, ga_gu);
      HIPCHK(hipDeviceSynchronize());
      HIPCHK(hipMemcpy(got.data(), d_Zgu, got.size() * 4, hipMemcpyDeviceToHost));
      double mx = 0; size_t unwritten = 0;
      for (size_t i = 0; i < valid; i++) {
        mx = std::max(mx, (double)fabsf(got[i] - ref_gu[i]));
        if (got[i] > 3e38f) unwritten++;
      }
      printf("gu v%-2d %-22s ctas %7d  %8.3f ms  %6.2f TFLOP/s  %5.2fx  maxdiff %.3g unwritten %zu\n",
             v, GU_VARS[v].name, gu_grid, t, 2.0 * nslot * NGU * D / t / 1e9, base_gu / t, mx,
             unwritten);
    }
    select_dn(g_dn_var = 0);
    launch_dn_var(0, dn_grid, ga_dn);
    HIPCHK(hipDeviceSynchronize());
    HIPCHK(hipMemcpy(ref_dn.data(), d_Zdn, ref_dn.size() * 4, hipMemcpyDeviceToHost));
    double base_dn = bench_ms([&]() { launch_dn_var(0, dn_grid, ga_dn); }, reps);
    for (int v = 0; v < N_DN_VARS; v++) {
      select_dn(v);
      double t = bench_ms([&]() { launch_dn_var(v, dn_grid, ga_dn); }, reps);
      std::vector<float> got((size_t)nslot_pad * OD);
      size_t valid = (size_t)eoff[NEXP] * OD;
      HIPCHK(hipMemset(d_Zdn, 0x7f, valid * 4));
      launch_dn_var(v, dn_grid, ga_dn);
      HIPCHK(hipDeviceSynchronize());
      HIPCHK(hipMemcpy(got.data(), d_Zdn, got.size() * 4, hipMemcpyDeviceToHost));
      double mx = 0; size_t unwritten = 0;
      for (size_t i = 0; i < valid; i++) {
        mx = std::max(mx, (double)fabsf(got[i] - ref_dn[i]));
        if (got[i] > 3e38f) unwritten++;
      }
      printf("dn v%-2d %-22s ctas %7d  %8.3f ms  %6.2f TFLOP/s  %5.2fx  maxdiff %.3g unwritten %zu\n",
             v, DN_VARS[v].name, dn_grid, t, 2.0 * nslot * OD * H / t / 1e9, base_dn / t, mx,
             unwritten);
    }
    g_gu_var = g_dn_var = 0;
  }

  // ---------------- validation
  if (do_verify) {
    printf("\n-- validation vs CPU fp32 reference (T=%d) --\n", T);
    size_t a4rows = g_fuse_gather ? (size_t)T_pad : (size_t)nslot_pad;
    std::vector<char> A4gu_h(a4rows * (D / 2));
    std::vector<uint16_t> Ascgu_h((size_t)(nslot_pad / 16) * NG_GU * 16);
    HIPCHK(hipMemcpy(A4gu_h.data(), g_fuse_gather ? d_A4gu : d_A4gu_slot, A4gu_h.size(),
                     hipMemcpyDeviceToHost));
    // the A4 rows are token-indexed when the gather is fused away
    auto arow = [&](int r) { return g_fuse_gather ? p_tok[r] : r; };
    HIPCHK(hipMemcpy(Ascgu_h.data(), d_Ascgu, Ascgu_h.size() * 2, hipMemcpyDeviceToHost));
    std::vector<int> pad2real((size_t)nslot_pad, -1);
    for (int s = 0; s < nslot; s++) pad2real[real2pad[s]] = s;
    std::vector<std::vector<int>> realrows(NEXP);
    for (int s = 0; s < nslot; s++) realrows[slot_exp[s]].push_back(real2pad[s]);

    auto cpu_gemm = [&](const float* W, const float* A, float* C, int M, int N, int K,
                        int lda) {
      // C[r][n] = sum_k W[n][k] * A[r][k]
#pragma omp parallel for schedule(dynamic, 1)
      for (int r = 0; r < M; r++) {
        const float* a = A + (size_t)r * lda;
        float* c = C + (size_t)r * N;
        for (int n = 0; n < N; n++) {
          const float* w = W + (size_t)n * K;
          float sacc = 0.f;
          for (int k = 0; k < K; k++) sacc += w[k] * a[k];
          c[n] = sacc;
        }
      }
    };
    std::vector<float> zgu_ref((size_t)nslot_pad * NGU, 0.f);
    double t0 = now_ms();
    for (int e = 0; e < NEXP; e++) {
      auto& rows = realrows[e];
      int m = (int)rows.size();
      if (!m) continue;
      std::vector<float> Ag((size_t)m * D);
      for (int i = 0; i < m; i++)
        memcpy(&Ag[(size_t)i * D], &X[(size_t)slot_tok[pad2real[rows[i]]] * D], D * 4);
      std::vector<float> Cg((size_t)m * NGU);
      cpu_gemm(Wgu.data() + (size_t)e * NGU * D, Ag.data(), Cg.data(), m, NGU, D, D);
      for (int i = 0; i < m; i++)
        memcpy(&zgu_ref[(size_t)rows[i] * NGU], &Cg[(size_t)i * NGU], NGU * 4);
    }
    double t1 = now_ms();
    printf("cpu ref gate/up: %.1f s\n", (t1 - t0) / 1000.);

    std::vector<float> q_gu;
    copyZ(q_gu, d_Zgu, g_f16, (size_t)nslot_pad * NGU);
    auto rel_l2_rows = [&](const std::vector<float>& a, const std::vector<float>& b, int n) {
      double num = 0, den = 0;
      for (int s = 0; s < nslot; s++) {
        int r = real2pad[s];
        for (int i = 0; i < n; i++) {
          double d = (double)a[(size_t)r * n + i] - b[(size_t)r * n + i];
          num += d * d; den += (double)b[(size_t)r * n + i] * b[(size_t)r * n + i];
        }
      }
      return sqrt(num / den);
    };
    // kernel output lives in the rotated domain:  Z = Hn . diag(sv) . y
    auto to_kernel_domain = [&](const std::vector<float>& y, int N, const std::vector<float>& sv,
                                int nrows) {
      std::vector<float> out((size_t)nrows * N);
      for (int r = 0; r < nrows; r++)
        for (int b = 0; b < N / 128; b++) {
          float v[128];
          for (int i = 0; i < 128; i++) v[i] = y[(size_t)r * N + b * 128 + i] * sv[b * 128 + i];
          h128(v);
          for (int i = 0; i < 128; i++) out[(size_t)r * N + b * 128 + i] = v[i];
        }
      return out;
    };
    std::vector<float> zgu_ref_rot = to_kernel_domain(zgu_ref, NGU, sv_gu, nslot_pad);
    printf("gate/up rel-L2 (int4 W4 + A4 vs fp32 exact, rotated domain) = %.5f\n",
           rel_l2_rows(q_gu, zgu_ref_rot, NGU));

    // SwiGLU + down reference (fp32)
    std::vector<float> h_ref((size_t)nslot_pad * H, 0.f);
    for (int s = 0; s < nslot; s++) {
      int r = real2pad[s];
      for (int i = 0; i < H; i++) {
        float g = zgu_ref[(size_t)r * NGU + i];
        float u = zgu_ref[(size_t)r * NGU + H + i];
        h_ref[(size_t)r * H + i] = (g / (1.f + expf(-g))) * u;
      }
    }
    std::vector<float> zdn_ref((size_t)nslot_pad * OD, 0.f);
    t0 = now_ms();
    for (int e = 0; e < NEXP; e++) {
      auto& rows = realrows[e];
      int m = (int)rows.size();
      if (!m) continue;
      std::vector<float> Ag((size_t)m * H);
      for (int i = 0; i < m; i++) memcpy(&Ag[(size_t)i * H], &h_ref[(size_t)rows[i] * H], H * 4);
      std::vector<float> Cg((size_t)m * OD);
      cpu_gemm(Wdn.data() + (size_t)e * OD * H, Ag.data(), Cg.data(), m, OD, H, H);
      for (int i = 0; i < m; i++)
        memcpy(&zdn_ref[(size_t)rows[i] * OD], &Cg[(size_t)i * OD], OD * 4);
    }
    t1 = now_ms();
    printf("cpu ref down:    %.1f s\n", (t1 - t0) / 1000.);
    std::vector<float> q_dn;
    copyZ(q_dn, d_Zdn, g_f16, (size_t)nslot_pad * OD);
    std::vector<float> zdn_ref_rot = to_kernel_domain(zdn_ref, OD, sv_dn, nslot_pad);
    printf("down    rel-L2 (int4 W4 + A4 vs fp32 exact, rotated domain) = %.5f\n",
           rel_l2_rows(q_dn, zdn_ref_rot, OD));

    // final outputs
    std::vector<float> out_ref((size_t)T * OD, 0.f);
    for (int t = 0; t < T; t++)
      for (int k = 0; k < TOPK; k++) {
        int s = tslot[(size_t)t * TOPK + k];
        float w = slot_w_pad_h[s];
        for (int i = 0; i < OD; i++) out_ref[(size_t)t * OD + i] += w * zdn_ref[(size_t)s * OD + i];
      }
    std::vector<float> out_q((size_t)T * OD);
    HIPCHK(hipMemcpy(out_q.data(), d_out, (size_t)T * OD * 4, hipMemcpyDeviceToHost));
    double num = 0, den = 0, maxabs = 0, maxrel = 0;
    for (size_t i = 0; i < out_q.size(); i++) {
      double d = (double)out_q[i] - out_ref[i];
      num += d * d; den += (double)out_ref[i] * out_ref[i];
      maxabs = std::max(maxabs, fabs(d));
      if (fabs((double)out_ref[i]) > 1e-3)
        maxrel = std::max(maxrel, fabs(d) / fabs((double)out_ref[i]));
    }
    printf("MoE block rel-L2 (int4/A4 vs fp32) = %.5f\n", sqrt(num / den));
    printf("MoE block max abs err = %.4g  max rel err = %.4g\n", maxabs, maxrel);
    int agree = 0, ncls = 128;
    for (int t = 0; t < T; t++) {
      int a1 = 0, b1 = 0;
      float va = -1e30f, vb = -1e30f;
      for (int c = 0; c < ncls; c++) {
        float sa = 0, sb = 0;
        for (int i = 0; i < OD / ncls; i++) {
          sa += out_q[(size_t)t * OD + c * (OD / ncls) + i];
          sb += out_ref[(size_t)t * OD + c * (OD / ncls) + i];
        }
        if (sa > va) { va = sa; a1 = c; }
        if (sb > vb) { vb = sb; b1 = c; }
      }
      agree += (a1 == b1);
    }
    printf("synthetic softmax top-1 agreement = %d/%d (%.2f%%)\n", agree, T, 100.0 * agree / T);

    // ---- post-kernel check: dequantized A4(down input) vs host H128(su_dn * h_ref)
    {
      std::vector<char> A4dn_h((size_t)nslot_pad * (H / 2));
      std::vector<uint16_t> Ascdn_h((size_t)(nslot_pad / 16) * NG_DN * 16);
      HIPCHK(hipMemcpy(A4dn_h.data(), d_A4dn, A4dn_h.size(), hipMemcpyDeviceToHost));
      HIPCHK(hipMemcpy(Ascdn_h.data(), d_Ascdn, Ascdn_h.size() * 2, hipMemcpyDeviceToHost));
      double num = 0, den = 0;
      for (int s = 0; s < nslot; s++) {
        int r = real2pad[s];
        for (int g = 0; g < NG_DN; g++) {
          float vh[128];
          for (int k = 0; k < 128; k++) vh[k] = h_ref[(size_t)r * H + g * 128 + k] * su_dn[g * 128 + k];
          h128(vh);
          float sc = h2f(Ascdn_h[(size_t)(r / 16) * NG_DN * 16 + g * 16 + (r % 16 & 1) * 8 + (r % 16 >> 1)]);
          for (int ks = 0; ks < 8; ks++) {
            for (int b = 0; b < 8; b++) {
              int e0 = (b < 4) ? 2 * b : 8 + 2 * (b - 4);
              uint16_t by = *(uint16_t*)(&A4dn_h[(size_t)r * (H / 2) + (g * 8 + ks) * 8 + b]);
              for (int hh = 0; hh < 2; hh++) {
                int v = (by >> (4 * hh)) & 15; if (v >= 8) v -= 16;
                double d = (double)v * sc - vh[ks * 16 + e0 + hh];
                num += d * d; den += (double)vh[ks * 16 + e0 + hh] * vh[ks * 16 + e0 + hh];
              }
            }
          }
        }
      }
      printf("A4(down) dequant vs host H128(su*h_ref) rel-L2 = %.5f\n", sqrt(num / den));
    }
    {
      if (g_fuse_gather) {
        printf("A4 gather: fused away (gate/up A4 stays token-indexed, GEMM reads via tok[])\n");
      } else {
        std::vector<char> tokbuf((size_t)T_pad * (D / 2));
        HIPCHK(hipMemcpy(tokbuf.data(), d_A4gu, tokbuf.size(), hipMemcpyDeviceToHost));
        int bad = 0, firstbad = -1;
        for (int s = 0; s < nslot; s++) {
          int r = real2pad[s];
          if (memcmp(&tokbuf[(size_t)p_tok[r] * (D / 2)], &A4gu_h[(size_t)r * (D / 2)], D / 2) != 0) {
            if (firstbad < 0) firstbad = r;
            bad++;
          }
        }
        printf("A4 gather mismatches: %d/%d (first bad row %d)\n", bad, nslot, firstbad);
      }
    }

    // exactness check: kernel int32 chain vs fp32 GEMM over the *same* dequantized
    // int4 operands, in the rotated domain.  Isolates kernel arithmetic from
    // quantization error.  (Expert 0 only, all of its rows.)
    {
      int e = 0;
      auto& rows = realrows[e];
      int m = (int)rows.size();
      std::vector<float> G((size_t)NGU * D), Aq((size_t)m * D), Cq((size_t)m * NGU, 0.f);
      // dequantize packed weights
      for (int nt = 0; nt < NGU / 16; nt++)
        for (int ks = 0; ks < KS_GU; ks++)
          for (int lane = 0; lane < 16; lane++) {
            uint32_t d0 = pgu.op[((((size_t)e * (NGU / 16) + nt) * KS_GU + ks) * 16 + lane) * 2];
            uint32_t d1 = pgu.op[((((size_t)e * (NGU / 16) + nt) * KS_GU + ks) * 16 + lane) * 2 + 1];
            int o = nt * 16 + lane;
            uint16_t sc = pgu.sc[(size_t)(e * NGU + o) * NG_GU + (ks * 16) / 128];
            float f = h2f(sc);
            for (int j = 0; j < 8; j++) {
              int v0 = (int)((d0 >> (4 * j)) & 15); if (v0 >= 8) v0 -= 16;
              int v1 = (int)((d1 >> (4 * j)) & 15); if (v1 >= 8) v1 -= 16;
              G[(size_t)o * D + ks * 16 + j] = v0 * f;
              G[(size_t)o * D + ks * 16 + 8 + j] = v1 * f;
            }
          }
      // dequantize A4 for this expert's rows
      for (int i = 0; i < m; i++) {
        int r = rows[i];
        for (int ks = 0; ks < KS_GU; ks++) {
          uint16_t nib = *(uint16_t*)((char*)A4gu_h.data() + (size_t)arow(r) * (D / 2) + ks * 8 + 0);
          // rebuild all 8 bytes of the operand for this k-step (4 lanes cooperate)
          float rv[16];
          for (int b = 0; b < 4; b++) {
            uint16_t w16 = *(uint16_t*)((char*)A4gu_h.data() + (size_t)arow(r) * (D / 2) + ks * 8 + 2 * b);
            for (int j = 0; j < 4; j++) {
              int v = (w16 >> (4 * j)) & 15;
              rv[4 * b + j] = (float)(v >= 8 ? v - 16 : v);
            }
          }
          (void)nib;
          float s = h2f(Ascgu_h.data()[(size_t)(r / 16) * NG_GU * 16 + (ks * 16 / 128) * 16 +
                                     (r % 16 & 1) * 8 + (r % 16 >> 1)]);
          for (int j = 0; j < 16; j++) Aq[(size_t)i * D + ks * 16 + j] = rv[j] * s;
        }
      }
      // diagnostics: compare dequantized operands against the host-side rotated truth
      {
        std::vector<float> uhost((size_t)m * D);
        for (int i = 0; i < m; i++) {
          const float* xr = &X[(size_t)slot_tok[pad2real[rows[i]]] * D];
          for (int k = 0; k < D; k++) uhost[(size_t)i * D + k] = xr[k] * su_gu[k];
          for (int kb = 0; kb < D / 128; kb++)
            h128(&uhost[(size_t)i * D + kb * 128]);
        }
        double n3 = 0, d3 = 0;
        for (size_t i = 0; i < Aq.size(); i++) { double dd = Aq[i] - uhost[i]; n3 += dd * dd; d3 += (double)uhost[i] * uhost[i]; }
        printf("  A4 dequant vs host H128(x*su) rel-L2 = %.5f\n", sqrt(n3 / d3));
        std::vector<float> Gh((size_t)NGU * D);
        rotate_w(Wgu.data() + (size_t)e * NGU * D, Gh.data(), NGU, D, su_gu.data(), sv_gu.data());
        double n4 = 0, d4 = 0;
        for (size_t i = 0; i < G.size(); i++) { double dd = G[i] - Gh[i]; n4 += dd * dd; d4 += (double)Gh[i] * Gh[i]; }
        printf("  W4 dequant vs host rotate(W) rel-L2   = %.5f\n", sqrt(n4 / d4));
      }
      cpu_gemm(G.data(), Aq.data(), Cq.data(), m, NGU, D, D);
      double n2 = 0, d2 = 0;
      for (int i = 0; i < m; i++) {
        int r = rows[i];
        for (int o = 0; o < NGU; o++) {
          double dd = (double)q_gu[(size_t)r * NGU + o] - Cq[(size_t)i * NGU + o];
          n2 += dd * dd; d2 += (double)Cq[(size_t)i * NGU + o] * Cq[(size_t)i * NGU + o];
        }
      }
      printf("kernel exactness (int32 WMMA vs fp32 over same int4 operands, expert 0) = %.6f\n",
             sqrt(n2 / d2));
      // host-unrotate the kernel-domain result and compare with the fp32 truth
      {
        double n5 = 0, d5 = 0;
        for (int i = 0; i < m; i++) {
          int r = rows[i];
          for (int b = 0; b < NGU / 128; b++) {
            float col[128];
            for (int k = 0; k < 128; k++) col[k] = Cq[(size_t)i * NGU + b * 128 + k];
            h128(col);
            for (int k = 0; k < 128; k++) {
              int o = b * 128 + k;
              double got = col[k] * sv_gu[o];
              double want = zgu_ref[(size_t)r * NGU + o];
              n5 += (got - want) * (got - want); d5 += want * want;
            }
          }
        }
        printf("host Hn(Cq)*sv vs fp32 gate/up truth = %.5f\n", sqrt(n5 / d5));
      }
    }
  }
  return 0;
}
