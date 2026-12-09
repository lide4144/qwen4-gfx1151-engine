// Qwen4 grouped expert prefill with on-the-fly K-quant decode.
//
// Adapted from gufo-org/gufo v0.40.0, MIT (RoutedPairF16Kernel,
// RoutedDownF16Kernel, RoutedPadBoundsKernel, RoutedScatterKernel,
// CodesToHalves / permlanex16 fragment handling and the 128-token bucket
// schedule; src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp).
// Copyright (c) 2026 gufo contributors. See NOTICE at the repository root.
// The Q6_K down specialization and the llama.cpp routing/epilogue glue are
// ours; Gufo's kernels cover Q4_K/Q5_K/Q5_1/Q8_0.
//
// The routed assignments are compacted by expert into 16-row padded buckets
// (pad_bounds), and each launch covers one (expert, 128-token) bucket. Weights
// stay in HBM in Q4_K/Q6_K form: every wave decodes only its own sixteen weight
// rows, one 16-element K fragment per lane, straight from the compressed blocks
// into F16 registers for the WMMA. Codes become halves through a byte permute
// into the mantissa of 1024.0 (0x6400 | q = 1024 + q exactly for q < 32), a
// packed subtract of the magic (exact) and one packed FMA with the per-sub-block
// (scale, bias). There is no F16 shadow: the experts cost their compressed bytes
// in HBM, and the tensor cores accumulate the full K extent in F32.

#include "moe-lds.cuh"

#ifdef GGML_USE_HIP
#include "ggml-backend.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include <hip/hip_fp16.h>

// The stage pipelines are dispatched through C++20 lambda template parameters
// (Gufo's layout, kept for identical codegen). The tree builds as gnu++17, where
// that is an accepted extension; silence the extension warning rather than
// restructuring the stage bodies.
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wc++20-extensions"
#endif

namespace {

constexpr int kHidden  = 2048;
constexpr int kWidth   = 512;
constexpr int kExperts = 256;
constexpr int kTop     = 8;
constexpr int kThreads = 256;

constexpr int kTileTokens = 128;  // tokens per bucket launch (BN)
constexpr int kPairRows   = 64;   // gate/up output rows per block
constexpr int kDownRows   = 128;  // down output rows per block
constexpr int kBk         = 2;    // K32 sub-blocks per stage
// Down-projection schedule knobs (see docs-lds-down-opt.md). The down GEMM is
// less arithmetic-dense than gate/up and is LDS-occupancy limited, so it gets
// its own stage depth, block shape and epilogue chunking.
constexpr int kDownThreads   = 256;  // 256, or 512 with kDownRows=256
constexpr int kDownBk        = 2;    // K32 sub-blocks per stage in the down kernel
constexpr int kDownEpiTokens = 64;   // tokens staged per epilogue chunk

constexpr int kDownActPad    = 1;    // extra 16B pad slot on the activation stride

constexpr std::size_t kQ4KBlockBytes = 144;
constexpr std::size_t kQ6KBlockBytes = 210;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float    __attribute__((ext_vector_type(8)));
using Uint8v = std::uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float SigmoidF(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float SiluF(float x) {
    return x * SigmoidF(x);
}

__device__ __forceinline__ Float8 Wmma(Half16 a, Half16 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

// Four codes packed one per byte become four halves 1024 + q, minus the magic,
// then the affine (scale, bias) in one packed FMA.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes, __half2 magic, __half2 scale2,
        __half2 bias2, __half2 & lo, __half2 & hi) {
    const std::uint32_t p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
    const std::uint32_t p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

// Lane i receives lane i ^ 16's value; every lane is active, so no operand
// copy is needed.
__device__ __forceinline__ std::uint32_t SwapHalves(std::uint32_t v) {
    std::uint32_t old;
    asm("" : "=v"(old));
    return static_cast<std::uint32_t>(
            __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v),
                    0x76543210, 0xfedcba98, false, false));
}

// Bit s of each of the four bytes of w, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
    return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

__device__ __forceinline__ void Q4KScaleMin(const uint4 & h, int sb32, std::uint32_t & sc,
        std::uint32_t & mn) {
    const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
    const std::uint32_t scale_byte = h.y >> shift;
    const std::uint32_t min_byte   = h.z >> shift;
    if (sb32 < 4) {
        sc = scale_byte & 0x3FU;
        mn = min_byte & 0x3FU;
    } else {
        const std::uint32_t packed = h.w >> shift;
        sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
        mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
    }
}

// ---------------------------------------------------------------------------
// Routing: compact the (token, slot) assignments by expert into 16-row padded
// buckets, write the (expert, 128-token bucket) tile map, and the row maps.
// ---------------------------------------------------------------------------

__global__ void moe_lds_histogram(const int32_t * __restrict__ ids, int * __restrict__ counts,
        int routes, int experts, int top_k) {
    __shared__ int local[256];
    const int e = threadIdx.x;
    local[e] = 0;
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + e;
    if (i < routes) {
        const int expert = ids[(i / top_k) * experts + (i % top_k)];
        if (expert >= 0 && expert < experts) {
            atomicAdd(&local[expert], 1);
        }
    }
    __syncthreads();
    if (local[e]) {
        atomicAdd(counts + e, local[e]);
    }
}

// One block: exclusive scan of the 16-padded counts into pad_bounds, clear the
// padding rows, and append one tile per 128-token bucket of every expert.
__global__ void moe_lds_pad_bounds(const int * __restrict__ counts, int * __restrict__ pad_bounds,
        int * __restrict__ cursors, int32_t * __restrict__ rows_token,
        int32_t * __restrict__ rows_slot, int32_t * __restrict__ tiles, int experts) {
    __shared__ int padded[256];
    const int e = threadIdx.x;
    padded[e] = ((counts[e] + 15) / 16) * 16;
    cursors[e] = 0;
    __syncthreads();
    if (e == 0) {
        int running = 0;
        int ntile   = 0;
        for (int i = 0; i < experts; ++i) {
            pad_bounds[i] = running;
            running += padded[i];
        }
        pad_bounds[experts] = running;
        for (int i = 0; i < experts; ++i) {
            const int buckets = (counts[i] + kTileTokens - 1) / kTileTokens;
            for (int j = 0; j < buckets; ++j) {
                tiles[ntile++] = i | (j << 16);
            }
        }
    }
    __syncthreads();
    for (int row = counts[e]; row < padded[e]; ++row) {
        const int at = pad_bounds[e] + row;
        rows_token[at] = -1;
        rows_slot[at]  = -1;
    }
}

__global__ void moe_lds_scatter(const int32_t * __restrict__ ids, const int32_t * __restrict__ pad_bounds,
        int32_t * __restrict__ cursors, int32_t * __restrict__ rows_token,
        int32_t * __restrict__ rows_slot, int routes, int experts, int top_k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= routes) {
        return;
    }
    const int expert = ids[(i / top_k) * experts + (i % top_k)];
    if (expert < 0) {
        return;
    }
    const int c = pad_bounds[expert] + atomicAdd(&cursors[expert], 1);
    rows_token[c] = i / top_k;  // token row
    rows_slot[c]  = i;          // (token, slot) output row = route index
}

__global__ void moe_lds_narrow(const float * __restrict__ in, __half * __restrict__ out, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = __float2half(in[i]);
    }
}

__global__ void moe_lds_clear_tiles(int32_t * __restrict__ tiles, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tiles[i] = -1;
    }
}

// ---------------------------------------------------------------------------
// Paired gate/up projection with SwiGLU, 128-token buckets (Q4_K).
// ---------------------------------------------------------------------------

__launch_bounds__(256) __global__ void moe_lds_pair_q4k(const void * __restrict__ w_gate,
        const void * __restrict__ w_up, const __half * __restrict__ x,
        const int32_t * __restrict__ tiles, const int32_t * __restrict__ pad_bounds,
        const int32_t * __restrict__ rows_in, const int32_t * __restrict__ rows_out,
        __half * __restrict__ out, int m, int k) {
    constexpr int BN = kTileTokens;
    constexpr int kTokTiles = BN / 16;
    constexpr int kRows = kPairRows;
    constexpr int kActStride = BN + 1;
    constexpr int kActBytes = kBk * 4 * kActStride * 16;
    constexpr int kPairStride = kRows + 2;
    constexpr int kEpilogueBytes = BN * kPairStride * 2;
    constexpr int kLdsBytes = kActBytes > kEpilogueBytes ? kActBytes : kEpilogueBytes;
    __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
    auto * s_act = reinterpret_cast<uint4 *>(lds);

    const int32_t tile = tiles[blockIdx.y];
    if (tile < 0) {
        return;
    }
    const int expert = tile & 0xFFFF;
    const int t_local = (tile >> 16) * BN;
    const int bucket_begin = pad_bounds[expert];
    const int bucket_rows  = pad_bounds[expert + 1] - bucket_begin;
    const int live_tok_tiles = min(kTokTiles, (bucket_rows - t_local + 15) / 16);
    const int num_sb = k / 256;
    const std::size_t row_bytes = static_cast<std::size_t>(k / 256) * kQ4KBlockBytes;

    const int tid       = static_cast<int>(threadIdx.x);
    const int wave_id   = tid >> 5;
    const int lane_id   = tid & 31;
    const int sub_lane  = lane_id & 15;
    const int half_id   = lane_id >> 4;
    const int r_block   = static_cast<int>(blockIdx.x) * kRows;
    // Tile rows 0-7 are gate rows, 8-15 the matching up rows.
    const int row = r_block + (wave_id * 8) + (sub_lane % 8);
    const bool row_live = row < m;
    const int f_c = half_id ^ (sub_lane & 1);
    const std::uint8_t * w_row = static_cast<const std::uint8_t *>(sub_lane < 8 ? w_gate : w_up) +
        (static_cast<std::size_t>(expert) * m + static_cast<std::size_t>(row_live ? row : m - 1)) * row_bytes;

    constexpr int kActFetch = BN * kBk * 4 / kThreads;
    const __half * a_src[kActFetch];
    int a_slot[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int chunk = tid + (i * kThreads);
        const int t     = chunk / (kBk * 4);
        const int sub   = chunk % (kBk * 4);
        const int c_row = t_local + t;
        const std::int32_t src = c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
        a_src[i]  = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8) : nullptr;
        a_slot[i] = (sub * kActStride) + t;
    }

    // A superblock's raw header and this lane's code chunks, loaded with its
    // first stage's fetch and decoded when that stage is committed.
    uint4 raw_header;
    uint4 raw_codes[4];
    uint4 header = make_uint4(0u, 0u, 0u, 0u);
    uint4 codes[4];
    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        a_data[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    const auto fetch_stage = [&]<int G>(int sb) {
        if constexpr (G == 0) {
            const auto * chunks = reinterpret_cast<const uint4 *>(w_row + (sb * kQ4KBlockBytes));
            raw_header = chunks[0];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                raw_codes[g] = chunks[1 + (g * 2) + f_c];
            }
        }
        const int kb0 = (sb * 8) + (G * 2);
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr) {
                a_data[i] = *reinterpret_cast<const uint4 *>(a_src[i] + (kb0 * 32));
            }
        }
    };

    std::uint32_t own_scale = 0;
    const auto commit_stage = [&]<int G>() {
        if constexpr (G == 0) {
            header = raw_header;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                codes[g] = raw_codes[g];
            }
        }
        const int sb32 = (2 * G) + f_c;
        std::uint32_t sc, mn;
        Q4KScaleMin(header, sb32, sc, mn);
        const __half2 dm = __builtin_bit_cast(__half2, header.x);
        const float scale  = row_live ? __low2float(dm)  * static_cast<float>(sc) : 0.0F;
        const float offset = row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        own_scale = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, -offset));
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            s_act[a_slot[i]] = a_data[i];
        }
    };

    Float8 acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
        acc[j] = Float8{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }

    const __half2 magic = __floats2half2_rn(-1024.0F, -1024.0F);
    const auto compute_stage = [&]<int G>() {
        const uint4 c = codes[G];
        const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
        const std::uint32_t peer_scale = SwapHalves(own_scale);
#pragma unroll
        for (int kb = 0; kb < kBk; ++kb) {
            const __half2 sb = __builtin_bit_cast(__half2, f_c == kb ? own_scale : peer_scale);
            const __half2 scale2 = __low2half2(sb);
            const __half2 bias2  = __high2half2(sb);
            __half2 h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t nib = (words[i] >> (4U * kb)) & 0x0F0F0F0FU;
                CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            Uint8v own;
            __builtin_memcpy(&own, &h[0], 32);
            Uint8v peer;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                peer[i] = SwapHalves(own[i]);
            }
            const Half16 a_lo = __builtin_bit_cast(Half16, own);
            const Half16 a_hi = __builtin_bit_cast(Half16, peer);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) {
                    continue;
                }
                const uint4 * frag = s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
                uint4 b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    b[q] = frag[q * kActStride];
                }
                Half16 b_lo;
                Half16 b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = Wmma(a_lo, b_lo, acc[j]);
                acc[j] = Wmma(a_hi, b_hi, acc[j]);
            }
        }
    };

    const auto run_stage = [&]<int G>(int sb) {
        commit_stage.template operator()<G>();
        __syncthreads();
        if constexpr (G < 3) {
            fetch_stage.template operator()<G + 1>(sb);
        } else if (sb + 1 < num_sb) {
            fetch_stage.template operator()<0>(sb + 1);
        }
        compute_stage.template operator()<G>();
        __syncthreads();
    };

    fetch_stage.template operator()<0>(0);
    for (int sb = 0; sb < num_sb; ++sb) {
        run_stage.template operator()<0>(sb);
        run_stage.template operator()<1>(sb);
        run_stage.template operator()<2>(sb);
        run_stage.template operator()<3>(sb);
    }

    // SwiGLU in registers, then stage all F16 results once so stores cover the
    // full 64-column output row.
    __half * scratch = reinterpret_cast<__half *>(lds);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
        if (j >= live_tok_tiles) {
            continue;
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            float product = acc[j][l + 4] * acc[j][l];
            asm volatile("" : "+v"(product));
            float value = product * SigmoidF(acc[j][l]);
            asm volatile("" : "+v"(value));
            scratch[(j * 16 + sub_lane) * kPairStride + wave_id * 8 + 2 * l + half_id] =
                __float2half(value);
        }
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < BN * kRows / (2 * kThreads); ++unit) {
        const int flat = (unit * kThreads + tid) * 2;
        const int t = t_local + flat / kRows;
        const int r = r_block + flat % kRows;
        if (t < bucket_rows && r < m) {
            const std::int32_t dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
                const auto offset = static_cast<std::size_t>(dst) * m + r;
                const int src = (flat / kRows) * kPairStride + flat % kRows;
                if (r + 1 < m) {
                    *reinterpret_cast<__half2 *>(out + offset) =
                        *reinterpret_cast<const __half2 *>(scratch + src);
                } else {
                    out[offset] = scratch[src];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Down projection over 128-token buckets, F16 in and out (Q6_K / Q4_K).
// Each lane decodes one K16 fragment of its own row per K32 block; the WMMA
// reads the fragment it needs from one lane per row and one permlanex16 brings
// the partner half. Q6_K's per-16-element scale is applied per lane, so the
// peer value already carries its own scale.
// ---------------------------------------------------------------------------

// kFused: write the top-k-weighted result straight into the FP32 destination
// (one atomic add per output element) instead of materialising the F16
// [route][2048] matrix for a separate reduction kernel.
template<bool kQ6, bool kFused>
__launch_bounds__(kDownThreads) __global__ void moe_lds_down(const void * __restrict__ w,
        const __half * __restrict__ x, const int32_t * __restrict__ tiles,
        const int32_t * __restrict__ pad_bounds, const int32_t * __restrict__ rows_in,
        const int32_t * __restrict__ rows_out, __half * __restrict__ out, int m, int k,
        const int32_t * __restrict__ rows_tok, const float * __restrict__ weights,
        float * __restrict__ acc_out) {
    constexpr int kBk = kDownBk;          // local schedule (this kernel only)
    constexpr int kThreads = kDownThreads;
    constexpr int BN = kTileTokens;
    constexpr int kTokTiles = BN / 16;
    constexpr std::size_t kBlockBytes = kQ6 ? kQ6KBlockBytes : kQ4KBlockBytes;
    constexpr int kActStride = BN + kDownActPad;
    constexpr int kActBytes = kBk * 4 * kActStride * 16;
    constexpr int kOutStride = kDownRows + 8;
    constexpr int kEpiTokens = kDownEpiTokens;
    constexpr int kEpiBytes = kEpiTokens * kOutStride * 2;
    constexpr int kLdsBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
    __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
    auto * s_act = reinterpret_cast<uint4 *>(lds);

    const int32_t tile = tiles[blockIdx.y];
    if (tile < 0) {
        return;
    }
    const int expert = tile & 0xFFFF;
    const int t_local = (tile >> 16) * BN;
    const int bucket_begin = pad_bounds[expert];
    const int bucket_rows  = pad_bounds[expert + 1] - bucket_begin;
    const int live_tok_tiles = min(kTokTiles, (bucket_rows - t_local + 15) / 16);
    const int num_sb = k / 256;
    const std::size_t row_bytes = static_cast<std::size_t>(k / 256) * kBlockBytes;

    const int tid      = static_cast<int>(threadIdx.x);
    const int wave_id  = tid >> 5;
    const int lane_id  = tid & 31;
    const int sub_lane = lane_id & 15;
    const int half_id  = lane_id >> 4;
    const int r_block  = static_cast<int>(blockIdx.x) * kDownRows;
    const int f_c      = half_id ^ (sub_lane & 1);
    const int row      = r_block + (wave_id * 16) + sub_lane;
    const bool row_live = row < m;
    const std::uint8_t * w_row = static_cast<const std::uint8_t *>(w) +
        (static_cast<std::size_t>(expert) * m + static_cast<std::size_t>(row_live ? row : m - 1)) * row_bytes;

    constexpr int kActFetch = BN * kBk * 4 / kThreads;
    const __half * a_src[kActFetch];
    int a_slot[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        const int chunk = tid + (i * kThreads);
        const int t     = chunk / (kBk * 4);
        const int sub   = chunk % (kBk * 4);
        const int c_row = t_local + t;
        const std::int32_t src = c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
        a_src[i]  = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8) : nullptr;
        a_slot[i] = (sub * kActStride) + t;
    }

    uint4 w_codes[2][kBk];    // Q6_K: ql; Q4_K: the K32 block's 16-byte code half
    uint4 w_high[2][kBk];     // Q6_K: qh
    std::uint32_t w_scale[2][kBk];
    uint4 a_data[kActFetch];
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
        a_data[i] = make_uint4(0u, 0u, 0u, 0u);
    }

    const auto fetch_stage = [&]<int S>(int kb0) {
#pragma unroll
        for (int b = 0; b < kBk; ++b) {
            const int kb = kb0 + b;
            const int sb = kb / 8;
            const int j  = kb % 8;
            const std::uint8_t * sbp = w_row + sb * kBlockBytes;
            // Fold the nibble / high-bit select of this K32 block into the staged
            // codes: the compute stage then only ORs the pieces together.
            if constexpr (kQ6) {
                const std::uint8_t * qlp = sbp + (j >> 2) * 64 + (j & 1) * 32 + f_c * 16;
                const std::uint8_t * qhp = sbp + 128 + (j >> 2) * 32 + f_c * 16;
                const uint4 ql = *reinterpret_cast<const uint4 *>(qlp);
                const uint4 qh = *reinterpret_cast<const uint4 *>(qhp);
                const unsigned bitoff = 2U * static_cast<unsigned>(j & 3);
                const unsigned nibsh  = 4U * static_cast<unsigned>((j >> 1) & 1);  // q3/q4 use the high nibble
                const auto high = [bitoff](std::uint32_t v) {
                    return ((v >> bitoff) & 0x03030303U) << 4U;
                };
                const auto low = [nibsh](std::uint32_t v) { return (v >> nibsh) & 0x0F0F0F0FU; };
                w_codes[S][b] = make_uint4(low(ql.x), low(ql.y), low(ql.z), low(ql.w));
                w_high[S][b]  = make_uint4(high(qh.x), high(qh.y), high(qh.z), high(qh.w));
                const std::uint16_t sc2 = *reinterpret_cast<const std::uint16_t *>(sbp + 192 + 2 * j);
                const int scl = static_cast<std::int8_t>(f_c ? (sc2 >> 8) : (sc2 & 0xFF));
                const __half d = __ushort_as_half(*reinterpret_cast<const std::uint16_t *>(sbp + 208));
                const float scale = row_live ? __half2float(d) * static_cast<float>(scl) : 0.0F;
                w_scale[S][b] = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, 0.0F));
            } else {
                const uint4 h = *reinterpret_cast<const uint4 *>(sbp);
                const uint4 raw = *reinterpret_cast<const uint4 *>(sbp + 16 + (j >> 1) * 32 + f_c * 16);
                const unsigned shift = 4U * static_cast<unsigned>(j & 1);
                const auto nib = [shift](std::uint32_t v) { return (v >> shift) & 0x0F0F0F0FU; };
                w_codes[S][b] = make_uint4(nib(raw.x), nib(raw.y), nib(raw.z), nib(raw.w));
                std::uint32_t sc, mn;
                Q4KScaleMin(h, j, sc, mn);
                const __half2 dm = __builtin_bit_cast(__half2, h.x);
                const float scale  = row_live ? __low2float(dm)  * static_cast<float>(sc) : 0.0F;
                const float offset = row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
                w_scale[S][b] = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, -offset));
            }
        }
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            if (a_src[i] != nullptr) {
                a_data[i] = *reinterpret_cast<const uint4 *>(a_src[i] + (kb0 * 32));
            }
        }
    };

    Float8 acc[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
        acc[j] = Float8{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }

    const __half2 magic = __floats2half2_rn(kQ6 ? -1056.0F : -1024.0F, kQ6 ? -1056.0F : -1024.0F);
    const auto compute_stage = [&]<int S>() {
#pragma unroll
        for (int kb = 0; kb < kBk; ++kb) {
            const __half2 sb = __builtin_bit_cast(__half2, w_scale[S][kb]);
            const __half2 scale2 = __low2half2(sb);
            const __half2 bias2  = __high2half2(sb);
            const std::uint32_t ql[4] = {w_codes[S][kb].x, w_codes[S][kb].y,
                                         w_codes[S][kb].z, w_codes[S][kb].w};
            const std::uint32_t qh[4] = {w_high[S][kb].x, w_high[S][kb].y,
                                         w_high[S][kb].z, w_high[S][kb].w};
            __half2 h[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t nib = kQ6 ? (ql[i] | qh[i]) : ql[i];
                CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            Uint8v own;
            __builtin_memcpy(&own, &h[0], 32);
            Uint8v peer;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                peer[i] = SwapHalves(own[i]);
            }
            const Half16 a_lo = __builtin_bit_cast(Half16, own);
            const Half16 a_hi = __builtin_bit_cast(Half16, peer);
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
                if (j >= live_tok_tiles) {
                    continue;
                }
                const uint4 * frag = s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
                uint4 b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    b[q] = frag[q * kActStride];
                }
                Half16 b_lo;
                Half16 b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = Wmma(a_lo, b_lo, acc[j]);
                acc[j] = Wmma(a_hi, b_hi, acc[j]);
            }
        }
    };

    const auto run_stage = [&]<int S>(int kb0) {
#pragma unroll
        for (int i = 0; i < kActFetch; ++i) {
            s_act[a_slot[i]] = a_data[i];
        }
        __syncthreads();
        if (kb0 + kBk < k / 32) {
            fetch_stage.template operator()<1 - S>(kb0 + kBk);
        }
        compute_stage.template operator()<S>();
        __syncthreads();
    };

    fetch_stage.template operator()<0>(0);
    for (int kb0 = 0; kb0 < k / 32; kb0 += 2 * kBk) {
        run_stage.template operator()<0>(kb0);
        if (kb0 + kBk < k / 32) {
            run_stage.template operator()<1>(kb0 + kBk);
        }
    }

    // Lane (token n, rows 2i + half) holds acc[j][i]: stage F16 values per half
    // tile, then store each token's 128 rows as 16-byte chunks.
    __half * scratch = reinterpret_cast<__half *>(lds);
#pragma unroll
    for (int part = 0; part < BN / kEpiTokens; ++part) {
        if (part * (kEpiTokens / 16) >= live_tok_tiles) {
            break;
        }
        if (part > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int jj = 0; jj < kEpiTokens / 16; ++jj) {
            const int j = part * (kEpiTokens / 16) + jj;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                scratch[((jj * 16) + sub_lane) * kOutStride + (wave_id * 16) + (2 * i) + half_id] =
                    __float2half(acc[j][i]);
            }
        }
        __syncthreads();
        constexpr int kChunks = kDownRows / 8;  // 8 output rows per store chunk
#pragma unroll
        for (int unit = 0; unit < kEpiTokens * kChunks / kThreads; ++unit) {
            const int flat  = (unit * kThreads) + tid;
            const int tr    = flat / kChunks;
            const int chunk = flat % kChunks;
            const int t = t_local + (part * kEpiTokens) + tr;
            const int r = r_block + (chunk * 8);
            if (t >= bucket_rows || r >= m) {
                continue;
            }
            const std::int32_t dst = rows_out[bucket_begin + t];
            if (dst < 0) {
                continue;
            }
            const __half * src = scratch + (tr * kOutStride) + (chunk * 8);
            if constexpr (kFused) {
                const int64_t tok = rows_tok[bucket_begin + t];
                if (tok < 0) {
                    continue;
                }
                const float wgt = weights[dst];
                float * o = acc_out + (tok * m) + r;
#pragma unroll
                for (int e = 0; e < 8 && r + e < m; ++e) {
                    atomicAdd(o + e, wgt * __half2float(src[e]));
                }
            } else {
                __half * o = out + (static_cast<std::size_t>(dst) * m) + r;
                if (m % 8 == 0) {
                    *reinterpret_cast<uint4 *>(o) = *reinterpret_cast<const uint4 *>(src);
                } else {
                    for (int e = 0; e < 8 && r + e < m; ++e) {
                        o[e] = src[e];
                    }
                }
            }
        }
    }
}

// Initial value for the fused top-k accumulation: the sigmoid-gated shared
// expert, or zero. Every routed slot then adds its weighted contribution with
// one atomic add per output element, so the F16 [route][2048] intermediate and
// the separate reduction kernel disappear from the graph.
__global__ void moe_lds_shared_init(const float * __restrict__ shared,
        const float * __restrict__ shared_gate, float * __restrict__ dst,
        int64_t n_embd, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    float v = 0.0F;
    if (shared != nullptr) {
        const float g = shared_gate ? 1.0F / (1.0F + __expf(-shared_gate[i / n_embd])) : 1.0F;
        v = g * shared[i];
    }
    dst[i] = v;
}

// ---------------------------------------------------------------------------
// F16 top-k reduction (+ optional fused sigmoid-gated shared expert).
// ---------------------------------------------------------------------------

constexpr int kReduceVec = 8;

__global__ void moe_lds_reduce(const __half * __restrict__ experts, const float * __restrict__ weights,
        const float * __restrict__ shared, const float * __restrict__ shared_gate,
        float * __restrict__ dst, int64_t n_embd, int top_k) {
    const int64_t token = blockIdx.x;
    const int64_t col = (static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x) * kReduceVec;
    if (col >= n_embd) {
        return;
    }
    const int64_t routes = token * top_k;
    const __half * rows = experts + routes * n_embd + col;
    float acc[kReduceVec];
#pragma unroll
    for (int i = 0; i < kReduceVec; ++i) {
        acc[i] = __half2float(rows[i]) * weights[routes];
    }
#pragma unroll
    for (int e = 1; e < top_k; ++e) {
        const float w = weights[routes + e];
        const __half * r = rows + static_cast<int64_t>(e) * n_embd;
#pragma unroll
        for (int i = 0; i < kReduceVec; ++i) {
            acc[i] = fmaf(__half2float(r[i]), w, acc[i]);
        }
    }
    if (shared != nullptr) {
        const float g = 1.0f / (1.0f + __expf(-shared_gate[token]));
        const float * s = shared + token * n_embd + col;
#pragma unroll
        for (int i = 0; i < kReduceVec; ++i) {
            acc[i] += g * s[i];
        }
    }
    float * o = dst + token * n_embd + col;
#pragma unroll
    for (int i = 0; i < kReduceVec; ++i) {
        o[i] = acc[i];
    }
}

// ---------------------------------------------------------------------------
// Host side.
// ---------------------------------------------------------------------------

// Fused top-k reduction: LLAMA_HIP_QWEN4_MOE_LDS_REDUCE=atomic. Default is the
// deterministic split reduction (F16 route matrix + moe_lds_reduce).
bool ggml_cuda_qwen4_moe_lds_fused_reduce() {
    const char * v = std::getenv("LLAMA_HIP_QWEN4_MOE_LDS_REDUCE");
    return v != nullptr && std::strcmp(v, "atomic") == 0;
}

bool moe_lds_env(const char * name) {
    const char * v = std::getenv(name);
    // Enabled by default on gfx1151 (quality-gated); LLAMA_HIP_QWEN4_MOE_LDS=0 disables.
    return v == nullptr || std::strcmp(v, "1") == 0;
}

struct LdsScratch {
    int32_t * pad_bounds = nullptr;
    int32_t * cursors    = nullptr;
    int32_t * rows_token = nullptr;
    int32_t * rows_slot  = nullptr;
    int32_t * tiles      = nullptr;
    int       slots      = 0;
    int       ntiles_max = 0;
};

void moe_lds_launch_routing(const int32_t * ids, int routes, int32_t * counts, LdsScratch & s,
        cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(counts, 0, kExperts * sizeof(int32_t), stream));
    const int blocks = (routes + kThreads - 1) / kThreads;
    moe_lds_histogram<<<blocks, kThreads, 0, stream>>>(ids, counts, routes, kExperts, kTop);
    moe_lds_pad_bounds<<<1, kExperts, 0, stream>>>(counts, s.pad_bounds, s.cursors, s.rows_token,
            s.rows_slot, s.tiles, kExperts);
    moe_lds_scatter<<<blocks, kThreads, 0, stream>>>(ids, s.pad_bounds, s.cursors, s.rows_token,
            s.rows_slot, routes, kExperts, kTop);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_qwen4_moe_lds_enabled() {
    return moe_lds_env("LLAMA_HIP_QWEN4_MOE_LDS");
}

void ggml_cuda_qwen4_moe_lds_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down,
        const int32_t * ids, const float * weights) {
    const int tokens = static_cast<int>(dst->ne[1]);
    const int routes = tokens * kTop;
    auto & pool = ctx.pool();
    const auto stream = ctx.stream();

    const int slots = routes + kExperts * 15;
    const int ntiles_max = routes / kTileTokens + kExperts + 1;

    ggml_cuda_pool_alloc<int32_t> route_data(pool, 2 * slots + 3 * kExperts + 2 + ntiles_max);
    ggml_cuda_pool_alloc<__half> x_half(pool, static_cast<size_t>(tokens) * kHidden);
    ggml_cuda_pool_alloc<__half> up_half(pool, static_cast<size_t>(routes) * kWidth);
    ggml_cuda_pool_alloc<__half> down_half(pool, static_cast<size_t>(routes) * kHidden);

    int32_t * memory = route_data.get();
    LdsScratch s;
    s.rows_token = memory;
    s.rows_slot  = s.rows_token + slots;
    int32_t * counts = s.rows_slot + slots;
    s.pad_bounds = counts + kExperts;
    s.cursors    = s.pad_bounds + kExperts + 1;
    s.tiles      = s.cursors + kExperts;
    s.slots      = slots;
    s.ntiles_max = ntiles_max;

    moe_lds_clear_tiles<<<(ntiles_max + kThreads - 1) / kThreads, kThreads, 0, stream>>>(s.tiles, ntiles_max);
    moe_lds_launch_routing(ids, routes, counts, s, stream);

    const int64_t elements = static_cast<int64_t>(tokens) * kHidden;
    moe_lds_narrow<<<(elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            static_cast<const float *>(dst->src[0]->data), x_half.get(), elements);

    const int up_rows   = static_cast<int>(up->ne[1]);
    const int down_rows = static_cast<int>(down->ne[1]);
    {
        const dim3 grid((up_rows + kPairRows - 1) / kPairRows, ntiles_max);
        moe_lds_pair_q4k<<<grid, kThreads, 0, stream>>>(gate->data, up->data, x_half.get(), s.tiles,
                s.pad_bounds, s.rows_token, s.rows_slot, up_half.get(), up_rows, kHidden);
    }
    const float * shared      = dst->src[8] ? static_cast<const float *>(dst->src[8]->data) : nullptr;
    const float * shared_gate = dst->src[9] ? static_cast<const float *>(dst->src[9]->data) : nullptr;
    float * dst_f32 = static_cast<float *>(dst->data);
    const bool fused = ggml_cuda_qwen4_moe_lds_fused_reduce();

    if (fused) {
        moe_lds_shared_init<<<(elements + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                shared, shared_gate, dst_f32, kHidden, elements);
    }
    {
        const dim3 grid((down_rows + kDownRows - 1) / kDownRows, ntiles_max);
        __half * down_out = fused ? nullptr : down_half.get();
        const int32_t * rows_tok = fused ? s.rows_token : nullptr;
        const float * wgt = fused ? weights : nullptr;
        if (down->type == GGML_TYPE_Q6_K) {
            if (fused) {
                moe_lds_down<true, true><<<grid, kDownThreads, 0, stream>>>(down->data, up_half.get(),
                        s.tiles, s.pad_bounds, s.rows_slot, s.rows_slot, down_out, down_rows, kWidth,
                        rows_tok, wgt, dst_f32);
            } else {
                moe_lds_down<true, false><<<grid, kDownThreads, 0, stream>>>(down->data, up_half.get(),
                        s.tiles, s.pad_bounds, s.rows_slot, s.rows_slot, down_out, down_rows, kWidth,
                        rows_tok, wgt, dst_f32);
            }
        } else {
            if (fused) {
                moe_lds_down<false, true><<<grid, kDownThreads, 0, stream>>>(down->data, up_half.get(),
                        s.tiles, s.pad_bounds, s.rows_slot, s.rows_slot, down_out, down_rows, kWidth,
                        rows_tok, wgt, dst_f32);
            } else {
                moe_lds_down<false, false><<<grid, kDownThreads, 0, stream>>>(down->data, up_half.get(),
                        s.tiles, s.pad_bounds, s.rows_slot, s.rows_slot, down_out, down_rows, kWidth,
                        rows_tok, wgt, dst_f32);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (!fused) {
        const dim3 rgrid(tokens, (kHidden / kReduceVec + kThreads - 1) / kThreads);
        moe_lds_reduce<<<rgrid, kThreads, 0, stream>>>(down_half.get(), weights, shared, shared_gate,
                dst_f32, kHidden, kTop);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Per-tile FP32 reference check: two tokens routed to three experts (0, 127,
// 255) over the full K extent, against a CPU reference built from the
// dequantized weights. The same assignments are re-run with their buckets
// shifted by 32 padded rows: a bucket start may not change one output bit.
void ggml_cuda_qwen4_moe_lds_check(const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * down) {
    constexpr int rows = 2;
    constexpr int n_experts_test = 3;
    constexpr int test_experts[n_experts_test] = {0, 127, 255};
    constexpr int top_test = n_experts_test;
    constexpr int shift_rows = 32;
    constexpr int slots = 2 * shift_rows + n_experts_test * 16;

    struct CheckData {
        int32_t pad_bounds[kExperts + 1];
        int32_t cursors[kExperts];
        int32_t rows_token[32 * slots / 32];
        int32_t rows_slot[32 * slots / 32];
        int32_t tiles[n_experts_test + 1];
        float weights[rows * top_test];
        float shared_gate[rows];
        alignas(16) __half x[rows * kHidden];
        __half up[rows * top_test * kWidth];
        __half down[rows * top_test * kHidden];
        float reduce_out[rows * kHidden];
        float shared[rows * kHidden];
    };

    auto host = std::make_unique<CheckData>();
    memset(host.get(), 0, sizeof(CheckData));
    for (int i = 0; i < rows * kHidden; ++i) {
        host->x[i] = __float2half(static_cast<float>((i * 13 + i / 17) % 31 - 15) / 16.0F);
        host->shared[i] = 0.25F;
    }
    for (int r = 0; r < rows; ++r) {
        host->shared_gate[r] = 0.5F;
        for (int e = 0; e < n_experts_test; ++e) {
            host->weights[r * top_test + e] = 0.2F + 0.1F * static_cast<float>(e);
        }
    }
    host->tiles[n_experts_test] = -1;
    const auto layout = [&](int shift) {
        std::fill_n(host->pad_bounds, kExperts + 1, 0);
        // Buckets sit at 0/16/32 padded rows but belong to experts 0/127/255, so
        // pad_bounds is indexed by the expert id, not by the test slot.
        for (int e = 0; e < n_experts_test; ++e) {
            host->pad_bounds[test_experts[e]]     = shift + e * 16;
            host->pad_bounds[test_experts[e] + 1] = shift + e * 16 + 16;
            host->tiles[e] = test_experts[e];
        }
        std::fill_n(host->rows_token, slots, -1);
        std::fill_n(host->rows_slot, slots, -1);
        for (int e = 0; e < n_experts_test; ++e) {
            for (int r = 0; r < rows; ++r) {
                const int at = shift + e * 16 + r;
                host->rows_token[at] = r;
                host->rows_slot[at]  = r * top_test + e;
            }
        }
    };

    CheckData * device = nullptr;
    if (hipMalloc(&device, sizeof(CheckData)) != hipSuccess) {
        (void) hipGetLastError();
        GGML_LOG_WARN("%s: could not allocate test scratch\n", __func__);
        return;
    }
    const auto stream = cudaStreamPerThread;
    const auto host_to_device = [&](CheckData * dev) {
        CUDA_CHECK(cudaMemcpyAsync(dev->pad_bounds, host->pad_bounds, sizeof(host->pad_bounds),
                cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev->rows_token, host->rows_token, sizeof(host->rows_token),
                cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev->rows_slot, host->rows_slot, sizeof(host->rows_slot),
                cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev->tiles, host->tiles, sizeof(host->tiles),
                cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev->weights, host->weights, sizeof(host->weights),
                cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev->shared_gate, host->shared_gate, sizeof(host->shared_gate),
                cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev->x, host->x, sizeof(host->x), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev->shared, host->shared, sizeof(host->shared),
                cudaMemcpyHostToDevice, stream));
    };

    const int up_rows   = static_cast<int>(up->ne[1]);
    const int down_rows = static_cast<int>(down->ne[1]);
    const auto run = [&](CheckData * dev, bool buckets_shifted) {
        layout(buckets_shifted ? shift_rows : 0);
        host_to_device(dev);
        const dim3 pgrid((up_rows + kPairRows - 1) / kPairRows, n_experts_test);
        moe_lds_pair_q4k<<<pgrid, kThreads, 0, stream>>>(gate->data, up->data, dev->x, dev->tiles,
                dev->pad_bounds, dev->rows_token, dev->rows_slot, dev->up, up_rows, kHidden);
        const dim3 dgrid((down_rows + kDownRows - 1) / kDownRows, n_experts_test);
        const bool fused = ggml_cuda_qwen4_moe_lds_fused_reduce();
        if (fused) {
            moe_lds_shared_init<<<(rows * kHidden + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                    dev->shared, dev->shared_gate, dev->reduce_out, kHidden, rows * kHidden);
        }
        __half * down_out = fused ? nullptr : dev->down;
        if (down->type == GGML_TYPE_Q6_K) {
            if (fused) {
                moe_lds_down<true, true><<<dgrid, kDownThreads, 0, stream>>>(down->data, dev->up,
                        dev->tiles, dev->pad_bounds, dev->rows_slot, dev->rows_slot, nullptr,
                        down_rows, kWidth, dev->rows_token, dev->weights, dev->reduce_out);
            } else {
                moe_lds_down<true, false><<<dgrid, kDownThreads, 0, stream>>>(down->data, dev->up,
                        dev->tiles, dev->pad_bounds, dev->rows_slot, dev->rows_slot, down_out,
                        down_rows, kWidth, nullptr, nullptr, nullptr);
            }
        } else {
            if (fused) {
                moe_lds_down<false, true><<<dgrid, kDownThreads, 0, stream>>>(down->data, dev->up,
                        dev->tiles, dev->pad_bounds, dev->rows_slot, dev->rows_slot, nullptr,
                        down_rows, kWidth, dev->rows_token, dev->weights, dev->reduce_out);
            } else {
                moe_lds_down<false, false><<<dgrid, kDownThreads, 0, stream>>>(down->data, dev->up,
                        dev->tiles, dev->pad_bounds, dev->rows_slot, dev->rows_slot, down_out,
                        down_rows, kWidth, nullptr, nullptr, nullptr);
            }
        }
        if (!fused) {
            const dim3 rgrid(rows, (kHidden / kReduceVec + kThreads - 1) / kThreads);
            moe_lds_reduce<<<rgrid, kThreads, 0, stream>>>(dev->down, dev->weights, dev->shared,
                    dev->shared_gate, dev->reduce_out, kHidden, top_test);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    struct Snapshot {
        __half up[rows * top_test * kWidth];
        __half down[rows * top_test * kHidden];
        float reduce_out[rows * kHidden];
    };
    auto snap_a = std::make_unique<Snapshot>();
    auto snap_b = std::make_unique<Snapshot>();

    run(device, false);
    CUDA_CHECK(cudaMemcpy(snap_a->up, device->up, sizeof(snap_a->up), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(snap_a->down, device->down, sizeof(snap_a->down), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(snap_a->reduce_out, device->reduce_out, sizeof(snap_a->reduce_out),
            cudaMemcpyDeviceToHost));
    run(device, true);
    CUDA_CHECK(cudaMemcpy(snap_b->up, device->up, sizeof(snap_b->up), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(snap_b->down, device->down, sizeof(snap_b->down), cudaMemcpyDeviceToHost));

    int up_mismatches = 0;
    for (int i = 0; i < rows * top_test * kWidth; ++i) {
        up_mismatches += __half_as_ushort(snap_a->up[i]) != __half_as_ushort(snap_b->up[i]);
    }
    int down_mismatches = 0;
    for (int i = 0; i < rows * top_test * kHidden; ++i) {
        down_mismatches += __half_as_ushort(snap_a->down[i]) != __half_as_ushort(snap_b->down[i]);
    }

    // FP32 reference over the dequantized experts, weights and inputs.
    struct Error {
        float max_abs = 0;
        float max_rel = 0;
        int nonfinite = 0;
        void compare(float actual, float reference) {
            if (!std::isfinite(actual) || !std::isfinite(reference)) {
                ++nonfinite;
                return;
            }
            const float diff = std::abs(actual - reference);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1e-6f, std::abs(reference)));
        }
    };
    std::vector<float> g(kHidden * kWidth), u(kHidden * kWidth);
    std::vector<float> dall(static_cast<size_t>(top_test) * kWidth * kHidden);
    std::vector<float> mid(static_cast<size_t>(rows) * top_test * kWidth);
    auto read_expert = [](const ggml_tensor * tensor, int expert, float * dest) {
        const size_t row_bytes = tensor->nb[1];
        const int k = static_cast<int>(tensor->ne[0]);
        std::vector<uint8_t> source(tensor->nb[2]);
        ggml_backend_tensor_get(tensor, source.data(), expert * tensor->nb[2], source.size());
        const auto dequantize = ggml_get_type_traits(tensor->type)->to_float;
        for (int n = 0; n < tensor->ne[1]; ++n) {
            dequantize(source.data() + n * row_bytes, dest + n * k, k);
        }
    };
    Error mid_error, out_error;
    for (int e = 0; e < n_experts_test; ++e) {
        read_expert(gate, test_experts[e], g.data());
        read_expert(up, test_experts[e], u.data());
        read_expert(down, test_experts[e], dall.data() + static_cast<size_t>(e) * kWidth * kHidden);
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < kWidth; ++n) {
                float gate_sum = 0.0f, up_sum = 0.0f;
                for (int k = 0; k < kHidden; ++k) {
                    const float input = __half2float(host->x[r * kHidden + k]);
                    gate_sum = std::fma(input, g[n * kHidden + k], gate_sum);
                    up_sum   = std::fma(input, u[n * kHidden + k], up_sum);
                }
                mid[(e * rows + r) * kWidth + n] =
                        (gate_sum / (1.0f + std::exp(-gate_sum))) * up_sum;
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < kHidden; ++k) {
            float sum = 0.0f;
            for (int e2 = 0; e2 < top_test; ++e2) {
                const float * de = dall.data() + static_cast<size_t>(e2) * kWidth * kHidden;
                float v = 0.0f;
                for (int n = 0; n < kWidth; ++n) {
                    v = std::fma(mid[(e2 * rows + r) * kWidth + n], de[k * kWidth + n], v);
                }
                sum += host->weights[r * top_test + e2] * v;
            }
            const float gs = 1.0f / (1.0f + std::exp(-host->shared_gate[r]));
            host->reduce_out[r * kHidden + k] = sum + gs * host->shared[r * kHidden + k];
        }
    }
    int bad = 0;
    int worst_e = -1, worst_r = -1, worst_n = -1;
    float worst_diff = 0.0F, worst_act = 0.0F, worst_ref = 0.0F;
    for (int e = 0; e < n_experts_test; ++e) {
        for (int r = 0; r < rows; ++r) {
            const int route = r * top_test + e;
            for (int n = 0; n < kWidth; ++n) {
                const float act = __half2float(snap_a->up[route * kWidth + n]);
                const float ref = mid[(e * rows + r) * kWidth + n];
                mid_error.compare(act, ref);
                const float diff = std::abs(act - ref);
                if (diff > 0.05F * std::max(1.0F, std::abs(ref))) {
                    ++bad;
                }
                if (diff > worst_diff) {
                    worst_diff = diff;
                    worst_e = e; worst_r = r; worst_n = n;
                    worst_act = act; worst_ref = ref;
                }
            }
        }
    }
    GGML_LOG_INFO("%s: SwiGLU outliers %d / %d, worst e%d r%d n%d act %.6g ref %.6g\n", __func__,
            bad, rows * top_test * kWidth, worst_e, worst_r, worst_n, worst_act, worst_ref);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < kHidden; ++k) {
            out_error.compare(snap_a->reduce_out[r * kHidden + k], host->reduce_out[r * kHidden + k]);
        }
    }
    GGML_LOG_INFO("%s: %s, experts 0/127/255, 2 tokens, FP32 reference: SwiGLU max abs %.6g "
            "max rel %.6g nonfinite %d; reduced max abs %.6g max rel %.6g nonfinite %d; "
            "bucket-shift mismatches up %d down %d\n", __func__, gate->name,
            mid_error.max_abs, mid_error.max_rel, mid_error.nonfinite,
            out_error.max_abs, out_error.max_rel, out_error.nonfinite,
            up_mismatches, down_mismatches);
    CUDA_CHECK(cudaFree(device));
}

#endif
