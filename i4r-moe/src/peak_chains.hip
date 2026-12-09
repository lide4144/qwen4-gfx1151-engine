// How many independent WMMA accumulator chains per wave are needed to reach the
// iu4 ceiling on gfx1151?  Same inner loop as peak.hip, N chains, 1-8.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#define HIPCHK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i wmma(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}

template <int NC>
__global__ void peak_kernel(int iters, uint32_t seed, int* sink) {
  int lane = threadIdx.x & 31;
  v2i a[2], b[NC];
  for (int t = 0; t < 2; t++) {
    a[t][0] = (int)(seed + lane * 7 + t);
    a[t][1] = (int)(seed + lane * 13 + t * 3);
  }
  for (int t = 0; t < NC; t++) {
    b[t][0] = (int)(seed + lane * 5 + t * 11);
    b[t][1] = (int)(seed + lane * 3 + t * 17);
  }
  v8i c[NC];
  for (int t = 0; t < NC; t++) c[t] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int t = 0; t < NC; t++) c[t] = wmma(a[t & 1], b[t], c[t]);
  }
  int s = 0;
  for (int t = 0; t < NC; t++)
    for (int j = 0; j < 8; j++) s += c[t][j];
  if (lane == 0 && threadIdx.x == 0) sink[0] = s;
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 200000;
  int blocks = argc > 2 ? atoi(argv[2]) : 40 * 8;
  int* sink;
  HIPCHK(hipMalloc(&sink, 4));
  hipEvent_t t0, t1;
  HIPCHK(hipEventCreate(&t0));
  HIPCHK(hipEventCreate(&t1));
  for (int nc = 1; nc <= 8; nc *= 2) {
    float best = 1e30f;
    for (int r = 0; r < 3; r++) {
      HIPCHK(hipEventRecord(t0));
      switch (nc) {
        case 1: peak_kernel<1><<<blocks, 32>>>(iters, 12345 + r, sink); break;
        case 2: peak_kernel<2><<<blocks, 32>>>(iters, 12345 + r, sink); break;
        case 4: peak_kernel<4><<<blocks, 32>>>(iters, 12345 + r, sink); break;
        case 8: peak_kernel<8><<<blocks, 32>>>(iters, 12345 + r, sink); break;
      }
      HIPCHK(hipDeviceSynchronize());
      HIPCHK(hipEventRecord(t1));
      HIPCHK(hipEventSynchronize(t1));
      float ms; HIPCHK(hipEventElapsedTime(&ms, t0, t1));
      if (ms < best) best = ms;
    }
    double w = (double)iters * nc * blocks;
    printf("chains %d: %.3f ms  %.1f TOPS  (%.2f G WMMA/s)\n", nc, best,
           w * 8192.0 / (best * 1e-3) / 1e12, w / (best * 1e-3) / 1e9);
  }
  return 0;
}
