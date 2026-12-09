// i4r-moe: raw v_wmma_i32_16x16x16_iu4 throughput ceiling on gfx1151.
// 8 independent 16x16 accumulators per wave, operands held in VGPRs, no memory
// traffic in the timed loop.  One WMMA = 16*16*16*2 = 8192 FLOP.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define HIPCHK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8i wmma(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
}

extern "C" __global__ void peak_kernel(int iters, uint32_t seed, int* sink) {
  int lane = threadIdx.x & 31;
  v2i a[2], b[8];
  for (int t = 0; t < 2; t++) {
    a[t][0] = (int)(seed + lane * 7 + t);
    a[t][1] = (int)(seed + lane * 13 + t * 3);
  }
  for (int t = 0; t < 8; t++) {
    b[t][0] = (int)(seed + lane * 5 + t * 11);
    b[t][1] = (int)(seed + lane * 3 + t * 17);
  }
  v8i c[8];
  for (int t = 0; t < 8; t++) c[t] = (v8i){0, 0, 0, 0, 0, 0, 0, 0};
  for (int it = 0; it < iters; it++) {
    c[0] = wmma(a[0], b[0], c[0]);
    c[1] = wmma(a[0], b[1], c[1]);
    c[2] = wmma(a[1], b[2], c[2]);
    c[3] = wmma(a[1], b[3], c[3]);
    c[4] = wmma(a[0], b[4], c[4]);
    c[5] = wmma(a[0], b[5], c[5]);
    c[6] = wmma(a[1], b[6], c[6]);
    c[7] = wmma(a[1], b[7], c[7]);
  }
  int s = 0;
  for (int t = 0; t < 8; t++)
    for (int j = 0; j < 8; j++) s += c[t][j];
  if (lane == 0 && threadIdx.x == 0) sink[0] = s;
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 200000;
  int blocks = argc > 2 ? atoi(argv[2]) : 40 * 8;
  int* sink;
  HIPCHK(hipMalloc(&sink, 4));
  // warmup
  peak_kernel<<<blocks, 32>>>(1000, 12345, sink);
  HIPCHK(hipDeviceSynchronize());
  hipEvent_t t0, t1;
  HIPCHK(hipEventCreate(&t0));
  HIPCHK(hipEventCreate(&t1));
  float best = 1e30f;
  for (int r = 0; r < 5; r++) {
    HIPCHK(hipEventRecord(t0));
    peak_kernel<<<blocks, 32>>>(iters, 12345 + r, sink);
    HIPCHK(hipEventRecord(t1));
    HIPCHK(hipEventSynchronize(t1));
    float ms;
    HIPCHK(hipEventElapsedTime(&ms, t0, t1));
    if (ms < best) best = ms;
    double wmma = (double)iters * 8.0 * blocks;
    double flop = wmma * 8192.0;
    printf("run %d: %.3f ms  %.1f TOPS  (%.2f G WMMA/s)\n", r, ms,
           flop / (ms * 1e-3) / 1e12, wmma / (ms * 1e-3) / 1e9);
  }
  printf("iu4 best %.3f ms -> %.1f TOPS\n", best,
         (double)iters * 8.0 * blocks * 8192.0 / (best * 1e-3) / 1e12);
#if 0
  float bestf = 1e30f;
  for (int r = 0; r < 3; r++) {
    HIPCHK(hipEventRecord(t0));
    peak_f16<<<blocks, 32>>>(iters, 12345 + r, sink);
    HIPCHK(hipEventRecord(t1));
    HIPCHK(hipEventSynchronize(t1));
    float ms;
    HIPCHK(hipEventElapsedTime(&ms, t0, t1));
    if (ms < bestf) bestf = ms;
  }
  printf("f16 best %.3f ms -> %.1f TOPS\n", bestf,
         (double)iters * 8.0 * blocks * 8192.0 / (bestf * 1e-3) / 1e12);
#endif
  return 0;
}
