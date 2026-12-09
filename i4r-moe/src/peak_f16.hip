#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
extern "C" __global__ void peak_f16(int iters, float seed, int* sink) {
  int lane = threadIdx.x & 31;
  h16 a[2], b[8];
  for (int t = 0; t < 2; t++) for (int j = 0; j < 16; j++) a[t][j] = (_Float16)(seed + lane + j + t);
  for (int t = 0; t < 8; t++) for (int j = 0; j < 16; j++) b[t][j] = (_Float16)(seed + lane + j + t);
  f8 c[8];
  for (int t = 0; t < 8; t++) for (int j = 0; j < 8; j++) c[t][j] = 0.f;
  for (int it = 0; it < iters; it++)
    for (int t = 0; t < 8; t++) c[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[t & 1], b[t], c[t]);
  float s = 0;
  for (int t = 0; t < 8; t++) for (int j = 0; j < 8; j++) s += c[t][j];
  if (lane == 0 && threadIdx.x == 0) sink[0] = (int)s;
}
int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 200000;
  int blocks = argc > 2 ? atoi(argv[2]) : 320;
  int* sink; hipMalloc(&sink, 4);
  peak_f16<<<blocks, 32>>>(1000, 1.f, sink); hipDeviceSynchronize();
  hipEvent_t t0, t1; hipEventCreate(&t0); hipEventCreate(&t1);
  float best = 1e30f;
  for (int r = 0; r < 5; r++) {
    hipEventRecord(t0); peak_f16<<<blocks, 32>>>(iters, 1.f + r, sink); hipEventRecord(t1);
    hipEventSynchronize(t1); float ms; hipEventElapsedTime(&ms, t0, t1);
    if (ms < best) best = ms;
  }
  printf("f16 best %.3f ms -> %.1f TOPS\n", best,
         (double)iters * 8.0 * blocks * 8192.0 / (best * 1e-3) / 1e12);
  return 0;
}
