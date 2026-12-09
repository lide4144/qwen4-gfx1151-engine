// i4r-moe: empirical probe of the gfx11 (wave32) v_wmma_i32_16x16x16_iu4 operand
// and accumulator fragment layout.  We do NOT trust any published layout: the
// host builds A/B operand dwords under an explicit index convention, the kernel
// runs exactly one WMMA, and main() reconstructs the (row,col) -> (lane,reg) map
// from basis probes.  Output of the probe is a header with the discovered map
// which the real kernels consume.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>

#define HIPCHK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

// One WMMA.  A/B are 2 dwords per lane (16 signed nibbles), C is 8 int32/lane.
extern "C" __global__ void probe_wmma(const uint32_t* __restrict__ A,
                                      const uint32_t* __restrict__ B,
                                      int* __restrict__ out) {
  int lane = threadIdx.x & 31;
  v2i a, b;
  a[0] = (int)A[lane * 2 + 0];
  a[1] = (int)A[lane * 2 + 1];
  b[0] = (int)B[lane * 2 + 0];
  b[1] = (int)B[lane * 2 + 1];
  v8i c = {0, 0, 0, 0, 0, 0, 0, 0};
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
  for (int j = 0; j < 8; j++) out[lane * 8 + j] = c[j];
}

// Pack 16 signed nibbles (values in -8..7) into 2 dwords.  Slot s (0..7) of
// dword 0 is nibble s, slot s of dword 1 is nibble 8+s.
static void pack16(const int v[16], uint32_t out[2]) {
  uint32_t lo = 0, hi = 0;
  for (int s = 0; s < 8; s++) {
    lo |= (uint32_t)(v[s] & 0xf) << (4 * s);
    hi |= (uint32_t)(v[8 + s] & 0xf) << (4 * s);
  }
  out[0] = lo; out[1] = hi;
}

struct Dev {
  uint32_t *A, *B; int* out;
  Dev() {
    HIPCHK(hipMalloc(&A, 32 * 2 * 4));
    HIPCHK(hipMalloc(&B, 32 * 2 * 4));
    HIPCHK(hipMalloc(&out, 32 * 8 * 4));
  }
  // run one wmma: Aop[lane] = 16 nibbles, Bop[lane] = 16 nibbles
  void run(const std::vector<uint32_t>& Aop, const std::vector<uint32_t>& Bop,
           std::vector<int>& outc) {
    HIPCHK(hipMemcpy(A, Aop.data(), 32 * 2 * 4, hipMemcpyHostToDevice));
    HIPCHK(hipMemcpy(B, Bop.data(), 32 * 2 * 4, hipMemcpyHostToDevice));
    probe_wmma<<<1, 32>>>(A, B, out);
    HIPCHK(hipDeviceSynchronize());
    outc.resize(32 * 8);
    HIPCHK(hipMemcpy(outc.data(), out, 32 * 8 * 4, hipMemcpyDeviceToHost));
  }
};

int main(int argc, char** argv) {
  const char* hdr = (argc > 1) ? argv[1] : "wmma_layout.h";
  Dev d;
  // lane l holds "row" l%16 under our hypothesis; lanes 16..31 duplicate.
  auto mklane = [](auto fn, std::vector<uint32_t>& v) {
    v.assign(32 * 2, 0);
    for (int l = 0; l < 32; l++) {
      int nib[16];
      for (int s = 0; s < 16; s++) nib[s] = fn(l, s);
      pack16(nib, &v[l * 2]);
    }
  };

  std::vector<uint32_t> Aop, Bop;
  std::vector<int> o;
  int map_row[32][8];   // C row index held at (lane,reg), -1 unknown
  int map_col[32][8];
  for (int l = 0; l < 32; l++) for (int j = 0; j < 8; j++) { map_row[l][j] = map_col[l][j] = -1; }

  // --- probe A: A row r has value (r-8) in slot 0 (k=0), B col c has 1 in slot 0.
  // Then C[r][c] = (r-8) for all c -> every (lane,reg) reveals its row.
  mklane([](int l, int s) { return s == 0 ? (l % 16) - 8 : 0; }, Aop);
  mklane([](int l, int s) { return s == 0 ? 1 : 0; }, Bop);
  d.run(Aop, Bop, o);
  bool row_ok = true;
  for (int l = 0; l < 32; l++)
    for (int j = 0; j < 8; j++) {
      int v = o[l * 8 + j];
      map_row[l][j] = v + 8;
      if (v < -8 || v > 7) row_ok = false;
    }
  printf("row probe: lane0 = %d %d %d %d %d %d %d %d\n", o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
  printf("row probe: lane16= %d %d %d %d %d %d %d %d\n", o[128], o[129], o[130], o[131], o[132], o[133], o[134], o[135]);
  printf("row probe: lane1 = %d %d %d %d %d %d %d %d\n", o[8], o[9], o[10], o[11], o[12], o[13], o[14], o[15]);

  // --- probe B: A row r has 1 in slot 0, B col c has (c-8) in slot 0 -> C = (c-8)
  mklane([](int l, int s) { return s == 0 ? 1 : 0; }, Aop);
  mklane([](int l, int s) { return s == 0 ? (l % 16) - 8 : 0; }, Bop);
  d.run(Aop, Bop, o);
  bool col_ok = true;
  for (int l = 0; l < 32; l++)
    for (int j = 0; j < 8; j++) {
      int v = o[l * 8 + j];
      map_col[l][j] = v + 8;
      if (v < -8 || v > 7) col_ok = false;
    }
  printf("col probe: lane0 = %d %d %d %d %d %d %d %d\n", o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
  printf("col probe: lane16= %d %d %d %d %d %d %d %d\n", o[128], o[129], o[130], o[131], o[132], o[133], o[134], o[135]);
  printf("col probe: lane1 = %d %d %d %d %d %d %d %d\n", o[8], o[9], o[10], o[11], o[12], o[13], o[14], o[15]);

  // --- probe K order: A one-hot in *my* slot p, B one-hot in my slot q.
  // C[0][0] == 1 iff the hardware slot of A-slot p equals that of B-slot q.
  int perm[16];
  for (int p = 0; p < 16; p++) perm[p] = -1;
  for (int p = 0; p < 16; p++) {
    for (int q = 0; q < 16; q++) {
      mklane([p](int l, int s) { (void)l; return s == p ? 1 : 0; }, Aop);
      mklane([q](int l, int s) { (void)l; return s == q ? 1 : 0; }, Bop);
      d.run(Aop, Bop, o);
      int hit = -999;
      for (int l = 0; l < 32; l++)
        for (int j = 0; j < 8; j++)
          if (map_row[l][j] == 0 && map_col[l][j] == 0) hit = o[l * 8 + j];
      if (hit == 1) perm[p] = q;
    }
  }
  printf("A-slot -> matching B-slot: ");
  for (int p = 0; p < 16; p++) printf("%d->%d ", p, perm[p]);
  printf("\n");
  bool perm_ok = true;
  for (int p = 0; p < 16; p++) if (perm[p] < 0) perm_ok = false;

  // --- full random verification: A[r][s] and B[c][s] filled per slot s; the
  // reference sums over *A slot* index mapped through perm.
  auto rnd = [](uint32_t& st) { st = st * 1664525u + 1013904223u; return (int)((st >> 16) % 16) - 8; };
  uint32_t st = 12345;
  int Ar[16][16], Br[16][16];
  for (int r = 0; r < 16; r++) for (int s = 0; s < 16; s++) Ar[r][s] = rnd(st);
  for (int c = 0; c < 16; c++) for (int s = 0; s < 16; s++) Br[c][s] = rnd(st);
  mklane([&](int l, int s) { return Ar[l % 16][s]; }, Aop);
  mklane([&](int l, int s) { return Br[l % 16][s]; }, Bop);
  d.run(Aop, Bop, o);
  long maxerr = 0;
  for (int r = 0; r < 16; r++)
    for (int c = 0; c < 16; c++) {
      long acc = 0;
      for (int s = 0; s < 16; s++) {
        int bs = (perm_ok ? perm[s] : s);
        acc += (long)Ar[r][s] * Br[c][bs];
      }
      int got = -999999;
      for (int l = 0; l < 32; l++)
        for (int j = 0; j < 8; j++)
          if (map_row[l][j] == r && map_col[l][j] == c) got = o[l * 8 + j];
      maxerr = std::max(maxerr, std::labs((long)got - acc));
    }
  printf("random verification max |err| = %ld (ints)\n", maxerr);

  bool complete = true;
  for (int r = 0; r < 16; r++)
    for (int c = 0; c < 16; c++) {
      int n = 0;
      for (int l = 0; l < 32; l++) for (int j = 0; j < 8; j++) n += (map_row[l][j] == r && map_col[l][j] == c);
      if (n != 1) complete = false;
    }
  printf("layout: rows %s cols %s kperm %s bijection %s\n",
         row_ok ? "ok" : "BAD", col_ok ? "ok" : "BAD", perm_ok ? "ok" : "BAD",
         complete ? "ok" : "BAD");

  if (!(row_ok && col_ok && perm_ok && complete && maxerr == 0)) {
    printf("PROBE FAILED\n");
    return 2;
  }
  FILE* f = fopen(hdr, "w");
  if (!f) { printf("cannot write %s\n", hdr); return 1; }
  fprintf(f, "// generated by wmma_probe.hip -- do not edit\n#pragma once\n");
  fprintf(f, "// C element (r,c) at lane/reg:\n");
  fprintf(f, "static const signed char WMMA_C_ROW[32][8] = {\n");
  for (int l = 0; l < 32; l++) {
    fprintf(f, "  {");
    for (int j = 0; j < 8; j++) fprintf(f, "%d%s", map_row[l][j], j == 7 ? "" : ",");
    fprintf(f, "}%s\n", l == 31 ? "" : ",");
  }
  fprintf(f, "};\nstatic const signed char WMMA_C_COL[32][8] = {\n");
  for (int l = 0; l < 32; l++) {
    fprintf(f, "  {");
    for (int j = 0; j < 8; j++) fprintf(f, "%d%s", map_col[l][j], j == 7 ? "" : ",");
    fprintf(f, "}%s\n", l == 31 ? "" : ",");
  }
  fprintf(f, "};\n");
  fprintf(f, "static const signed char WMMA_A2B_SLOT[16] = {");
  for (int p = 0; p < 16; p++) fprintf(f, "%d%s", perm[p], p == 15 ? "" : ",");
  fprintf(f, "};\n");
  fclose(f);
  printf("wrote %s\n", hdr);
  return 0;
}
