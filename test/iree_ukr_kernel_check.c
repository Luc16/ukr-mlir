// Correctness check of the generated ukr kernels committed in the IREE fork
// (external/iree/.../arch/<arch>/ukr/ukr_<isa>_<M0>x<N0>_b{0,1}.ll), outside
// IREE. Built and run by scripts/iree_ukr_kernel_check.sh, which defines
// UKR_ISA and UKR_SHAPES (an X-macro list of X(M0, N0)).
//
// Each kernel computes one M0 x N0 output tile from packed panels:
//   lhs[k * M0 + m], rhs[k * N0 + n], out[m * N0 + n] (row-major tile)
// b0 overwrites the tile (beta = 0), b1 accumulates into it (beta = 1).
// Checked against a double-precision reference for several K, including K = 1,
// odd K and K that is not a multiple of the unroll factor.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef UKR_SHAPES
#error "define UKR_SHAPES, e.g. -DUKR_SHAPES='X(1,8) X(2,8)'"
#endif

#define CAT5(a, b, c, d, e) a##b##c##d##e
#define KERNEL(ISA, M0, N0, B) CAT5(ukr_, ISA, _, M0##x##N0, _b##B##_tile)

typedef void (*tile_fn)(void*, const void*, const void*, long);

#define X(M0, N0)                                                \
  void KERNEL(UKR_ISA, M0, N0, 0)(void*, const void*, const void*, long); \
  void KERNEL(UKR_ISA, M0, N0, 1)(void*, const void*, const void*, long);
UKR_SHAPES
#undef X

static float frand(void) { return (float)rand() / (float)RAND_MAX - 0.5f; }

static int check(const char* name, tile_fn f, int M0, int N0, long K,
                 int beta) {
  float* lhs = malloc(sizeof(float) * K * M0);
  float* rhs = malloc(sizeof(float) * K * N0);
  float* out = malloc(sizeof(float) * M0 * N0);
  double* ref = malloc(sizeof(double) * M0 * N0);
  for (long i = 0; i < K * M0; i++) lhs[i] = frand();
  for (long i = 0; i < K * N0; i++) rhs[i] = frand();
  for (int i = 0; i < M0 * N0; i++) {
    // With beta = 0 the initial contents must be ignored, so poison them.
    out[i] = beta ? frand() : NAN;
    ref[i] = beta ? out[i] : 0.0;
  }
  for (int m = 0; m < M0; m++)
    for (int n = 0; n < N0; n++)
      for (long k = 0; k < K; k++)
        ref[m * N0 + n] += (double)lhs[k * M0 + m] * rhs[k * N0 + n];
  f(out, lhs, rhs, K);
  double err = 0;
  for (int i = 0; i < M0 * N0; i++) {
    double e = fabs(out[i] - ref[i]);
    err = (e > err || isnan(e)) ? e : err;
  }
  int ok = !isnan(err) && err < 1e-3;
  if (!ok) printf("WRONG %s K=%ld max abs err %g\n", name, K, err);
  free(lhs);
  free(rhs);
  free(out);
  free(ref);
  return ok;
}

int main(void) {
  const long ks[] = {1, 2, 3, 7, 8, 9, 16, 33, 64, 257, 1024};
  const int nk = sizeof(ks) / sizeof(ks[0]);
  int total = 0, bad = 0;
#define STR2(x) #x
#define STR(x) STR2(x)
#define X(M0, N0)                                                             \
  for (int i = 0; i < nk; i++) {                                              \
    bad += !check(STR(UKR_ISA) "_" #M0 "x" #N0 "_b0",                         \
                  KERNEL(UKR_ISA, M0, N0, 0), M0, N0, ks[i], 0);              \
    bad += !check(STR(UKR_ISA) "_" #M0 "x" #N0 "_b1",                         \
                  KERNEL(UKR_ISA, M0, N0, 1), M0, N0, ks[i], 1);              \
    total += 2;                                                               \
  }
  UKR_SHAPES
#undef X
  printf("%s: %d/%d kernel checks ok\n", STR(UKR_ISA), total - bad, total);
  return bad != 0;
}
