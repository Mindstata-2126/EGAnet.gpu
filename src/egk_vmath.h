/* SIMD exp() and log() bitwise equal to glibc's (2.28 and later) FMA variants.
 *
 * glibc selects its exp/log implementation at run time (ifunc): on x86-64
 * CPUs with FMA and AVX2 the variants compiled with -mfma -mavx2 run, and
 * GCC contracts their expressions into fused multiply-adds.  The functions
 * below perform the same IEEE operations in the same order lane by lane
 * (sequence read from GCC's GIMPLE of e_exp.c / e_log.c built that way and
 * verified against libm on 10^8 arguments, ctest/vlog), so every lane equals
 * the scalar libm result.  Lanes outside the main path (|x| < 2^-54 or
 * |x| >= 512 for exp; x near 1, subnormal, zero, negative, inf, nan for log)
 * are recomputed with the scalar libm call.
 *
 * Whether the running libm really is that variant is checked once at load
 * time (egk_vmath_selftest); otherwise the SIMD paths are not used.
 *
 * The file must be compiled with -ffp-contract=off: the explicit fmadd
 * intrinsics are the only fused operations.
 */
#ifndef EGK_VMATH_H
#define EGK_VMATH_H
#include <math.h>
#include <stdint.h>
#include <immintrin.h>
#include "egk_vmath_data.h"

#define EGK_T512 __attribute__((target("avx512f,avx512dq,fma,avx2")))
#define EGK_T256 __attribute__((target("avx2,fma")))

/* ---- AVX-512, 8 lanes ---------------------------------------------------- */
EGK_T512 static inline __m512d egk_exp8(__m512d x) {
  const __m512i ab = _mm512_and_si512(_mm512_srli_epi64(_mm512_castpd_si512(x), 52), _mm512_set1_epi64(0x7ff));
  /* abstop - top12(2^-54) >= top12(512) - top12(2^-54) (unsigned) -> scalar */
  const __mmask8 bad = _mm512_cmpge_epu64_mask(_mm512_sub_epi64(ab, _mm512_set1_epi64(0x3c9)),
                                               _mm512_set1_epi64(0x408 - 0x3c9));
  const __m512d sh = _mm512_set1_pd(egk_exp_shift);
  __m512d kd = _mm512_fmadd_pd(x, _mm512_set1_pd(egk_exp_invln2N), sh);
  const __m512i ki = _mm512_castpd_si512(kd);
  kd = _mm512_sub_pd(kd, sh);
  __m512d r = _mm512_fmadd_pd(kd, _mm512_set1_pd(egk_exp_negln2hiN), x);
  r = _mm512_fmadd_pd(kd, _mm512_set1_pd(egk_exp_negln2loN), r);
  const __m512i idx = _mm512_slli_epi64(_mm512_and_si512(ki, _mm512_set1_epi64(127)), 1);
  const __m512i top = _mm512_slli_epi64(ki, 45);
  const __m512d tail = _mm512_castsi512_pd(_mm512_i64gather_epi64(idx, (const void *) egk_exp_tab, 8));
  const __m512i sb = _mm512_add_epi64(
      _mm512_i64gather_epi64(_mm512_add_epi64(idx, _mm512_set1_epi64(1)), (const void *) egk_exp_tab, 8), top);
  const __m512d p1 = _mm512_fmadd_pd(r, _mm512_set1_pd(egk_exp_C3), _mm512_set1_pd(egk_exp_C2));
  const __m512d t = _mm512_add_pd(tail, r);
  const __m512d r2 = _mm512_mul_pd(r, r);
  const __m512d p2 = _mm512_fmadd_pd(r, _mm512_set1_pd(egk_exp_C5), _mm512_set1_pd(egk_exp_C4));
  const __m512d a = _mm512_fmadd_pd(p1, r2, t);
  const __m512d r4 = _mm512_mul_pd(r2, r2);
  const __m512d tmp = _mm512_fmadd_pd(r4, p2, a);
  const __m512d sc = _mm512_castsi512_pd(sb);
  __m512d y = _mm512_fmadd_pd(sc, tmp, sc);
  if (bad) {
    double xs[8], ys[8];
    _mm512_storeu_pd(xs, x);
    _mm512_storeu_pd(ys, y);
    for (int l = 0; l < 8; l++) if ((bad >> l) & 1) ys[l] = exp(xs[l]);
    y = _mm512_loadu_pd(ys);
  }
  return y;
}

EGK_T512 static inline __m512d egk_log8(__m512d x) {
  const __m512i ix = _mm512_castpd_si512(x);
  const __m512i top = _mm512_srli_epi64(ix, 48);
  /* near 1: ix - LO < HI - LO; special: top - 0x0010 >= 0x7ff0 - 0x0010 */
  const uint64_t LO = 0x3fee000000000000ULL, HI = 0x3ff1090000000000ULL;
  const __mmask8 near1 = _mm512_cmplt_epu64_mask(_mm512_sub_epi64(ix, _mm512_set1_epi64((long long) LO)),
                                                 _mm512_set1_epi64((long long) (HI - LO)));
  const __mmask8 spec = _mm512_cmpge_epu64_mask(_mm512_sub_epi64(top, _mm512_set1_epi64(0x0010)),
                                                _mm512_set1_epi64(0x7ff0 - 0x0010));
  const __mmask8 bad = near1 | spec;
  const __m512i tmp = _mm512_sub_epi64(ix, _mm512_set1_epi64(0x3fe6000000000000LL));
  const __m512i i = _mm512_and_si512(_mm512_srli_epi64(tmp, 45), _mm512_set1_epi64(127));
  const __m512i k = _mm512_srai_epi64(tmp, 52);
  const __m512i iz = _mm512_sub_epi64(ix, _mm512_and_si512(tmp, _mm512_set1_epi64((long long) (0xfffULL << 52))));
  const __m512i i2 = _mm512_slli_epi64(i, 1);
  const __m512d invc = _mm512_i64gather_pd(i2, egk_log_tab, 8);
  const __m512d logc = _mm512_i64gather_pd(_mm512_add_epi64(i2, _mm512_set1_epi64(1)), egk_log_tab, 8);
  const __m512d z = _mm512_castsi512_pd(iz);
  const __m512d r = _mm512_fmadd_pd(invc, z, _mm512_set1_pd(-1.0));
  const __m512d kd = _mm512_cvtepi64_pd(k);
  const __m512d w = _mm512_fmadd_pd(_mm512_set1_pd(egk_log_ln2hi), kd, logc);
  const __m512d hi = _mm512_add_pd(r, w);
  const __m512d lo = _mm512_fmadd_pd(_mm512_set1_pd(egk_log_ln2lo), kd, _mm512_add_pd(_mm512_sub_pd(w, hi), r));
  const __m512d r2 = _mm512_mul_pd(r, r);
  const __m512d s64 = _mm512_fmadd_pd(_mm512_set1_pd(egk_log_A[0]), r2, lo);
  const __m512d s65 = _mm512_mul_pd(r, r2);
  const __m512d s69 = _mm512_fmadd_pd(_mm512_set1_pd(egk_log_A[2]), r, _mm512_set1_pd(egk_log_A[1]));
  const __m512d s73 = _mm512_fmadd_pd(_mm512_set1_pd(egk_log_A[4]), r, _mm512_set1_pd(egk_log_A[3]));
  const __m512d s75 = _mm512_fmadd_pd(s73, r2, s69);
  const __m512d s77 = _mm512_fmadd_pd(s65, s75, s64);
  __m512d y = _mm512_add_pd(s77, hi);
  if (bad) {
    double xs[8], ys[8];
    _mm512_storeu_pd(xs, x);
    _mm512_storeu_pd(ys, y);
    for (int l = 0; l < 8; l++) if ((bad >> l) & 1) ys[l] = log(xs[l]);
    y = _mm512_loadu_pd(ys);
  }
  return y;
}

/* ---- AVX2, 4 lanes (same operations) -------------------------------------- */
EGK_T256 static inline __m256d egk_exp4(__m256d x) {
  double xs[4], ys[4];
  const __m256i ab = _mm256_and_si256(_mm256_srli_epi64(_mm256_castpd_si256(x), 52), _mm256_set1_epi64x(0x7ff));
  const __m256d sh = _mm256_set1_pd(egk_exp_shift);
  __m256d kd = _mm256_fmadd_pd(x, _mm256_set1_pd(egk_exp_invln2N), sh);
  const __m256i ki = _mm256_castpd_si256(kd);
  kd = _mm256_sub_pd(kd, sh);
  __m256d r = _mm256_fmadd_pd(kd, _mm256_set1_pd(egk_exp_negln2hiN), x);
  r = _mm256_fmadd_pd(kd, _mm256_set1_pd(egk_exp_negln2loN), r);
  const __m256i idx = _mm256_slli_epi64(_mm256_and_si256(ki, _mm256_set1_epi64x(127)), 1);
  const __m256i top = _mm256_slli_epi64(ki, 45);
  const __m256d tail = _mm256_castsi256_pd(_mm256_i64gather_epi64((const long long *) egk_exp_tab, idx, 8));
  const __m256i sb = _mm256_add_epi64(
      _mm256_i64gather_epi64((const long long *) egk_exp_tab, _mm256_add_epi64(idx, _mm256_set1_epi64x(1)), 8), top);
  const __m256d p1 = _mm256_fmadd_pd(r, _mm256_set1_pd(egk_exp_C3), _mm256_set1_pd(egk_exp_C2));
  const __m256d t = _mm256_add_pd(tail, r);
  const __m256d r2 = _mm256_mul_pd(r, r);
  const __m256d p2 = _mm256_fmadd_pd(r, _mm256_set1_pd(egk_exp_C5), _mm256_set1_pd(egk_exp_C4));
  const __m256d a = _mm256_fmadd_pd(p1, r2, t);
  const __m256d r4 = _mm256_mul_pd(r2, r2);
  const __m256d tmp = _mm256_fmadd_pd(r4, p2, a);
  const __m256d sc = _mm256_castsi256_pd(sb);
  __m256d y = _mm256_fmadd_pd(sc, tmp, sc);
  /* unsigned compare abstop - 0x3c9 >= 0x3f: done on the stored lanes */
  uint64_t abv[4];
  _mm256_storeu_si256((__m256i *) abv, ab);
  int any = 0;
  for (int l = 0; l < 4; l++) any |= (abv[l] - 0x3c9) >= (uint64_t) (0x408 - 0x3c9);
  if (any) {
    _mm256_storeu_pd(xs, x);
    _mm256_storeu_pd(ys, y);
    for (int l = 0; l < 4; l++) if ((abv[l] - 0x3c9) >= (uint64_t) (0x408 - 0x3c9)) ys[l] = exp(xs[l]);
    y = _mm256_loadu_pd(ys);
  }
  return y;
}

EGK_T256 static inline __m256d egk_log4(__m256d x) {
  const __m256i ix = _mm256_castpd_si256(x);
  const __m256i tmp = _mm256_sub_epi64(ix, _mm256_set1_epi64x(0x3fe6000000000000LL));
  const __m256i i = _mm256_and_si256(_mm256_srli_epi64(tmp, 45), _mm256_set1_epi64x(127));
  const __m256i iz = _mm256_sub_epi64(ix, _mm256_and_si256(tmp, _mm256_set1_epi64x((long long) (0xfffULL << 52))));
  const __m256i i2 = _mm256_slli_epi64(i, 1);
  const __m256d invc = _mm256_i64gather_pd(egk_log_tab, i2, 8);
  const __m256d logc = _mm256_i64gather_pd(egk_log_tab, _mm256_add_epi64(i2, _mm256_set1_epi64x(1)), 8);
  /* k = (int64) tmp >> 52 and its conversion to double: no AVX2 instruction, per lane */
  int64_t tv[4];
  _mm256_storeu_si256((__m256i *) tv, tmp);
  const __m256d kd = _mm256_set_pd((double) (tv[3] >> 52), (double) (tv[2] >> 52), (double) (tv[1] >> 52),
                                   (double) (tv[0] >> 52));
  const __m256d z = _mm256_castsi256_pd(iz);
  const __m256d r = _mm256_fmadd_pd(invc, z, _mm256_set1_pd(-1.0));
  const __m256d w = _mm256_fmadd_pd(_mm256_set1_pd(egk_log_ln2hi), kd, logc);
  const __m256d hi = _mm256_add_pd(r, w);
  const __m256d lo = _mm256_fmadd_pd(_mm256_set1_pd(egk_log_ln2lo), kd, _mm256_add_pd(_mm256_sub_pd(w, hi), r));
  const __m256d r2 = _mm256_mul_pd(r, r);
  const __m256d s64 = _mm256_fmadd_pd(_mm256_set1_pd(egk_log_A[0]), r2, lo);
  const __m256d s65 = _mm256_mul_pd(r, r2);
  const __m256d s69 = _mm256_fmadd_pd(_mm256_set1_pd(egk_log_A[2]), r, _mm256_set1_pd(egk_log_A[1]));
  const __m256d s73 = _mm256_fmadd_pd(_mm256_set1_pd(egk_log_A[4]), r, _mm256_set1_pd(egk_log_A[3]));
  const __m256d s75 = _mm256_fmadd_pd(s73, r2, s69);
  const __m256d s77 = _mm256_fmadd_pd(s65, s75, s64);
  __m256d y = _mm256_add_pd(s77, hi);
  uint64_t xv[4];
  _mm256_storeu_si256((__m256i *) xv, ix);
  int any = 0;
  for (int l = 0; l < 4; l++) {
    uint64_t t16 = xv[l] >> 48;
    any |= (xv[l] - 0x3fee000000000000ULL < 0x3ff1090000000000ULL - 0x3fee000000000000ULL) ||
           (t16 - 0x0010 >= 0x7ff0 - 0x0010);
  }
  if (any) {
    double xs[4], ys[4];
    _mm256_storeu_pd(xs, x);
    _mm256_storeu_pd(ys, y);
    for (int l = 0; l < 4; l++) {
      uint64_t t16 = xv[l] >> 48;
      if ((xv[l] - 0x3fee000000000000ULL < 0x3ff1090000000000ULL - 0x3fee000000000000ULL) ||
          (t16 - 0x0010 >= 0x7ff0 - 0x0010)) ys[l] = log(xs[l]);
    }
    y = _mm256_loadu_pd(ys);
  }
  return y;
}
#endif
