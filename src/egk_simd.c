/* SIMD polychoric engine for the CPU (AVX-512 / AVX2), bitwise equal to the
 * scalar kernel of inst/kernels/egakernels.h.
 *
 * Every pair keeps its own scalar Brent search (egk_brent's arithmetic,
 * written as a resumable state machine).  K pairs are in flight at a time;
 * whenever all of them have requested a likelihood value, the bivariate
 * normal CDFs of all their non-trivial lattice corners are evaluated together,
 * 8 (AVX-512) or 4 (AVX2) corners per vector, each lane with its own rho,
 * followed by the logarithms of all cell probabilities.  A pair whose search
 * has finished is replaced at once by the next pair ("lane refill"), so the
 * lanes do not wait for the slowest search.  Each lane performs exactly the
 * IEEE operations of the scalar Drezner-Wesolowsky code in the same order
 * (no fused multiply-adds: this file is compiled with -ffp-contract=off), and
 * exp/log are glibc's FMA variants operation for operation (egk_vmath.h), so
 * every correlation is bitwise identical to the scalar path.
 *
 * Copyright (C) 2026 Mindstrata Group. License: AGPL (>= 3).
 */
#ifndef EGK_NO_R
#include <R.h>
#include <Rinternals.h>
#else
#include <stdio.h>
#endif
#include <string.h>
#include <stdlib.h>
#include "egk_simd.h"

/* The SIMD path needs x86-64, GCC/clang target attributes and glibc's libm
 * (whose exp/log it reproduces); elsewhere only the scalar kernel runs. */
#if defined(__x86_64__) && defined(__GNUC__) && defined(__GLIBC__)
#define EGK_HAVE_SIMD 1
#include <gnu/libc-version.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../inst/kernels/egakernels.h"
#include "egk_vmath.h"

/* ------------------------------------------------------------------------- */
/* Instruction set selection                                                  */
/* ------------------------------------------------------------------------- */
static int egk_isa_hw = -1;   /* best ISA the CPU and libm support */
static int egk_isa_use = -1;  /* ISA in use (option EGA.optimization.simd) */
static int egk_isa_cap = 2;   /* cap from the option, also for the glasso helpers */

EGK_T512 static int st512(void) {
  /* vector exp/log against libm on arguments covering all branches */
  uint64_t s = 0x2545F4914F6CDD1DULL;
  for (int it = 0; it < 4096; it++) {
    double x[8], y[8], z[8], ly[8];
    for (int l = 0; l < 8; l++) {
      s ^= s << 13; s ^= s >> 7; s ^= s << 17;
      double u = (s >> 11) * 0x1.0p-53;
      switch ((it * 8 + l) % 4) {
        case 0: x[l] = -40 * u; break;
        case 1: x[l] = -745 * u + 5; break;
        case 2: x[l] = (u - 0.5) * 1e-3; break;
        default: x[l] = -3 * u; break;
      }
      z[l] = u + 1e-300;
    }
    _mm512_storeu_pd(y, egk_exp8(_mm512_loadu_pd(x)));
    _mm512_storeu_pd(ly, egk_log8(_mm512_loadu_pd(z)));
    for (int l = 0; l < 8; l++) {
      double e = exp(x[l]), g = log(z[l]);
      if (memcmp(&e, &y[l], 8) || memcmp(&g, &ly[l], 8)) return 0;
    }
  }
  return 1;
}

EGK_T256 static int st256(void) {
  uint64_t s = 0x2545F4914F6CDD1DULL;
  for (int it = 0; it < 8192; it++) {
    double x[4], y[4], z[4], ly[4];
    for (int l = 0; l < 4; l++) {
      s ^= s << 13; s ^= s >> 7; s ^= s << 17;
      double u = (s >> 11) * 0x1.0p-53;
      switch ((it * 4 + l) % 4) {
        case 0: x[l] = -40 * u; break;
        case 1: x[l] = -745 * u + 5; break;
        case 2: x[l] = (u - 0.5) * 1e-3; break;
        default: x[l] = -3 * u; break;
      }
      z[l] = u + 1e-300;
    }
    _mm256_storeu_pd(y, egk_exp4(_mm256_loadu_pd(x)));
    _mm256_storeu_pd(ly, egk_log4(_mm256_loadu_pd(z)));
    for (int l = 0; l < 4; l++) {
      double e = exp(x[l]), g = log(z[l]);
      if (memcmp(&e, &y[l], 8) || memcmp(&g, &ly[l], 8)) return 0;
    }
  }
  return 1;
}

/* 2 = AVX-512, 1 = AVX2, 0 = scalar.  The vector exp/log reproduce glibc's
 * FMA variants (glibc >= 2.28), so they are used only when the CPU has FMA
 * (then glibc runs those variants) and a self-test against libm passes. */
int egk_simd_hw(void) {
  if (egk_isa_hw >= 0) return egk_isa_hw;
  int isa = 0;
  int maj = 0, min = 0;
  if (sscanf(gnu_get_libc_version(), "%d.%d", &maj, &min) == 2 && (maj > 2 || (maj == 2 && min >= 28))) {
    __builtin_cpu_init();
    int fma = __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx2");
    if (fma && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && st512()) isa = 2;
    else if (fma && st256()) isa = 1;
  }
  egk_isa_hw = isa;
  return isa;
}

int egk_simd_isa(void) {
  if (egk_isa_use < 0) egk_isa_use = egk_simd_hw();
  return egk_isa_use;
}

void egk_simd_force(int w) { int hw = egk_simd_hw(); egk_isa_use = w < hw ? w : hw; egk_isa_cap = w; }

#ifndef EGK_NO_R
/* .Call: set (want >= 0, capped at what the hardware supports) and report the ISA */
SEXP egk_simd_set(SEXP want) {
  int w = Rf_asInteger(want), hw = egk_simd_hw();
  if (w != NA_INTEGER && w >= 0) { egk_isa_use = w < hw ? w : hw; egk_isa_cap = w; }
  SEXP out = PROTECT(Rf_allocVector(INTSXP, 2));
  INTEGER(out)[0] = egk_simd_isa();
  INTEGER(out)[1] = hw;
  UNPROTECT(1);
  return out;
}
#endif

/* ------------------------------------------------------------------------- */
/* Brent's minimisation as a state machine (egk_brent, step by step)          */
/* ------------------------------------------------------------------------- */
typedef struct {
  double a, b, x, w, v, fx, fw, fv, d, e, u, tol;
  int iter, max_iter, phase; /* phase 0: waiting for f(x0); 1: waiting for f(u) */
} egk_brent_sm;

static void bsm_init(egk_brent_sm *s, double tol, int max_iter) {
  s->a = -1.0; s->b = 1.0;
  double c = s->a + (s->b - s->a) / 2.0;
  s->x = c; s->w = c; s->v = c;
  s->u = c;  /* first request: f(x) */
  s->tol = tol; s->max_iter = max_iter;
  s->phase = 0;
}

/* Feed the requested function value; returns 1 if a new value is requested
 * (at s->u), 0 if the search has finished (result s->x). */
static int bsm_feed(egk_brent_sm *s, double f) {
  const double ZEPS = 1e-10;
  if (s->phase == 0) {
    s->fx = f; s->fw = f; s->fv = f;
    s->d = 0.0; s->e = 0.0;
    s->iter = 0;
    s->phase = 1;
  } else {
    double fu = f, u = s->u;
    if (fu <= s->fx) {
      if (u >= s->x) s->a = s->x; else s->b = s->x;
      s->v = s->w; s->w = s->x; s->x = u;
      s->fv = s->fw; s->fw = s->fx; s->fx = fu;
    } else {
      if (u < s->x) s->a = u; else s->b = u;
      if (fu <= s->fw || s->w == s->x) { s->v = s->w; s->w = u; s->fv = s->fw; s->fw = fu; }
      else if (fu <= s->fv || s->v == s->x || s->v == s->w) { s->v = u; s->fv = fu; }
    }
    s->iter++;
  }
  if (s->iter >= s->max_iter) return 0;
  double a = s->a, b = s->b, x = s->x, w = s->w, v = s->v;
  double fx = s->fx, fw = s->fw, fv = s->fv, d = s->d, e = s->e;
  double mid = (a + b) / 2.0;
  double tol1 = s->tol * fabs(x) + ZEPS;
  double tol2 = 2.0 * tol1;
  if (fabs(x - mid) <= (tol2 - (b - a) / 2.0)) return 0;
  double u;
  int use_parabola = 0;
  if (x != w && x != v && w != v) {
    double r = (x - w) * (fx - fv);
    double q = (x - v) * (fx - fw);
    double p = (x - v) * q - (x - w) * r;
    q = 2.0 * (q - r);
    if (q > 0.0) p = -p; else q = -q;
    double etemp = e;
    e = d;
    if (fabs(p) >= fabs(0.5 * q * etemp) || p <= q * (a - x) || p >= q * (b - x)) {
      use_parabola = 0;
    } else {
      use_parabola = 1;
      d = p / q;
      u = x + d;
      if (u - a < tol2 || b - u < tol2) d = (mid - x >= 0.0) ? tol1 : -tol1;
    }
  }
  if (!use_parabola) {
    e = (x >= mid) ? a - x : b - x;
    d = 0.3819660 * e;
  }
  u = (fabs(d) >= tol1) ? x + d : x + ((d >= 0.0) ? tol1 : -tol1);
  s->d = d; s->e = e; s->u = u;
  return 1;
}

/* ------------------------------------------------------------------------- */
/* Vector Drezner-Wesolowsky (finite h1, h2; per-lane rho)                    */
/* ------------------------------------------------------------------------- */
static const double DZ_X[5] = {0.04691008, 0.23076534, 0.5, 0.76923466, 0.95308992};
static const double DZ_W[5] = {0.018854042, 0.038088059, 0.0452707394, 0.038088059, 0.018854042};

EGK_T512 static inline __m512d as_pnorm8(__m512d x) {
  /* egk_as_pnorm(x) = 0.5 * (1 + egk_as_erf(x / 1.41421356)) */
  const __m512d z = _mm512_div_pd(x, _mm512_set1_pd(1.41421356));
  const __mmask8 pos = _mm512_cmp_pd_mask(z, _mm512_setzero_pd(), _CMP_GE_OQ);
  const __m512d ax = _mm512_abs_pd(z);
  const __m512d t = _mm512_div_pd(_mm512_set1_pd(1.0),
                                  _mm512_add_pd(_mm512_set1_pd(1.0), _mm512_mul_pd(_mm512_set1_pd(0.3275911), ax)));
  __m512d q = _mm512_add_pd(_mm512_mul_pd(_mm512_set1_pd(1.061405429), t), _mm512_set1_pd(-1.453152027));
  q = _mm512_add_pd(_mm512_mul_pd(q, t), _mm512_set1_pd(1.421413741));
  q = _mm512_add_pd(_mm512_mul_pd(q, t), _mm512_set1_pd(-0.284496736));
  q = _mm512_add_pd(_mm512_mul_pd(q, t), _mm512_set1_pd(0.254829592));
  const __m512d ex = egk_exp8(_mm512_mul_pd(_mm512_xor_pd(ax, _mm512_set1_pd(-0.0)), ax));
  __m512d y = _mm512_sub_pd(_mm512_set1_pd(1.0), _mm512_mul_pd(_mm512_mul_pd(q, t), ex));
  y = _mm512_mask_blend_pd(pos, _mm512_mul_pd(_mm512_set1_pd(-1.0), y), _mm512_mul_pd(_mm512_set1_pd(1.0), y));
  return _mm512_mul_pd(_mm512_set1_pd(0.5), _mm512_add_pd(_mm512_set1_pd(1.0), y));
}

EGK_T512 static inline __m512d drezner8(__m512d h1, __m512d h2, __m512d rho, __m512d p1, __m512d p2) {
  const __m512d one = _mm512_set1_pd(1.0), zero = _mm512_setzero_pd();
  const __m512d ar = _mm512_abs_pd(rho);
  const __mmask8 lo = _mm512_cmp_pd_mask(ar, _mm512_set1_pd(0.7), _CMP_LE_OQ);
  const __mmask8 rz = _mm512_cmp_pd_mask(rho, zero, _CMP_EQ_OQ);
  __m512d res = zero;
  if (lo & ~rz) {
    const __m512d h12 = _mm512_div_pd(_mm512_add_pd(_mm512_mul_pd(h1, h1), _mm512_mul_pd(h2, h2)), _mm512_set1_pd(2.0));
    const __m512d h3 = _mm512_mul_pd(h1, h2);
    __m512d bv = zero;
    for (int i = 0; i < 5; i++) {
      const __m512d r1 = _mm512_mul_pd(rho, _mm512_set1_pd(DZ_X[i]));
      const __m512d rr2 = _mm512_sub_pd(one, _mm512_mul_pd(r1, r1));
      const __m512d ex = egk_exp8(_mm512_div_pd(_mm512_sub_pd(_mm512_mul_pd(r1, h3), h12), rr2));
      bv = _mm512_add_pd(bv, _mm512_div_pd(_mm512_mul_pd(_mm512_set1_pd(DZ_W[i]), ex), _mm512_sqrt_pd(rr2)));
    }
    bv = _mm512_add_pd(_mm512_mul_pd(p1, p2), _mm512_mul_pd(rho, bv));
    res = _mm512_mask_blend_pd(lo, res, bv);
  }
  const __mmask8 hi = (__mmask8) ~lo;
  if (hi) {
    const __m512d r2 = _mm512_sub_pd(one, _mm512_mul_pd(rho, rho));
    const __m512d r3 = _mm512_sqrt_pd(r2);
    const __mmask8 neg = _mm512_cmp_pd_mask(rho, zero, _CMP_LT_OQ);
    const __m512d g2 = _mm512_mask_blend_pd(neg, h2, _mm512_xor_pd(h2, _mm512_set1_pd(-0.0)));
    const __m512d q2 = _mm512_mask_blend_pd(neg, p2, _mm512_sub_pd(one, p2));
    const __m512d h3 = _mm512_mul_pd(h1, g2);
    const __m512d h7 = egk_exp8(_mm512_div_pd(_mm512_xor_pd(h3, _mm512_set1_pd(-0.0)), _mm512_set1_pd(2.0)));
    __m512d bv = zero;
    const __mmask8 in = hi & _mm512_cmp_pd_mask(ar, one, _CMP_LT_OQ);
    if (in) {
      __m512d h6 = _mm512_abs_pd(_mm512_sub_pd(h1, g2));
      const __m512d h5 = _mm512_div_pd(_mm512_mul_pd(h6, h6), _mm512_set1_pd(2.0));
      h6 = _mm512_div_pd(h6, r3);
      const __m512d aa = _mm512_sub_pd(_mm512_set1_pd(0.5), _mm512_div_pd(h3, _mm512_set1_pd(8.0)));
      const __m512d ab = _mm512_sub_pd(_mm512_set1_pd(3.0), _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(2.0), aa), h5));
      const __m512d t1 = _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.13298076), h6), ab),
                                       _mm512_sub_pd(one, as_pnorm8(h6)));
      const __m512d t2 = _mm512_mul_pd(_mm512_mul_pd(egk_exp8(_mm512_div_pd(_mm512_xor_pd(h5, _mm512_set1_pd(-0.0)), r2)),
                                                     _mm512_add_pd(ab, _mm512_mul_pd(aa, r2))),
                                       _mm512_set1_pd(0.053051647));
      __m512d b2 = _mm512_sub_pd(t1, t2);
      for (int i = 0; i < 5; i++) {
        const __m512d r1 = _mm512_mul_pd(r3, _mm512_set1_pd(DZ_X[i]));
        const __m512d rr = _mm512_mul_pd(r1, r1);
        const __m512d s2 = _mm512_sqrt_pd(_mm512_sub_pd(one, rr));
        const __m512d e1 = egk_exp8(_mm512_div_pd(_mm512_xor_pd(h5, _mm512_set1_pd(-0.0)), rr));
        const __m512d e2 = egk_exp8(_mm512_div_pd(_mm512_xor_pd(h3, _mm512_set1_pd(-0.0)), _mm512_add_pd(one, s2)));
        const __m512d inner = _mm512_sub_pd(_mm512_sub_pd(_mm512_div_pd(_mm512_div_pd(e2, s2), h7), one),
                                            _mm512_mul_pd(aa, rr));
        b2 = _mm512_add_pd(b2, _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(-DZ_W[i]), e1), inner));
      }
      bv = _mm512_mask_blend_pd(in, bv, b2);
    }
    bv = _mm512_add_pd(_mm512_mul_pd(_mm512_mul_pd(bv, r3), h7), _mm512_min_pd(p1, q2));
    bv = _mm512_mask_blend_pd(neg, bv, _mm512_sub_pd(p1, bv));
    res = _mm512_mask_blend_pd(hi, res, bv);
  }
  return _mm512_mask_blend_pd(rz, res, _mm512_mul_pd(p1, p2));
}

EGK_T256 static inline __m256d sel4(__m256d m, __m256d a, __m256d b) { return _mm256_blendv_pd(a, b, m); }

EGK_T256 static inline __m256d as_pnorm4(__m256d x) {
  const __m256d z = _mm256_div_pd(x, _mm256_set1_pd(1.41421356));
  const __m256d pos = _mm256_cmp_pd(z, _mm256_setzero_pd(), _CMP_GE_OQ);
  const __m256d ax = _mm256_andnot_pd(_mm256_set1_pd(-0.0), z);
  const __m256d t = _mm256_div_pd(_mm256_set1_pd(1.0),
                                  _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_mul_pd(_mm256_set1_pd(0.3275911), ax)));
  __m256d q = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(1.061405429), t), _mm256_set1_pd(-1.453152027));
  q = _mm256_add_pd(_mm256_mul_pd(q, t), _mm256_set1_pd(1.421413741));
  q = _mm256_add_pd(_mm256_mul_pd(q, t), _mm256_set1_pd(-0.284496736));
  q = _mm256_add_pd(_mm256_mul_pd(q, t), _mm256_set1_pd(0.254829592));
  const __m256d ex = egk_exp4(_mm256_mul_pd(_mm256_xor_pd(ax, _mm256_set1_pd(-0.0)), ax));
  __m256d y = _mm256_sub_pd(_mm256_set1_pd(1.0), _mm256_mul_pd(_mm256_mul_pd(q, t), ex));
  y = sel4(pos, _mm256_mul_pd(_mm256_set1_pd(-1.0), y), _mm256_mul_pd(_mm256_set1_pd(1.0), y));
  return _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_add_pd(_mm256_set1_pd(1.0), y));
}

EGK_T256 static inline __m256d drezner4(__m256d h1, __m256d h2, __m256d rho, __m256d p1, __m256d p2) {
  const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
  const __m256d ar = _mm256_andnot_pd(_mm256_set1_pd(-0.0), rho);
  const __m256d lo = _mm256_cmp_pd(ar, _mm256_set1_pd(0.7), _CMP_LE_OQ);
  const __m256d rz = _mm256_cmp_pd(rho, zero, _CMP_EQ_OQ);
  const int mlo = _mm256_movemask_pd(lo), mrz = _mm256_movemask_pd(rz);
  __m256d res = zero;
  if (mlo & ~mrz) {
    const __m256d h12 = _mm256_div_pd(_mm256_add_pd(_mm256_mul_pd(h1, h1), _mm256_mul_pd(h2, h2)), _mm256_set1_pd(2.0));
    const __m256d h3 = _mm256_mul_pd(h1, h2);
    __m256d bv = zero;
    for (int i = 0; i < 5; i++) {
      const __m256d r1 = _mm256_mul_pd(rho, _mm256_set1_pd(DZ_X[i]));
      const __m256d rr2 = _mm256_sub_pd(one, _mm256_mul_pd(r1, r1));
      const __m256d ex = egk_exp4(_mm256_div_pd(_mm256_sub_pd(_mm256_mul_pd(r1, h3), h12), rr2));
      bv = _mm256_add_pd(bv, _mm256_div_pd(_mm256_mul_pd(_mm256_set1_pd(DZ_W[i]), ex), _mm256_sqrt_pd(rr2)));
    }
    bv = _mm256_add_pd(_mm256_mul_pd(p1, p2), _mm256_mul_pd(rho, bv));
    res = sel4(lo, res, bv);
  }
  if ((~mlo) & 0xf) {
    const __m256d hi = _mm256_cmp_pd(ar, _mm256_set1_pd(0.7), _CMP_NLE_UQ);
    const __m256d r2 = _mm256_sub_pd(one, _mm256_mul_pd(rho, rho));
    const __m256d r3 = _mm256_sqrt_pd(r2);
    const __m256d neg = _mm256_cmp_pd(rho, zero, _CMP_LT_OQ);
    const __m256d g2 = sel4(neg, h2, _mm256_xor_pd(h2, _mm256_set1_pd(-0.0)));
    const __m256d q2 = sel4(neg, p2, _mm256_sub_pd(one, p2));
    const __m256d h3 = _mm256_mul_pd(h1, g2);
    const __m256d h7 = egk_exp4(_mm256_div_pd(_mm256_xor_pd(h3, _mm256_set1_pd(-0.0)), _mm256_set1_pd(2.0)));
    __m256d bv = zero;
    const __m256d in = _mm256_and_pd(hi, _mm256_cmp_pd(ar, one, _CMP_LT_OQ));
    if (_mm256_movemask_pd(in)) {
      __m256d h6 = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(h1, g2));
      const __m256d h5 = _mm256_div_pd(_mm256_mul_pd(h6, h6), _mm256_set1_pd(2.0));
      h6 = _mm256_div_pd(h6, r3);
      const __m256d aa = _mm256_sub_pd(_mm256_set1_pd(0.5), _mm256_div_pd(h3, _mm256_set1_pd(8.0)));
      const __m256d ab = _mm256_sub_pd(_mm256_set1_pd(3.0), _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(2.0), aa), h5));
      const __m256d t1 = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.13298076), h6), ab),
                                       _mm256_sub_pd(one, as_pnorm4(h6)));
      const __m256d t2 = _mm256_mul_pd(_mm256_mul_pd(egk_exp4(_mm256_div_pd(_mm256_xor_pd(h5, _mm256_set1_pd(-0.0)), r2)),
                                                     _mm256_add_pd(ab, _mm256_mul_pd(aa, r2))),
                                       _mm256_set1_pd(0.053051647));
      __m256d b2 = _mm256_sub_pd(t1, t2);
      for (int i = 0; i < 5; i++) {
        const __m256d r1 = _mm256_mul_pd(r3, _mm256_set1_pd(DZ_X[i]));
        const __m256d rr = _mm256_mul_pd(r1, r1);
        const __m256d s2 = _mm256_sqrt_pd(_mm256_sub_pd(one, rr));
        const __m256d e1 = egk_exp4(_mm256_div_pd(_mm256_xor_pd(h5, _mm256_set1_pd(-0.0)), rr));
        const __m256d e2 = egk_exp4(_mm256_div_pd(_mm256_xor_pd(h3, _mm256_set1_pd(-0.0)), _mm256_add_pd(one, s2)));
        const __m256d inner = _mm256_sub_pd(_mm256_sub_pd(_mm256_div_pd(_mm256_div_pd(e2, s2), h7), one),
                                            _mm256_mul_pd(aa, rr));
        b2 = _mm256_add_pd(b2, _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(-DZ_W[i]), e1), inner));
      }
      bv = sel4(in, bv, b2);
    }
    bv = _mm256_add_pd(_mm256_mul_pd(_mm256_mul_pd(bv, r3), h7), _mm256_min_pd(p1, q2));
    bv = sel4(neg, bv, _mm256_sub_pd(p1, bv));
    res = sel4(hi, res, bv);
  }
  return sel4(rz, res, _mm256_mul_pd(p1, p2));
}

/* ------------------------------------------------------------------------- */
/* Batched likelihood                                                         */
/* ------------------------------------------------------------------------- */
#define EGK_NC ((EGK_CUT + 1) * (EGK_CUT + 1))

typedef struct {
  int K;                 /* pairs in flight */
  double *h1, *h2, *p1, *p2, *rh, *val;  /* corner list (capacity K * EGK_NC + 8) */
  int *slot;             /* corner list entry -> index into D */
  double *D;             /* K * EGK_NC corner values */
  double *cp, *cl;       /* cell probabilities and their logs */
} egk_batch_ws;

/* thread-safe (called inside OpenMP regions): one malloc block */
static int ws_alloc(egk_batch_ws *w, int K) {
  size_t n = (size_t) K * EGK_NC + 8;
  w->K = K;
  double *b = (double *) malloc(sizeof(double) * 9 * n + sizeof(int) * n);
  if (!b) return 0;
  w->h1 = b; w->h2 = b + n; w->p1 = b + 2 * n; w->p2 = b + 3 * n; w->rh = b + 4 * n;
  w->val = b + 5 * n; w->D = b + 6 * n; w->cp = b + 7 * n; w->cl = b + 8 * n;
  w->slot = (int *) (b + 9 * n);
  return 1;
}

EGK_T512 static void eval_corners512(egk_batch_ws *w, int n) {
  for (int s = 0; s < n; s += 8) {
    _mm512_storeu_pd(w->val + s, drezner8(_mm512_loadu_pd(w->h1 + s), _mm512_loadu_pd(w->h2 + s),
                                          _mm512_loadu_pd(w->rh + s), _mm512_loadu_pd(w->p1 + s),
                                          _mm512_loadu_pd(w->p2 + s)));
  }
}
EGK_T512 static void eval_logs512(double *x, double *y, int n) {
  for (int s = 0; s < n; s += 8) _mm512_storeu_pd(y + s, egk_log8(_mm512_loadu_pd(x + s)));
}
EGK_T256 static void eval_corners256(egk_batch_ws *w, int n) {
  for (int s = 0; s < n; s += 4) {
    _mm256_storeu_pd(w->val + s, drezner4(_mm256_loadu_pd(w->h1 + s), _mm256_loadu_pd(w->h2 + s),
                                          _mm256_loadu_pd(w->rh + s), _mm256_loadu_pd(w->p1 + s),
                                          _mm256_loadu_pd(w->p2 + s)));
  }
}
EGK_T256 static void eval_logs256(double *x, double *y, int n) {
  for (int s = 0; s < n; s += 4) _mm256_storeu_pd(y + s, egk_log4(_mm256_loadu_pd(x + s)));
}

/* f[k] = egk_poly_nll(rho[k], st[k]) for the active pairs k (act[k] != 0) */
static void nll_batch(egk_batch_ws *w, egk_poly_state *const *st, const double *rho, const int *act,
                      double *f, int isa) {
  int n = 0;
  for (int k = 0; k < w->K; k++) {
    if (!act[k]) continue;
    const egk_poly_state *s = st[k];
    const int nx = s->cx + 1, ny = s->cy + 1;
    double *D = w->D + (size_t) k * EGK_NC;
    for (int a = 0; a < nx; a++) {
      const double xh = s->xh[a];
      const int fx = xh > -EGK_INF && xh < EGK_INF;
      for (int b = 0; b < ny; b++) {
        const double yh = s->yh[b];
        if (fx && yh > -EGK_INF && yh < EGK_INF) {
          w->h1[n] = xh; w->h2[n] = yh; w->p1[n] = s->xp[a]; w->p2[n] = s->yp[b]; w->rh[n] = rho[k];
          w->slot[n] = k * EGK_NC + a * ny + b;
          n++;
        } else {
          D[a * ny + b] = egk_drezner(xh, yh, rho[k], s->xp[a], s->yp[b]);
        }
      }
    }
  }
  /* pad to a full vector with harmless lanes */
  int n8 = (n + 7) & ~7;
  for (int t = n; t < n8; t++) { w->h1[t] = 0; w->h2[t] = 0; w->p1[t] = 0.5; w->p2[t] = 0.5; w->rh[t] = 0.5; }
  if (n) {
    if (isa == 2) eval_corners512(w, n8); else eval_corners256(w, n8);
    for (int t = 0; t < n; t++) w->D[w->slot[t]] = w->val[t];
  }
  /* cell probabilities in EGAnet's order, then their logs */
  int m = 0;
  for (int k = 0; k < w->K; k++) {
    if (!act[k]) continue;
    const egk_poly_state *s = st[k];
    const int ny = s->cy + 1;
    const double *D = w->D + (size_t) k * EGK_NC;
    for (int i = 0; i < s->cx; ++i)
      for (int j = 0; j < s->cy; ++j) {
        double prob = D[(i + 1) * ny + j + 1] - D[i * ny + j + 1] - D[(i + 1) * ny + j] + D[i * ny + j];
        if (prob <= 0 || prob != prob) prob = EGK_DBL_MIN;
        w->cp[m++] = prob;
      }
  }
  int m8 = (m + 7) & ~7;
  for (int t = m; t < m8; t++) w->cp[t] = 0.5;
  if (isa == 2) eval_logs512(w->cp, w->cl, m8); else eval_logs256(w->cp, w->cl, m8);
  m = 0;
  for (int k = 0; k < w->K; k++) {
    if (!act[k]) continue;
    const egk_poly_state *s = st[k];
    double ll = 0.0;
    for (int i = 0; i < s->cx; ++i)
      for (int j = 0; j < s->cy; ++j) ll += s->jf[i * EGK_CUT + j] * w->cl[m++];
    f[k] = -ll;
  }
}

/* ------------------------------------------------------------------------- */
/* Engine: tasks [t0, t1) of a task source, K pairs in flight                 */
/* ------------------------------------------------------------------------- */
void egk_poly_engine(const egk_poly_src *src, long t0, long t1, double *out, int K, int isa) {
  if (K > EGK_POLY_KMAX) K = EGK_POLY_KMAX;
  egk_batch_ws w;
  egk_poly_state stv[EGK_POLY_KMAX];
  egk_poly_state *st[EGK_POLY_KMAX];
  egk_brent_sm bs[EGK_POLY_KMAX];
  long task[EGK_POLY_KMAX];
  int act[EGK_POLY_KMAX];
  double rho[EGK_POLY_KMAX], f[EGK_POLY_KMAX];
  if (!ws_alloc(&w, K)) {
    /* out of memory: scalar kernel */
    for (long t = t0; t < t1; t++) {
      int jfm[EGK_CUT * EGK_CUT], missing = 0, N = 0;
      src->table(src, t, jfm, &N, &missing);
      out[t] = N < 0 ? EGK_NAN : egk_polychoric_counts(jfm, N, missing, src->em, src->ev, 0, src->tol, src->max_iter);
    }
    return;
  }
  long next = t0;
  int nact = 0;
  for (int k = 0; k < K; k++) { st[k] = &stv[k]; act[k] = 0; }
  for (;;) {
    /* refill free lanes */
    for (int k = 0; k < K; k++) {
      while (!act[k] && next < t1) {
        long t = next++;
        int jfm[EGK_CUT * EGK_CUT], missing = 0, N = 0;
        src->table(src, t, jfm, &N, &missing);
        if (N < 0 || !egk_poly_setup(jfm, N, missing, src->em, src->ev, 0, st[k])) {
          out[t] = EGK_NAN;
          continue;
        }
        bsm_init(&bs[k], src->tol, src->max_iter);
        task[k] = t; act[k] = 1; nact++;
      }
    }
    if (!nact) break;
    for (int k = 0; k < K; k++) if (act[k]) rho[k] = bs[k].u;
    nll_batch(&w, st, rho, act, f, isa);
    for (int k = 0; k < K; k++) {
      if (!act[k]) continue;
      if (!bsm_feed(&bs[k], f[k])) { out[task[k]] = bs[k].x; act[k] = 0; nact--; }
    }
  }
  free(w.h1);
}


/* ------------------------------------------------------------------------- */
/* glasso helpers (egk_glasso.h, CPU): element-wise IEEE operations only, so  */
/* every lane equals the scalar loop                                          */
/* ------------------------------------------------------------------------- */
EGK_T512 static void nzmv512(int p, const double *W, const double *beta, const int *nz, int nnz, double *acc) {
  int i = 0;
  for (; i + 8 <= p; i += 8) {
    __m512d a = _mm512_setzero_pd();
    for (int q = 0; q < nnz; q++) {
      const int l = nz[q];
      a = _mm512_add_pd(a, _mm512_mul_pd(_mm512_loadu_pd(W + (long) l * p + i), _mm512_set1_pd(beta[l])));
    }
    _mm512_storeu_pd(acc + i, a);
  }
  if (i < p) {
    const __mmask8 m = (__mmask8) ((1u << (p - i)) - 1u);
    __m512d a = _mm512_setzero_pd();
    for (int q = 0; q < nnz; q++) {
      const int l = nz[q];
      a = _mm512_add_pd(a, _mm512_mul_pd(_mm512_maskz_loadu_pd(m, W + (long) l * p + i), _mm512_set1_pd(beta[l])));
    }
    _mm512_mask_storeu_pd(acc + i, m, a);
  }
}
EGK_T256 static void nzmv256(int p, const double *W, const double *beta, const int *nz, int nnz, double *acc) {
  int i = 0;
  for (; i + 4 <= p; i += 4) {
    __m256d a = _mm256_setzero_pd();
    for (int q = 0; q < nnz; q++) {
      const int l = nz[q];
      a = _mm256_add_pd(a, _mm256_mul_pd(_mm256_loadu_pd(W + (long) l * p + i), _mm256_set1_pd(beta[l])));
    }
    _mm256_storeu_pd(acc + i, a);
  }
  for (; i < p; i++) {
    double a = 0.0;
    for (int q = 0; q < nnz; q++) a += W[i + (long) nz[q] * p] * beta[nz[q]];
    acc[i] = a;
  }
}
EGK_T512 static void axpy512(int p, double d, const double *v, double *r) {
  const __m512d dv = _mm512_set1_pd(d);
  int i = 0;
  for (; i + 8 <= p; i += 8)
    _mm512_storeu_pd(r + i, _mm512_sub_pd(_mm512_loadu_pd(r + i), _mm512_mul_pd(dv, _mm512_loadu_pd(v + i))));
  if (i < p) {
    const __mmask8 m = (__mmask8) ((1u << (p - i)) - 1u);
    _mm512_mask_storeu_pd(r + i, m, _mm512_sub_pd(_mm512_maskz_loadu_pd(m, r + i),
                                                  _mm512_mul_pd(dv, _mm512_maskz_loadu_pd(m, v + i))));
  }
}
EGK_T256 static void axpy256(int p, double d, const double *v, double *r) {
  const __m256d dv = _mm256_set1_pd(d);
  int i = 0;
  for (; i + 4 <= p; i += 4)
    _mm256_storeu_pd(r + i, _mm256_sub_pd(_mm256_loadu_pd(r + i), _mm256_mul_pd(dv, _mm256_loadu_pd(v + i))));
  for (; i < p; i++) r[i] -= d * v[i];
}

/* acc[i] = sum_{q} W[i + nz[q] p] * beta[nz[q]] (q ascending), i = 0..p-1 */
void egk_gl_nzmv(int p, const double *W, const double *beta, const int *nz, int nnz, double *acc, int isa) {
  if (isa == 2) nzmv512(p, W, beta, nz, nnz, acc);
  else if (isa == 1) nzmv256(p, W, beta, nz, nnz, acc);
  else for (int i = 0; i < p; i++) {
    double a = 0.0;
    for (int q = 0; q < nnz; q++) a += W[i + (long) nz[q] * p] * beta[nz[q]];
    acc[i] = a;
  }
}

/* r[i] -= d * v[i], i = 0..p-1 */
void egk_gl_axpy(int p, double d, const double *v, double *r, int isa) {
  if (isa == 2) axpy512(p, d, v, r);
  else if (isa == 1) axpy256(p, d, v, r);
  else for (int i = 0; i < p; i++) r[i] -= d * v[i];
}

int egk_gl_isa(void) {
  /* the glasso helpers need no libm: plain CPU feature test */
  static int isa = -1;
  if (isa < 0) {
    __builtin_cpu_init();
    isa = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")) ? 2
          : __builtin_cpu_supports("avx2") ? 1 : 0;
  }
  return isa < egk_isa_cap ? isa : egk_isa_cap;
}

#else /* no SIMD support on this platform */
#ifndef EGK_NO_R
#include <R.h>
#include <Rinternals.h>
#endif
int egk_simd_hw(void) { return 0; }
int egk_simd_isa(void) { return 0; }
void egk_simd_force(int w) { (void) w; }
void egk_poly_engine(const egk_poly_src *src, long t0, long t1, double *out, int K, int isa) {
  (void) src; (void) t0; (void) t1; (void) out; (void) K; (void) isa;
}
void egk_gl_nzmv(int p, const double *W, const double *beta, const int *nz, int nnz, double *acc, int isa) {
  (void) isa;
  for (int i = 0; i < p; i++) {
    double a = 0.0;
    for (int q = 0; q < nnz; q++) a += W[i + (long) nz[q] * p] * beta[nz[q]];
    acc[i] = a;
  }
}
void egk_gl_axpy(int p, double d, const double *v, double *r, int isa) {
  (void) isa;
  for (int i = 0; i < p; i++) r[i] -= d * v[i];
}
int egk_gl_isa(void) { return 0; }
#ifndef EGK_NO_R
SEXP egk_simd_set(SEXP want) {
  (void) want;
  SEXP out = PROTECT(Rf_allocVector(INTSXP, 2));
  INTEGER(out)[0] = 0; INTEGER(out)[1] = 0;
  UNPROTECT(1);
  return out;
}
#endif
#endif
