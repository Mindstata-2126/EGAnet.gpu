/* CPU entry points: the same kernels as the GPU module (inst/kernels/egakernels.h),
 * looped over tasks, optionally in parallel with OpenMP. */
#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <stdlib.h>
#include <string.h>
#include <R_ext/Lapack.h>
#ifndef FCONE
#define FCONE
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#define EGK_CPU_WORKSPACE 1
#include "../inst/kernels/egakernels.h"
#include "../inst/kernels/egk_glasso.h"
#include "../inst/kernels/egk_libm.h"
#include "egk_simd.h"

static int nthreads_of(SEXP threads) {
  int t = Rf_asInteger(threads);
  return t < 1 ? 1 : t;
}

/* Per-thread workspace for the kernels' p-dependent work arrays --------------
 * The kernels request their arrays through egk_ws_alloc()/egk_ws_release()
 * (LIFO).  One block per thread is allocated by the calling (main) thread
 * before the parallel loop, so an allocation failure becomes an R error, and
 * the block is sized from the actual number of variables, so p is unlimited.
 * The bound covers the deepest call chain (EBICglasso: (4 + 8) p^2 + 2 p doubles,
 * walktrap: ~4.4 p^2 doubles); exceeding it is reported as an internal error
 * instead of writing out of bounds. */
typedef struct {
  char *base;
  size_t cap, used;
  int overflow;
} egk_ws_t;

static _Thread_local egk_ws_t *egk_ws_cur = NULL;

#define EGK_WS_ALIGN 16

void *egk_ws_alloc(size_t bytes) {
  egk_ws_t *w = egk_ws_cur;
  size_t need = (bytes + EGK_WS_ALIGN - 1) / EGK_WS_ALIGN * EGK_WS_ALIGN;
  if (w->used + need > w->cap) {
    /* never write outside the block; the caller turns this into an error */
    w->overflow = 1;
    return w->base;
  }
  void *ptr = w->base + w->used;
  w->used += need;
  return ptr;
}

void egk_ws_release(void *mark) {
  egk_ws_t *w = egk_ws_cur;
  char *m = (char *) mark;
  if (m >= w->base && m < w->base + w->cap && !w->overflow) w->used = (size_t) (m - w->base);
}

static size_t egk_ws_bytes(int p) {
  size_t pp = (size_t) (p < 2 ? 2 : p);
  return sizeof(double) * (16 * pp * pp + 48 * pp) + 64 * EGK_WS_ALIGN;
}

typedef struct {
  egk_ws_t *ws;
  int n;
} egk_ws_pool;

static void egk_pool_free(egk_ws_pool *pool) {
  if (pool->ws) {
    for (int t = 0; t < pool->n; t++) free(pool->ws[t].base);
    free(pool->ws);
  }
  pool->ws = NULL;
  pool->n = 0;
}

static egk_ws_pool egk_pool_new(int nthreads, int p) {
  egk_ws_pool pool = {NULL, 0};
  size_t cap = egk_ws_bytes(p);
  pool.ws = (egk_ws_t *) calloc((size_t) nthreads, sizeof(egk_ws_t));
  if (!pool.ws) Rf_error("cannot allocate kernel workspace");
  pool.n = nthreads;
  for (int t = 0; t < nthreads; t++) {
    pool.ws[t].base = (char *) malloc(cap);
    pool.ws[t].cap = cap;
    if (!pool.ws[t].base) {
      egk_pool_free(&pool);
      Rf_error("cannot allocate kernel workspace (%.1f MB per thread for p = %d)",
               (double) cap / 1048576.0, p);
    }
  }
  return pool;
}

static void egk_pool_bind(egk_ws_pool *pool) {
#ifdef _OPENMP
  int t = omp_get_thread_num();
#else
  int t = 0;
#endif
  egk_ws_cur = &pool->ws[t < pool->n ? t : 0];
}

/* Frees the pool; raises an R error if any thread overflowed its block. */
static void egk_pool_finish(egk_ws_pool *pool) {
  int ovf = 0;
  for (int t = 0; t < pool->n; t++) ovf |= pool->ws[t].overflow;
  egk_pool_free(pool);
  egk_ws_cur = NULL;
  if (ovf) Rf_error("internal error: kernel workspace overflow (please report)");
}

/* Task sources for the SIMD polychoric engine (egk_simd.c) ------------------ */
typedef struct {
  const int *X;    /* dense: N x p x B data; indexed: N0 x p data */
  const int *idx;  /* indexed: N x B 1-based rows, else NULL */
  int N0, N, p;
  const int *ip, *jp;
  int np;
  const int *ids;  /* indexed: replicate columns of idx (1-based) */
} poly_ctx;

/* same counting as egk_polychoric_pair (invalid category -> NaN) */
static void tab_dense(const egk_poly_src *src, long t, int *jfm, int *N, int *missing) {
  const poly_ctx *c = (const poly_ctx *) src->ctx;
  int b = (int) (t / c->np), q = (int) (t % c->np);
  const int *X = c->X + (long) b * c->N * c->p;
  const int *xi = X + (long) c->ip[q] * c->N, *xj = X + (long) c->jp[q] * c->N;
  for (int k = 0; k < EGK_CUT * EGK_CUT; k++) jfm[k] = 0;
  int m = 0;
  *N = c->N;
  for (int k = 0; k < c->N; k++) {
    int a = xi[k], d = xj[k];
    if (a != EGK_MISSING && d != EGK_MISSING) {
      if (a < 0 || a >= EGK_CUT || d < 0 || d >= EGK_CUT) { *N = -1; return; }
      jfm[a * EGK_CUT + d]++;
    } else m++;
  }
  *missing = m;
}

/* same counting as egk_cpu_polychoric_idx (values known to be valid) */
static void tab_idx(const egk_poly_src *src, long t, int *jfm, int *N, int *missing) {
  const poly_ctx *c = (const poly_ctx *) src->ctx;
  int b = (int) (t / c->np), q = (int) (t % c->np);
  const int *rows = c->idx + (long) (c->ids[b] - 1) * c->N;
  const int *xi = c->X + (long) c->ip[q] * c->N0, *xj = c->X + (long) c->jp[q] * c->N0;
  for (int k = 0; k < EGK_CUT * EGK_CUT; k++) jfm[k] = 0;
  int m = 0;
  *N = c->N;
  for (int k = 0; k < c->N; k++) {
    int r = rows[k] - 1, a = xi[r], d = xj[r];
    if (a != EGK_MISSING && d != EGK_MISSING) jfm[a * EGK_CUT + d]++;
    else m++;
  }
  *missing = m;
}

/* Run the engine over `total` tasks on nt threads and scatter into the
 * p x p x B array R (task t = replicate t / np, pair t % np). */
static void poly_engine_run(const egk_poly_src *src, long total, int isa, int nt, double *R, int p, int np,
                            const int *ip, const int *jp, void *unused) {
  (void) unused;
  double *out = (double *) R_alloc((size_t) (total > 0 ? total : 1), sizeof(double));
  const long CH = 256;
  long nch = (total + CH - 1) / CH;
  int K = isa == 2 ? 16 : 8;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
  for (long c = 0; c < nch; c++) {
    long a = c * CH, b = a + CH < total ? a + CH : total;
    egk_poly_engine(src, a, b, out, K, isa);
  }
  long pp = (long) p * p;
  for (long t = 0; t < total; t++) {
    long b = t / np; int q = (int) (t % np);
    R[b * pp + ip[q] + (long) jp[q] * p] = out[t];
    R[b * pp + jp[q] + (long) ip[q] * p] = out[t];
  }
}

SEXP egk_cpu_polychoric(SEXP sB, SEXP sN, SEXP sp, SEXP X, SEXP pi, SEXP pj,
                        SEXP empty_method, SEXP empty_value, SEXP precise, SEXP tol,
                        SEXP max_iter, SEXP threads) {
  int B = Rf_asInteger(sB), N = Rf_asInteger(sN), p = Rf_asInteger(sp), np = Rf_length(pi);
  SEXP R = PROTECT(Rf_alloc3DArray(REALSXP, p, p, B));
  double *Rp = REAL(R);
  for (R_xlen_t k = 0; k < XLENGTH(R); k++) Rp[k] = ((k % ((R_xlen_t) p * p)) % (p + 1) == 0) ? 1.0 : 0.0;
  const int *Xp = INTEGER(X), *ip = INTEGER(pi), *jp = INTEGER(pj);
  int em = Rf_asInteger(empty_method), pr = Rf_asInteger(precise), mi = Rf_asInteger(max_iter);
  double ev = Rf_asReal(empty_value), tl = Rf_asReal(tol);
  long total = (long) B * np;
  int isa = pr ? 0 : egk_simd_isa();
  if (isa) {
    poly_ctx cx = {Xp, NULL, N, N, p, ip, jp, np, NULL};
    egk_poly_src src = {tab_dense, &cx, em, ev, tl, mi};
    poly_engine_run(&src, total, isa, nthreads_of(threads), Rp, p, np, ip, jp, NULL);
    UNPROTECT(1);
    return R;
  }
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads_of(threads)) schedule(dynamic, 64)
#endif
  for (long t = 0; t < total; t++) {
    int b = (int) (t / np), q = (int) (t % np);
    int i = ip[q], j = jp[q];
    double r = egk_polychoric_pair(Xp + (long) b * N * p, N, i, j, em, ev, pr, tl, mi);
    Rp[(long) b * p * p + i + j * p] = r;
    Rp[(long) b * p * p + j + i * p] = r;
  }
  (void) nthreads_of;
  UNPROTECT(1);
  return R;
}

/* EBICglasso path (egk_glasso.h): one replicate per task.  The scratch of
 * each replicate is carved from the calling thread's workspace. */
SEXP egk_cpu_ebicglasso(SEXP sB, SEXP sp, SEXP S, SEXP sn, SEXP lambda, SEXP snl, SEXP tol,
                        SEXP rule, SEXP maxit, SEXP ipen, SEXP count_diag, SEXP gammas, SEXP threads) {
  int B = Rf_asInteger(sB), p = Rf_asInteger(sp), nl = Rf_asInteger(snl);
  int ng = Rf_length(gammas);
  if (ng < 1 || ng > EGK_MAXG) Rf_error("between 1 and %d gamma values are supported", EGK_MAXG);
  int nt = nthreads_of(threads);
  if (nt > B) nt = B > 0 ? B : 1; /* no idle threads (and no oversized pool) for small batches */
  SEXP lik = PROTECT(Rf_allocMatrix(REALSXP, nl, B));
  SEXP E = PROTECT(Rf_allocMatrix(REALSXP, nl, B));
  SEXP net = PROTECT(Rf_alloc3DArray(REALSXP, p, p, B));
  SEXP info = PROTECT(Rf_allocMatrix(REALSXP, 4, B));
  const double *Sp = REAL(S), *lp = REAL(lambda), *gp = REAL(gammas);
  double n = Rf_asReal(sn), tl = Rf_asReal(tol);
  int ru = Rf_asInteger(rule), mi = Rf_asInteger(maxit), ip = Rf_asInteger(ipen), cd = Rf_asInteger(count_diag);
  double *likp = REAL(lik), *Ep = REAL(E), *netp = REAL(net), *infop = REAL(info);
  size_t nd = (size_t) gl_scratch_doubles(p, ng);
  egk_ws_pool pool = egk_pool_new(nt, p);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 4)
#endif
  for (int b = 0; b < B; b++) {
    egk_pool_bind(&pool);
    EGK_LOCAL(double, scr, nd);
    egk_ebicglasso(p, Sp + (long) b * p * p, n, lp + (long) b * nl, nl, tl, ru, mi, ip, cd, ng, gp,
                   likp + (long) b * nl, Ep + (long) b * nl, netp + (long) b * p * p,
                   infop + (long) b * 4, scr);
    EGK_RELEASE(scr);
  }
  egk_pool_finish(&pool);
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 4));
  SET_VECTOR_ELT(out, 0, lik);
  SET_VECTOR_ELT(out, 1, E);
  SET_VECTOR_ELT(out, 2, net);
  SET_VECTOR_ELT(out, 3, info);
  UNPROTECT(5);
  return out;
}

SEXP egk_cpu_walktrap(SEXP sB, SEXP sp, SEXP net, SEXP steps, SEXP threads) {
  int B = Rf_asInteger(sB), p = Rf_asInteger(sp), st = Rf_asInteger(steps);
  int nt = nthreads_of(threads);
  if (nt > B) nt = B > 0 ? B : 1;
  SEXP memb = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t) B * p));
  SEXP Q = PROTECT(Rf_allocVector(REALSXP, B));
  const double *np = REAL(net);
  int *mp = INTEGER(memb);
  double *qp = REAL(Q);
  egk_ws_pool pool = egk_pool_new(nt, p);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
#endif
  for (int b = 0; b < B; b++) {
    egk_pool_bind(&pool);
    qp[b] = egk_walktrap(p, np + (long) b * p * p, st, mp + (long) b * p);
  }
  egk_pool_finish(&pool);
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
  SET_VECTOR_ELT(out, 0, memb);
  SET_VECTOR_ELT(out, 1, Q);
  UNPROTECT(3);
  return out;
}

SEXP egk_cpu_tefi(SEXP sB, SEXP sp, SEXP C, SEXP wc) {
  int B = Rf_asInteger(sB), p = Rf_asInteger(sp);
  SEXP out = PROTECT(Rf_allocVector(REALSXP, B));
  egk_ws_pool pool = egk_pool_new(1, p);
  egk_ws_cur = &pool.ws[0];
  for (int b = 0; b < B; b++)
    REAL(out)[b] = egk_tefi(p, REAL(C) + (long) b * p * p, INTEGER(wc) + (long) b * p);
  egk_pool_finish(&pool);
  UNPROTECT(1);
  return out;
}

SEXP egk_cpu_bvn(SEXP h, SEXP k, SEXP r, SEXP method, SEXP p1, SEXP p2) {
  int n = Rf_length(h), m = Rf_asInteger(method);
  SEXP out = PROTECT(Rf_allocVector(REALSXP, n));
  for (int t = 0; t < n; t++)
    REAL(out)[t] = m == 0 ? egk_drezner(REAL(h)[t], REAL(k)[t], REAL(r)[t], REAL(p1)[t], REAL(p2)[t])
                          : egk_bvn_lower(REAL(h)[t], REAL(k)[t], REAL(r)[t]);
  UNPROTECT(1);
  return out;
}

SEXP egk_cpu_qnorm(SEXP pr, SEXP method) {
  int n = Rf_length(pr), m = Rf_asInteger(method);
  SEXP out = PROTECT(Rf_allocVector(REALSXP, n));
  for (int t = 0; t < n; t++)
    REAL(out)[t] = m == 0 ? egk_bsm_qnorm(REAL(pr)[t]) : egk_as241_qnorm(REAL(pr)[t]);
  UNPROTECT(1);
  return out;
}

/* ------------------------------------------------------------------------- */
/* Helpers that keep bootstrap data and results out of R's heap (speed stage). */
/* ------------------------------------------------------------------------- */

static int egk_cmp_dbl(const void *a, const void *b) {
  double x = *(const double *) a, y = *(const double *) b;
  return (x > y) - (x < y);
}

/* Number of distinct non-missing values of every column of an N x p x B
 * double array (p x B integer matrix); identical to
 * length(unique(v[!is.na(v)])) (0 and -0 count as one value). */
SEXP egk_cpu_categories(SEXP X, SEXP sN, SEXP sp, SEXP sB, SEXP threads) {
  int N = Rf_asInteger(sN), p = Rf_asInteger(sp), B = Rf_asInteger(sB);
  SEXP out = PROTECT(Rf_allocMatrix(INTSXP, p, B));
  int *o = INTEGER(out);
  const double *x = REAL(X);
  int nt = nthreads_of(threads);
  double **bufs = (double **) R_alloc((size_t) nt, sizeof(double *));
  for (int t = 0; t < nt; t++) bufs[t] = (double *) R_alloc((size_t) (N > 0 ? N : 1), sizeof(double));
  long total = (long) p * B;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
#endif
  for (long c = 0; c < total; c++) {
#ifdef _OPENMP
    double *v = bufs[omp_get_thread_num()];
#else
    double *v = bufs[0];
#endif
    const double *col = x + c * (long) N;
    int m = 0;
    for (int k = 0; k < N; k++) if (!ISNAN(col[k])) v[m++] = col[k];
    int cnt = 0;
    if (m > 0) {
      qsort(v, (size_t) m, sizeof(double), egk_cmp_dbl);
      cnt = 1;
      for (int k = 1; k < m; k++) if (v[k] != v[k - 1]) cnt++;
    }
    o[c] = cnt;
  }
  UNPROTECT(1);
  return out;
}

/* Resampling bootstrap without materialising the data.  X0: N0 x p integer
 * matrix with values in 0..EGK_CUT-1 or EGK_MISSING; idx: N x B integer
 * matrix of 1-based row numbers.  Returns list(categories = p x B integer,
 * has_na = logical B) of the replicates X0[idx[, b], ]. */
SEXP egk_cpu_resample_cats(SEXP X0, SEXP sN0, SEXP sp, SEXP idx, SEXP sN, SEXP sB) {
  int N0 = Rf_asInteger(sN0), p = Rf_asInteger(sp), N = Rf_asInteger(sN), B = Rf_asInteger(sB);
  SEXP cats = PROTECT(Rf_allocMatrix(INTSXP, p, B));
  SEXP hna = PROTECT(Rf_allocVector(LGLSXP, B));
  const int *x = INTEGER(X0), *ix = INTEGER(idx);
  int *c = INTEGER(cats), *h = LOGICAL(hna);
  for (int b = 0; b < B; b++) {
    const int *rows = ix + (long) b * N;
    int na = 0;
    for (int j = 0; j < p; j++) {
      const int *col = x + (long) j * N0;
      unsigned mask = 0;
      for (int k = 0; k < N; k++) {
        int v = col[rows[k] - 1];
        if (v == EGK_MISSING) na = 1; else mask |= 1u << v;
      }
      c[(long) b * p + j] = __builtin_popcount(mask);
    }
    h[b] = na;
  }
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
  SET_VECTOR_ELT(out, 0, cats);
  SET_VECTOR_ELT(out, 1, hna);
  UNPROTECT(3);
  return out;
}

/* Polychoric correlations of resampled replicates X0[idx[, ids[r]], ] (same
 * kernel and operation order as egk_cpu_polychoric); returns a p x p x
 * length(ids) array with unit diagonal. */
SEXP egk_cpu_polychoric_idx(SEXP X0, SEXP sN0, SEXP sp, SEXP idx, SEXP sN, SEXP ids, SEXP pi, SEXP pj,
                            SEXP empty_method, SEXP empty_value, SEXP precise, SEXP tol,
                            SEXP max_iter, SEXP threads) {
  int N0 = Rf_asInteger(sN0), p = Rf_asInteger(sp), N = Rf_asInteger(sN);
  int B = Rf_length(ids), np = Rf_length(pi);
  SEXP R = PROTECT(Rf_alloc3DArray(REALSXP, p, p, B));
  double *Rp = REAL(R);
  long pp = (long) p * p;
  for (int b = 0; b < B; b++)
    for (long k = 0; k < pp; k++) Rp[b * pp + k] = (k % (p + 1) == 0) ? 1.0 : 0.0;
  const int *x = INTEGER(X0), *ix = INTEGER(idx), *idp = INTEGER(ids), *ip = INTEGER(pi), *jp = INTEGER(pj);
  int em = Rf_asInteger(empty_method), pr = Rf_asInteger(precise), mi = Rf_asInteger(max_iter);
  double ev = Rf_asReal(empty_value), tl = Rf_asReal(tol);
  long total = (long) B * np;
  int isa = pr ? 0 : egk_simd_isa();
  if (isa) {
    poly_ctx cx = {x, ix, N0, N, p, ip, jp, np, idp};
    egk_poly_src src = {tab_idx, &cx, em, ev, tl, mi};
    poly_engine_run(&src, total, isa, nthreads_of(threads), Rp, p, np, ip, jp, NULL);
    UNPROTECT(1);
    return R;
  }
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads_of(threads)) schedule(dynamic, 64)
#endif
  for (long t = 0; t < total; t++) {
    int b = (int) (t / np), q = (int) (t % np);
    int i = ip[q], j = jp[q];
    const int *rows = ix + (long) (idp[b] - 1) * N;
    const int *xi = x + (long) i * N0, *xj = x + (long) j * N0;
    int jfm[EGK_CUT * EGK_CUT];
    for (int k = 0; k < EGK_CUT * EGK_CUT; k++) jfm[k] = 0;
    int missing = 0;
    for (int k = 0; k < N; k++) {
      int r = rows[k] - 1, a = xi[r], c = xj[r];
      if (a != EGK_MISSING && c != EGK_MISSING) jfm[a * EGK_CUT + c]++;
      else missing++;
    }
    double r = egk_polychoric_counts(jfm, N, missing, em, ev, pr, tl, mi);
    Rp[(long) b * pp + i + (long) j * p] = r;
    Rp[(long) b * pp + j + (long) i * p] = r;
  }
  UNPROTECT(1);
  return R;
}

/* lambda.max = max(abs(S[, , b] - diag(p))) for every slice (EGAnet's lambda path) */
SEXP egk_cpu_lambda_max(SEXP S, SEXP sp, SEXP sB) {
  int p = Rf_asInteger(sp), B = Rf_asInteger(sB);
  SEXP out = PROTECT(Rf_allocVector(REALSXP, B));
  const double *s = REAL(S);
  for (int b = 0; b < B; b++) {
    const double *m = s + (long) b * p * p;
    double mx = R_NegInf;
    int nan = 0;
    for (int j = 0; j < p; j++)
      for (int i = 0; i < p; i++) {
        double v = fabs(i == j ? m[i + (long) j * p] - 1.0 : m[i + (long) j * p]);
        if (ISNAN(v)) nan = 1; else if (v > mx) mx = v;
      }
    REAL(out)[b] = nan ? NA_REAL : mx;
  }
  UNPROTECT(1);
  return out;
}

/* Sufficient test of positive definiteness, lambda_min(A) > eps (eps =
 * DBL_EPSILON, EGAnet's is_positive_definite), for the slices ids of a
 * p x p x B array.  Floating-point Cholesky of A - (eps + c) I with
 * c = 1e-9 * trace(A): by Rump (2006, BIT 46:433-452, Thm 2.3/Cor 2.4) a
 * completed Cholesky of a floating-point symmetric M proves lambda_min(M) >=
 * -gamma_{p+1} trace(M) / (1 - gamma_{p+1}), gamma_k = k u / (1 - k u);
 * c exceeds that bound plus the rounding of the shift by orders of magnitude
 * for any p < 1e6, so 1 means lambda_min(A) > eps + c / 2 for certain.
 * 0 means "not certified" (the caller decides with an eigen solver). */
SEXP egk_cpu_pd_cert(SEXP A, SEXP sp, SEXP ids, SEXP threads) {
  int p = Rf_asInteger(sp), B = Rf_length(ids);
  SEXP out = PROTECT(Rf_allocVector(INTSXP, B));
  int *o = INTEGER(out);
  const double *a = REAL(A);
  const int *id = INTEGER(ids);
  int nt = nthreads_of(threads);
  double **bufs = (double **) R_alloc((size_t) nt, sizeof(double *));
  for (int t = 0; t < nt; t++) bufs[t] = (double *) R_alloc((size_t) p * p + 1, sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 8)
#endif
  for (int r = 0; r < B; r++) {
#ifdef _OPENMP
    double *L = bufs[omp_get_thread_num()];
#else
    double *L = bufs[0];
#endif
    const double *m = a + (long) (id[r] - 1) * p * p;
    double tr = 0.0;
    int ok = 1;
    for (int i = 0; i < p; i++) {
      double d = m[i + (long) i * p];
      if (!(d > 0) || !R_FINITE(d)) ok = 0;
      tr += d;
    }
    for (long k = 0; ok && k < (long) p * p; k++) if (!R_FINITE(m[k])) ok = 0;
    if (ok) {
      double shift = DBL_EPSILON + 1e-9 * tr;
      /* lower triangle, column-major, right-looking Cholesky */
      for (int j = 0; j < p && ok; j++)
        for (int i = j; i < p; i++) L[i + (long) j * p] = m[i + (long) j * p] - (i == j ? shift : 0.0);
      for (int j = 0; ok && j < p; j++) {
        double d = L[j + (long) j * p];
        for (int k = 0; k < j; k++) d -= L[j + (long) k * p] * L[j + (long) k * p];
        if (!(d > 0)) { ok = 0; break; }
        d = sqrt(d);
        L[j + (long) j * p] = d;
        for (int i = j + 1; i < p; i++) {
          double s = L[i + (long) j * p];
          for (int k = 0; k < j; k++) s -= L[i + (long) k * p] * L[j + (long) k * p];
          L[i + (long) j * p] = s / d;
        }
      }
    }
    o[r] = ok;
  }
  UNPROTECT(1);
  return out;
}

/* Split a p x p x B double array into a list of B matrices that share the
 * dimnames `dn`; meth: NULL or a list of B "methods" attributes. */
SEXP egk_split_slices(SEXP A, SEXP dn, SEXP meth) {
  SEXP d = Rf_getAttrib(A, R_DimSymbol);
  int p = INTEGER(d)[0], q = INTEGER(d)[1], B = Rf_length(d) > 2 ? INTEGER(d)[2] : 1;
  SEXP out = PROTECT(Rf_allocVector(VECSXP, B));
  SEXP msym = Rf_install("methods");
  const double *a = REAL(A);
  size_t sz = (size_t) p * q;
  for (int b = 0; b < B; b++) {
    SEXP m = PROTECT(Rf_allocMatrix(REALSXP, p, q));
    memcpy(REAL(m), a + (size_t) b * sz, sz * sizeof(double));
    Rf_setAttrib(m, R_DimNamesSymbol, dn);
    if (!Rf_isNull(meth)) Rf_setAttrib(m, msym, VECTOR_ELT(meth, b));
    SET_VECTOR_ELT(out, b, m);
    UNPROTECT(1);
  }
  UNPROTECT(1);
  return out;
}

/* Eigenvalues of the slices ids of a p x p x B array exactly as R's
 * eigen(x, symmetric = TRUE, only.values = TRUE) computes them (La_rs:
 * LAPACK dsyevr, jobz "N", range "A", uplo "L", abstol 0, on a copy, with
 * the optimal workspace from a size query), returned as a 2 x length(ids)
 * matrix of (smallest eigenvalue, largest absolute eigenvalue); NA for a
 * slice with non-finite entries (eigen() would stop) or a LAPACK error. */
SEXP egk_cpu_eig_minmax(SEXP A, SEXP sp, SEXP ids) {
  int n = Rf_asInteger(sp), B = Rf_length(ids);
  SEXP out = PROTECT(Rf_allocMatrix(REALSXP, 2, B));
  double *o = REAL(out);
  const double *a = REAL(A);
  const int *id = INTEGER(ids);
  double *rx = (double *) R_alloc((size_t) n * n + 1, sizeof(double));
  double *val = (double *) R_alloc((size_t) n + 1, sizeof(double));
  int *isuppz = (int *) R_alloc(2 * (size_t) n + 2, sizeof(int));
  char jobv[2] = "N", range[2] = "A", uplo[2] = "L";
  double vl = 0.0, vu = 0.0, abstol = 0.0, tmp;
  int il = 0, iu = 0, m, info = 0, lwork = -1, liwork = -1, itmp;
  double *rz = NULL;
  F77_CALL(dsyevr)(jobv, range, uplo, &n, rx, &n, &vl, &vu, &il, &iu, &abstol, &m, val, rz, &n, isuppz,
                   &tmp, &lwork, &itmp, &liwork, &info FCONE FCONE FCONE);
  if (info != 0) Rf_error("error code %d from Lapack routine 'dsyevr'", info);
  lwork = (int) tmp; liwork = itmp;
  double *work = (double *) R_alloc((size_t) lwork, sizeof(double));
  int *iwork = (int *) R_alloc((size_t) liwork, sizeof(int));
  for (int r = 0; r < B; r++) {
    const double *x = a + (long) (id[r] - 1) * n * n;
    int fin = 1;
    for (long k = 0; k < (long) n * n; k++) if (!R_FINITE(x[k])) { fin = 0; break; }
    if (!fin) { o[2 * r] = NA_REAL; o[2 * r + 1] = NA_REAL; continue; }
    memcpy(rx, x, sizeof(double) * (size_t) n * n);
    info = 0;
    F77_CALL(dsyevr)(jobv, range, uplo, &n, rx, &n, &vl, &vu, &il, &iu, &abstol, &m, val, rz, &n, isuppz,
                     work, &lwork, iwork, &liwork, &info FCONE FCONE FCONE);
    if (info != 0) { o[2 * r] = NA_REAL; o[2 * r + 1] = NA_REAL; continue; }
    double mx = 0.0;
    for (int k = 0; k < n; k++) { double v = fabs(val[k]); if (v > mx) mx = v; }
    o[2 * r] = val[0];
    o[2 * r + 1] = mx;
  }
  UNPROTECT(1);
  return out;
}

/* ------------------------------------------------------------------------- */
/* EBICglasso + walktrap of a batch in a background thread, so that the R     */
/* main thread can run the Louvain unidimensionality check (igraph, R's RNG)  */
/* at the same time.  All R objects are allocated by the main thread before   */
/* the start; the worker touches only their data pointers.                    */
/* ------------------------------------------------------------------------- */
#include <pthread.h>

typedef struct {
  int B, p, nl, ng, ru, mi, ip, cd, steps, nt, walk;
  const double *S, *lam, *gam;
  double n, tol;
  double *lik, *E, *net, *info, *Q;
  int *memb;
  egk_ws_pool pool;
  pthread_t th;
  int running, joined;
  SEXP keep; /* list of inputs and outputs, preserved while the job lives */
} egk_job;

static void *egk_job_run(void *arg) {
  egk_job *J = (egk_job *) arg;
  size_t nd = (size_t) gl_scratch_doubles(J->p, J->ng);
  long pp = (long) J->p * J->p;
#ifdef _OPENMP
#pragma omp parallel for num_threads(J->nt) schedule(dynamic, 4)
#endif
  for (int b = 0; b < J->B; b++) {
    egk_pool_bind(&J->pool);
    EGK_LOCAL(double, scr, nd);
    egk_ebicglasso(J->p, J->S + (long) b * pp, J->n, J->lam + (long) b * J->nl, J->nl, J->tol, J->ru, J->mi,
                   J->ip, J->cd, J->ng, J->gam, J->lik + (long) b * J->nl, J->E + (long) b * J->nl,
                   J->net + (long) b * pp, J->info + (long) b * 4, scr);
    EGK_RELEASE(scr);
  }
  if (J->walk) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(J->nt) schedule(dynamic, 16)
#endif
    for (int b = 0; b < J->B; b++) {
      egk_pool_bind(&J->pool);
      J->Q[b] = egk_walktrap(J->p, J->net + (long) b * pp, J->steps, J->memb + (long) b * J->p);
    }
  }
  return NULL;
}

static void egk_job_join(egk_job *J) {
  if (J->running && !J->joined) { pthread_join(J->th, NULL); J->joined = 1; }
}

static void egk_job_finalize(SEXP ptr) {
  egk_job *J = (egk_job *) R_ExternalPtrAddr(ptr);
  if (!J) return;
  egk_job_join(J);
  egk_pool_free(&J->pool);
  if (J->keep) R_ReleaseObject(J->keep);
  free(J);
  R_ClearExternalPtr(ptr);
}

/* Start: same arguments as egk_cpu_ebicglasso plus walktrap steps (NA: no
 * walktrap). Returns an external pointer; egk_job_wait() gives
 * list(lik, E, net, info, membership, modularity). */
SEXP egk_cpu_glwt_start(SEXP sB, SEXP sp, SEXP S, SEXP sn, SEXP lambda, SEXP snl, SEXP tol,
                        SEXP rule, SEXP maxit, SEXP ipen, SEXP count_diag, SEXP gammas, SEXP threads,
                        SEXP steps) {
  int B = Rf_asInteger(sB), p = Rf_asInteger(sp), nl = Rf_asInteger(snl), ng = Rf_length(gammas);
  if (ng < 1 || ng > EGK_MAXG) Rf_error("between 1 and %d gamma values are supported", EGK_MAXG);
  egk_job *J = (egk_job *) calloc(1, sizeof(egk_job));
  if (!J) Rf_error("cannot allocate job");
  SEXP ptr = PROTECT(R_MakeExternalPtr(J, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(ptr, egk_job_finalize, TRUE);
  SEXP keep = PROTECT(Rf_allocVector(VECSXP, 9));
  SET_VECTOR_ELT(keep, 0, S); SET_VECTOR_ELT(keep, 1, lambda); SET_VECTOR_ELT(keep, 2, gammas);
  SEXP lik = Rf_allocMatrix(REALSXP, nl, B); SET_VECTOR_ELT(keep, 3, lik);
  SEXP E = Rf_allocMatrix(REALSXP, nl, B); SET_VECTOR_ELT(keep, 4, E);
  SEXP net = Rf_alloc3DArray(REALSXP, p, p, B); SET_VECTOR_ELT(keep, 5, net);
  SEXP info = Rf_allocMatrix(REALSXP, 4, B); SET_VECTOR_ELT(keep, 6, info);
  int walk = Rf_asInteger(steps) != NA_INTEGER;
  SEXP memb = Rf_allocVector(INTSXP, walk ? (R_xlen_t) B * p : 0); SET_VECTOR_ELT(keep, 7, memb);
  SEXP Q = Rf_allocVector(REALSXP, walk ? B : 0); SET_VECTOR_ELT(keep, 8, Q);
  R_PreserveObject(keep);
  J->keep = keep;
  J->B = B; J->p = p; J->nl = nl; J->ng = ng;
  J->S = REAL(S); J->lam = REAL(lambda); J->gam = REAL(gammas);
  J->n = Rf_asReal(sn); J->tol = Rf_asReal(tol);
  J->ru = Rf_asInteger(rule); J->mi = Rf_asInteger(maxit); J->ip = Rf_asInteger(ipen); J->cd = Rf_asInteger(count_diag);
  J->nt = nthreads_of(threads); J->walk = walk;
  if (J->nt > B) J->nt = B > 0 ? B : 1; J->steps = walk ? Rf_asInteger(steps) : 0;
  J->lik = REAL(lik); J->E = REAL(E); J->net = REAL(net); J->info = REAL(info);
  J->memb = INTEGER(memb); J->Q = REAL(Q);
  J->pool = egk_pool_new(J->nt, p);  /* R error on failure, before any thread exists */
  if (pthread_create(&J->th, NULL, egk_job_run, J) != 0) {
    /* no thread: run in the calling thread */
    egk_job_run(J);
  } else J->running = 1;
  UNPROTECT(2);
  return ptr;
}

SEXP egk_cpu_glwt_wait(SEXP ptr) {
  egk_job *J = (egk_job *) R_ExternalPtrAddr(ptr);
  if (!J) Rf_error("invalid job");
  egk_job_join(J);
  int ovf = 0;
  for (int t = 0; t < J->pool.n; t++) ovf |= J->pool.ws[t].overflow;
  if (ovf) Rf_error("internal error: kernel workspace overflow (please report)");
  SEXP keep = J->keep;
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 6));
  for (int k = 0; k < 6; k++) SET_VECTOR_ELT(out, k, VECTOR_ELT(keep, 3 + k));
  UNPROTECT(1);
  return out;
}

/* egk_libm_check(n): TRUE when libm's exp and log return bitwise the values
 * of the glibc port used by the GPU kernels (egk_libm.h) on n arguments of
 * each function, drawn over every code path (main, near 1, tiny, huge,
 * subnormal, over/underflow, specials). xorshift64 stream, fixed seed. */
static inline unsigned long long egk_lc_xr(unsigned long long *s) {
  *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s;
}
static inline double egk_lc_u(unsigned long long *s) { return (double) (egk_lc_xr(s) >> 11) * 0x1.0p-53; }
static double egk_lc_arg(unsigned long long *s, int fn, long t) {
  unsigned long long b; double x;
  int m = (int) (t % 10);
  if (fn == 0) {
    switch (m) {
    case 0: b = egk_lc_xr(s); memcpy(&x, &b, 8); return x;
    case 1: return -40 * egk_lc_u(s);
    case 2: return -745 * egk_lc_u(s) + 5 * egk_lc_u(s);
    case 3: return (egk_lc_u(s) - 0.5) * 1e-3;
    case 4: return (egk_lc_u(s) - 0.5) * 1420;
    case 5: return -2 * egk_lc_u(s);
    case 6: return -708 - 40 * egk_lc_u(s);
    case 7: return 700 + 12 * egk_lc_u(s);
    case 8: return ldexp(egk_lc_u(s) - 0.5, -50 - (int) (egk_lc_xr(s) % 30));
    default: return (egk_lc_u(s) - 0.5) * 2100;
    }
  }
  switch (m) {
  case 0: b = egk_lc_xr(s); memcpy(&x, &b, 8); return x;
  case 1: return egk_lc_u(s);
  case 2: return exp(-745 * egk_lc_u(s));
  case 3: return 1.0 + (egk_lc_u(s) - 0.5) * 0.3;
  case 4: return egk_lc_u(s) * 1e-3;
  case 5: return 1e300 * egk_lc_u(s);
  case 6: return 1.0 + (egk_lc_u(s) - 0.5) * 0.14;
  case 7: return 1.0 + (egk_lc_u(s) - 0.5) * ldexp(1, -(int) (egk_lc_xr(s) % 50));
  case 8: b = egk_lc_xr(s) & 0x000fffffffffffffULL; memcpy(&x, &b, 8); return x;
  default: return 1e-300 * egk_lc_u(s);
  }
}
static int egk_lc_same(double a, double b) { return memcmp(&a, &b, 8) == 0 || (a != a && b != b); }

SEXP egk_libm_check(SEXP sn) {
  long n = (long) Rf_asInteger(sn);
  int ok = 1;
  const double sp[] = {0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, NAN, 0x1p-1074, 0x1p-1022, 709.78,
                       709.79, -745.13, -745.14, 1024, -1024, 0x1p-54, -0x1p-54, 0x1p-55, 512, -512};
  for (unsigned k = 0; k < sizeof sp / sizeof sp[0]; k++)
    ok &= egk_lc_same(exp(sp[k]), egk_lm_exp(sp[k])) & egk_lc_same(log(sp[k]), egk_lm_log(sp[k]));
  for (int fn = 0; fn < 2 && ok; fn++) {
    unsigned long long s = 0x9E3779B97F4A7C15ULL ^ (unsigned long long) (fn + 1);
    for (long t = 0; t < n && ok; t++) {
      double x = egk_lc_arg(&s, fn, t);
      ok = fn ? egk_lc_same(log(x), egk_lm_log(x)) : egk_lc_same(exp(x), egk_lm_exp(x));
    }
  }
  return Rf_ScalarLogical(ok);
}

/* egk_cpu_libm(x, fn): the port itself on the CPU (fn 0 = exp, 1 = log), for tests */
SEXP egk_cpu_libm(SEXP x, SEXP fn) {
  R_xlen_t n = XLENGTH(x);
  SEXP out = PROTECT(Rf_allocVector(REALSXP, n));
  int f = Rf_asInteger(fn);
  for (R_xlen_t i = 0; i < n; i++) REAL(out)[i] = f ? egk_lm_log(REAL(x)[i]) : egk_lm_exp(REAL(x)[i]);
  UNPROTECT(1);
  return out;
}

/* ------------------------------------------------------------------------- */
/* Heterogeneous CPU + GPU execution with a shared dynamic work queue.        */
/* ------------------------------------------------------------------------- */
/* Every task (a polychoric item pair of a replicate, or the EBICglasso path
 * of a replicate) is a pure function of its inputs, and the GPU kernels run
 * exactly the operations of the CPU code (same source; exp/log through the
 * glibc port, egk_libm.h), so which device computes a task does not change a
 * bit of its result. The tasks are handed out in contiguous ranges from one
 * counter: a GPU worker thread takes ranges whose size follows the measured
 * throughputs (guided: its fair share of what remains, at most gmax), the
 * CPU threads take ranges of cchunk. A GPU failure stops the GPU worker; its
 * unfinished range is then computed by the CPU (mode 2) or reported (mode 1).
 * mode: 0 = CPU only, 1 = GPU only, 2 = both. */
#include <time.h>
int egpu_c_ready(void);
int egpu_c_bind(void);
int egpu_c_alloc(unsigned long long *d, size_t bytes);
int egpu_c_free(unsigned long long d);
int egpu_c_htod(unsigned long long d, const void *src, size_t bytes);
int egpu_c_dtoh(void *dst, unsigned long long d, size_t bytes);
int egpu_c_launch(void *fn, unsigned int grid, unsigned int block, void **params);
const char *egpu_c_errstr(int r);
void *egpu_c_function(SEXP module, const char *name);

static double het_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

typedef struct {
  pthread_mutex_t mu;
  long total, next;
  long gmax, gmin, cchunk;
  double gshare0;
  int cpu_on;
  long done_g, done_c;
  double time_g, time_c;
  long fail_t0, fail_n; /* range the GPU took but did not finish */
  int gpu_err;
  const char *gpu_where;
} het_q;

static void het_init(het_q *q, long total, SEXP tune, int cpu_on) {
  memset(q, 0, sizeof *q);
  pthread_mutex_init(&q->mu, NULL);
  q->total = total;
  const double *tp = REAL(tune);
  q->gmax = (long) tp[0]; q->gmin = (long) tp[1]; q->cchunk = (long) tp[2]; q->gshare0 = tp[3];
  if (q->gmax < 1) q->gmax = 1;
  if (q->gmin < 1) q->gmin = 1;
  if (q->cchunk < 1) q->cchunk = 1;
  q->cpu_on = cpu_on;
}

/* next range for the GPU (gpu = 1) or the CPU team; returns its length (0: none left) */
static long het_grab(het_q *q, int gpu, long *start) {
  pthread_mutex_lock(&q->mu);
  long rem = q->total - q->next, n = 0;
  if (rem > 0) {
    if (!gpu) n = q->cchunk < rem ? q->cchunk : rem;
    else if (!q->cpu_on) n = q->gmax < rem ? q->gmax : rem;
    else {
      double share = q->gshare0;
      if (q->done_g > 0 && q->done_c > 0 && q->time_g > 0 && q->time_c > 0) {
        double rg = q->done_g / q->time_g, rc = q->done_c / q->time_c;
        share = rg / (rg + rc);
      }
      n = (long) ((double) rem * share);
      if (n > q->gmax) n = q->gmax;
      if (n < q->gmin) n = 0; /* not worth a launch: the CPU finishes the rest */
    }
  }
  *start = q->next;
  q->next += n;
  pthread_mutex_unlock(&q->mu);
  return n;
}

static void het_done(het_q *q, int gpu, long n, double dt) {
  pthread_mutex_lock(&q->mu);
  if (gpu) { q->done_g += n; q->time_g += dt; } else { q->done_c += n; q->time_c += dt; }
  pthread_mutex_unlock(&q->mu);
}

static SEXP het_stats(het_q *q) {
  SEXP st = PROTECT(Rf_allocVector(REALSXP, 5));
  REAL(st)[0] = (double) q->done_g; REAL(st)[1] = (double) q->done_c;
  REAL(st)[2] = q->time_g; REAL(st)[3] = q->time_c; REAL(st)[4] = (double) q->gpu_err;
  UNPROTECT(1);
  return st;
}

/* ---- polychoric ----------------------------------------------------------- */
typedef struct {
  het_q *q;
  void *fn;
  int dense, N0, N, p, np, Bd, em, precise, mi;
  double ev, tol;
  const int *X, *idx, *ids, *ip, *jp;
  long nX, nidx, nids;
  double *out;
} het_poly;

static void *het_poly_gpu(void *arg) {
  het_poly *H = (het_poly *) arg;
  het_q *q = H->q;
  unsigned long long dX = 0, didx = 0, dids = 0, dpi = 0, dpj = 0, dout = 0;
  int r;
  long start = 0, n = 0;
  const char *where = "binding the context";
  if ((r = egpu_c_bind()) != 0) goto fail;
  where = "device memory";
  if ((r = egpu_c_alloc(&dX, sizeof(int) * (size_t) H->nX)) || (r = egpu_c_htod(dX, H->X, sizeof(int) * (size_t) H->nX)) ||
      (r = egpu_c_alloc(&didx, sizeof(int) * (size_t) (H->nidx ? H->nidx : 1))) ||
      (r = egpu_c_htod(didx, H->idx, sizeof(int) * (size_t) H->nidx)) ||
      (r = egpu_c_alloc(&dids, sizeof(int) * (size_t) (H->nids ? H->nids : 1))) ||
      (r = egpu_c_htod(dids, H->ids, sizeof(int) * (size_t) H->nids)) ||
      (r = egpu_c_alloc(&dpi, sizeof(int) * (size_t) H->np)) || (r = egpu_c_htod(dpi, H->ip, sizeof(int) * (size_t) H->np)) ||
      (r = egpu_c_alloc(&dpj, sizeof(int) * (size_t) H->np)) || (r = egpu_c_htod(dpj, H->jp, sizeof(int) * (size_t) H->np)) ||
      (r = egpu_c_alloc(&dout, sizeof(double) * (size_t) q->gmax)))
    goto fail;
  for (;;) {
    n = het_grab(q, 1, &start);
    if (n <= 0) break;
    double t0 = het_now();
    long long tt0 = start;
    int cnt = (int) n;
    void *params[] = {&tt0, &cnt, &H->dense, &H->N0, &H->N, &H->p, &dX, &didx, &dids, &H->np, &dpi, &dpj,
                      &H->em, &H->ev, &H->precise, &H->tol, &H->mi, &dout};
    where = "polychoric kernel";
    if ((r = egpu_c_launch(H->fn, (unsigned) ((n + 63) / 64), 64, params)) != 0) goto fail;
    where = "copy to host";
    if ((r = egpu_c_dtoh(H->out + start, dout, sizeof(double) * (size_t) n)) != 0) goto fail;
    het_done(q, 1, n, het_now() - t0);
    n = 0;
  }
  r = 0;
fail:
  if (r) {
    pthread_mutex_lock(&q->mu);
    q->gpu_err = r; q->gpu_where = where;
    q->fail_t0 = start; q->fail_n = n;
    pthread_mutex_unlock(&q->mu);
  }
  egpu_c_free(dX); egpu_c_free(didx); egpu_c_free(dids); egpu_c_free(dpi); egpu_c_free(dpj); egpu_c_free(dout);
  return NULL;
}

/* CPU part of a task range [a, b): the SIMD engine or the scalar kernel */
static void het_poly_cpu_range(const egk_poly_src *src, long a, long b, double *out, int isa, int nt, int precise) {
  const long CH = 256;
  long nch = (b - a + CH - 1) / CH;
  int K = isa == 2 ? 16 : 8;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
  for (long c = 0; c < nch; c++) {
    long s = a + c * CH, e = s + CH < b ? s + CH : b;
    if (isa) egk_poly_engine(src, s, e, out, K, isa);
    else {
      for (long t = s; t < e; t++) {
        int jfm[EGK_CUT * EGK_CUT], N = 0, missing = 0;
        src->table(src, t, jfm, &N, &missing);
        out[t] = N < 0 ? EGK_NAN : egk_polychoric_counts(jfm, N, missing, src->em, src->ev, precise, src->tol,
                                                          src->max_iter);
      }
    }
  }
}

/* egk_het_polychoric(module, mode, dense, X, N0, p, idx, N, ids, pi, pj, em, ev, precise, tol,
 *                    max_iter, threads, tune = c(gmax, gmin, cchunk, gshare0))
 * dense = 1: X is N x p x B (missing 99; ids, idx unused, B = length(X) / (N p));
 * dense = 0: replicate r is X[idx[, ids[r]], ] with X an N0 x p matrix.
 * Returns list(p x p x B array with unit diagonal, stats c(gpu tasks, cpu tasks,
 * gpu seconds, cpu seconds, gpu error code)). */
SEXP egk_het_polychoric(SEXP module, SEXP smode, SEXP sdense, SEXP X, SEXP sN0, SEXP sp, SEXP idx, SEXP sN,
                        SEXP ids, SEXP pi, SEXP pj, SEXP sem, SEXP sev, SEXP sprecise, SEXP stol,
                        SEXP smaxit, SEXP threads, SEXP tune) {
  int mode = Rf_asInteger(smode), dense = Rf_asInteger(sdense);
  int N0 = Rf_asInteger(sN0), p = Rf_asInteger(sp), N = Rf_asInteger(sN), np = Rf_length(pi);
  int B = dense ? (int) (XLENGTH(X) / ((R_xlen_t) N * p)) : Rf_length(ids);
  int precise = Rf_asInteger(sprecise);
  long total = (long) B * np;
  SEXP R = PROTECT(Rf_alloc3DArray(REALSXP, p, p, B));
  double *Rp = REAL(R);
  long pp = (long) p * p;
  for (int b = 0; b < B; b++)
    for (long k = 0; k < pp; k++) Rp[b * pp + k] = (k % (p + 1) == 0) ? 1.0 : 0.0;
  double *out = (double *) R_alloc((size_t) (total > 0 ? total : 1), sizeof(double));
  het_q q;
  het_init(&q, total, tune, mode != 1);
  poly_ctx cx = {INTEGER(X), dense ? NULL : INTEGER(idx), dense ? N : N0, N, p, INTEGER(pi), INTEGER(pj), np,
                 dense ? NULL : INTEGER(ids)};
  egk_poly_src src = {dense ? tab_dense : tab_idx, &cx, Rf_asInteger(sem), Rf_asReal(sev), Rf_asReal(stol),
                      Rf_asInteger(smaxit)};
  int isa = precise ? 0 : egk_simd_isa();
  int nt = nthreads_of(threads);
  het_poly H = {&q, NULL, dense, dense ? N : N0, N, p, np, B, src.em, precise, src.max_iter, src.ev, src.tol,
                INTEGER(X), dense ? NULL : INTEGER(idx), dense ? NULL : INTEGER(ids), INTEGER(pi), INTEGER(pj),
                (long) XLENGTH(X), dense ? 0 : (long) XLENGTH(idx), dense ? 0 : (long) XLENGTH(ids), out};
  pthread_t th;
  int gpu_thread = 0;
  if (mode != 0 && total > 0) {
    if (!egpu_c_ready()) Rf_error("CUDA bridge not initialised");
    H.fn = egpu_c_function(module, "k_poly_tasks");
    if (pthread_create(&th, NULL, het_poly_gpu, &H) == 0) gpu_thread = 1;
    else if (mode == 1) Rf_error("cannot start the GPU worker thread");
  }
  if (mode != 1) {
    /* one CPU thread is left to the GPU worker (it spins in cuCtxSynchronize) */
    int ntc = gpu_thread && nt > 1 ? nt - 1 : nt;
    long a;
    for (;;) {
      long n = het_grab(&q, 0, &a);
      if (n <= 0) break;
      double t0 = het_now();
      het_poly_cpu_range(&src, a, a + n, out, isa, ntc, precise);
      het_done(&q, 0, n, het_now() - t0);
    }
  }
  if (gpu_thread) pthread_join(th, NULL);
  if (q.gpu_err) {
    if (mode == 1) {
      pthread_mutex_destroy(&q.mu);
      Rf_error("CUDA failure at %s: %d (%s)", q.gpu_where, q.gpu_err, egpu_c_errstr(q.gpu_err));
    }
    /* mode 2: the CPU computes what the GPU left (results are the same) */
    long a = q.fail_t0, n = q.fail_n;
    if (n > 0) het_poly_cpu_range(&src, a, a + n, out, isa, nt, precise);
    long rest;
    for (;;) {
      long m = het_grab(&q, 0, &rest);
      if (m <= 0) break;
      het_poly_cpu_range(&src, rest, rest + m, out, isa, nt, precise);
    }
  }
  pthread_mutex_destroy(&q.mu);
  const int *ip = INTEGER(pi), *jp = INTEGER(pj);
  for (long t = 0; t < total; t++) {
    long b = t / np; int k = (int) (t % np);
    Rp[b * pp + ip[k] + (long) jp[k] * p] = out[t];
    Rp[b * pp + jp[k] + (long) ip[k] * p] = out[t];
  }
  SEXP res = PROTECT(Rf_allocVector(VECSXP, 2));
  SET_VECTOR_ELT(res, 0, R);
  SET_VECTOR_ELT(res, 1, het_stats(&q));
  UNPROTECT(2);
  return res;
}

/* ---- EBICglasso ----------------------------------------------------------- */
typedef struct {
  het_q *q;
  void *fn;
  int p, nl, ng, ru, mi, ip, cd;
  double n, tol;
  const double *S, *lam, *gam;
  double *lik, *E, *net, *info;
  long B;
} het_gl;

static void *het_gl_gpu(void *arg) {
  het_gl *H = (het_gl *) arg;
  het_q *q = H->q;
  long pp = (long) H->p * H->p, gmax = q->gmax;
  size_t dsz = (size_t) gl_scratch_doubles(H->p, H->ng);
  unsigned long long dS = 0, dlam = 0, dgam = 0, dlik = 0, dE = 0, dnet = 0, dinfo = 0, dscr = 0;
  int r;
  long start = 0, n = 0;
  const char *where = "binding the context";
  if ((r = egpu_c_bind()) != 0) goto fail;
  where = "device memory";
  if ((r = egpu_c_alloc(&dS, sizeof(double) * (size_t) (H->B * pp))) ||
      (r = egpu_c_htod(dS, H->S, sizeof(double) * (size_t) (H->B * pp))) ||
      (r = egpu_c_alloc(&dlam, sizeof(double) * (size_t) (H->B * H->nl))) ||
      (r = egpu_c_htod(dlam, H->lam, sizeof(double) * (size_t) (H->B * H->nl))) ||
      (r = egpu_c_alloc(&dgam, sizeof(double) * (size_t) H->ng)) ||
      (r = egpu_c_htod(dgam, H->gam, sizeof(double) * (size_t) H->ng)) ||
      (r = egpu_c_alloc(&dlik, sizeof(double) * (size_t) (gmax * H->nl))) ||
      (r = egpu_c_alloc(&dE, sizeof(double) * (size_t) (gmax * H->nl))) ||
      (r = egpu_c_alloc(&dnet, sizeof(double) * (size_t) (gmax * pp))) ||
      (r = egpu_c_alloc(&dinfo, sizeof(double) * (size_t) (gmax * 4))) ||
      (r = egpu_c_alloc(&dscr, sizeof(double) * dsz * (size_t) gmax)))
    goto fail;
  for (;;) {
    n = het_grab(q, 1, &start);
    if (n <= 0) break;
    double t0 = het_now();
    int nb = (int) n;
    unsigned long long S0 = dS + sizeof(double) * (size_t) (start * pp);
    unsigned long long l0 = dlam + sizeof(double) * (size_t) (start * H->nl);
    void *params[] = {&nb, &H->p, &S0, &H->n, &l0, &H->nl, &H->tol, &H->ru, &H->mi, &H->ip, &H->cd, &H->ng,
                      &dgam, &dlik, &dE, &dnet, &dinfo, &dscr};
    where = "EBICglasso kernel";
    if ((r = egpu_c_launch(H->fn, (unsigned) ((32L * n + 127) / 128), 128, params)) != 0) goto fail;
    where = "copy to host";
    if ((r = egpu_c_dtoh(H->lik + start * H->nl, dlik, sizeof(double) * (size_t) (n * H->nl))) ||
        (r = egpu_c_dtoh(H->E + start * H->nl, dE, sizeof(double) * (size_t) (n * H->nl))) ||
        (r = egpu_c_dtoh(H->net + start * pp, dnet, sizeof(double) * (size_t) (n * pp))) ||
        (r = egpu_c_dtoh(H->info + start * 4, dinfo, sizeof(double) * (size_t) (n * 4))))
      goto fail;
    het_done(q, 1, n, het_now() - t0);
    n = 0;
  }
  r = 0;
fail:
  if (r) {
    pthread_mutex_lock(&q->mu);
    q->gpu_err = r; q->gpu_where = where;
    q->fail_t0 = start; q->fail_n = n;
    pthread_mutex_unlock(&q->mu);
  }
  egpu_c_free(dS); egpu_c_free(dlam); egpu_c_free(dgam); egpu_c_free(dlik); egpu_c_free(dE);
  egpu_c_free(dnet); egpu_c_free(dinfo); egpu_c_free(dscr);
  return NULL;
}

static void het_gl_cpu_range(het_gl *H, egk_ws_pool *pool, long a, long b, int nt) {
  size_t nd = (size_t) gl_scratch_doubles(H->p, H->ng);
  long pp = (long) H->p * H->p;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
#endif
  for (long r = a; r < b; r++) {
    egk_pool_bind(pool);
    EGK_LOCAL(double, scr, nd);
    egk_ebicglasso(H->p, H->S + r * pp, H->n, H->lam + r * H->nl, H->nl, H->tol, H->ru, H->mi, H->ip, H->cd,
                   H->ng, H->gam, H->lik + r * H->nl, H->E + r * H->nl, H->net + r * pp, H->info + r * 4, scr);
    EGK_RELEASE(scr);
  }
}

/* egk_het_ebicglasso(module, mode, B, p, S, n, lambda, nl, tol, rule, maxit, ipen, count_diag,
 *                    gammas, threads, tune) -> list(lik, E, net, info, stats) */
SEXP egk_het_ebicglasso(SEXP module, SEXP smode, SEXP sB, SEXP sp, SEXP S, SEXP sn, SEXP lambda, SEXP snl,
                        SEXP tol, SEXP rule, SEXP maxit, SEXP ipen, SEXP count_diag, SEXP gammas,
                        SEXP threads, SEXP tune) {
  int mode = Rf_asInteger(smode);
  int B = Rf_asInteger(sB), p = Rf_asInteger(sp), nl = Rf_asInteger(snl), ng = Rf_length(gammas);
  if (ng < 1 || ng > EGK_MAXG) Rf_error("between 1 and %d gamma values are supported", EGK_MAXG);
  SEXP lik = PROTECT(Rf_allocMatrix(REALSXP, nl, B));
  SEXP E = PROTECT(Rf_allocMatrix(REALSXP, nl, B));
  SEXP net = PROTECT(Rf_alloc3DArray(REALSXP, p, p, B));
  SEXP info = PROTECT(Rf_allocMatrix(REALSXP, 4, B));
  het_q q;
  het_init(&q, B, tune, mode != 1);
  het_gl H = {&q, NULL, p, nl, ng, Rf_asInteger(rule), Rf_asInteger(maxit), Rf_asInteger(ipen),
              Rf_asInteger(count_diag), Rf_asReal(sn), Rf_asReal(tol), REAL(S), REAL(lambda), REAL(gammas),
              REAL(lik), REAL(E), REAL(net), REAL(info), B};
  int nt = nthreads_of(threads);
  if (nt > B) nt = B > 0 ? B : 1;
  egk_ws_pool pool = egk_pool_new(nt, p);
  pthread_t th;
  int gpu_thread = 0;
  if (mode != 0 && B > 0) {
    if (!egpu_c_ready()) { egk_pool_free(&pool); Rf_error("CUDA bridge not initialised"); }
    H.fn = egpu_c_function(module, "k_ebicglasso");
    if (pthread_create(&th, NULL, het_gl_gpu, &H) == 0) gpu_thread = 1;
    else if (mode == 1) { egk_pool_free(&pool); Rf_error("cannot start the GPU worker thread"); }
  }
  if (mode != 1) {
    int ntc = gpu_thread && nt > 1 ? nt - 1 : nt;
    long a;
    for (;;) {
      long n = het_grab(&q, 0, &a);
      if (n <= 0) break;
      double t0 = het_now();
      het_gl_cpu_range(&H, &pool, a, a + n, ntc);
      het_done(&q, 0, n, het_now() - t0);
    }
  }
  if (gpu_thread) pthread_join(th, NULL);
  if (q.gpu_err && mode == 1) {
    egk_pool_free(&pool);
    pthread_mutex_destroy(&q.mu);
    Rf_error("CUDA failure at %s: %d (%s)", q.gpu_where, q.gpu_err, egpu_c_errstr(q.gpu_err));
  }
  if (q.gpu_err) {
    if (q.fail_n > 0) het_gl_cpu_range(&H, &pool, q.fail_t0, q.fail_t0 + q.fail_n, nt);
    long a;
    for (;;) {
      long m = het_grab(&q, 0, &a);
      if (m <= 0) break;
      het_gl_cpu_range(&H, &pool, a, a + m, nt);
    }
  }
  pthread_mutex_destroy(&q.mu);
  SEXP res = PROTECT(Rf_allocVector(VECSXP, 5));
  SET_VECTOR_ELT(res, 0, lik);
  SET_VECTOR_ELT(res, 1, E);
  SET_VECTOR_ELT(res, 2, net);
  SET_VECTOR_ELT(res, 3, info);
  SET_VECTOR_ELT(res, 4, het_stats(&q));
  egk_pool_finish(&pool);
  UNPROTECT(5);
  return res;
}
