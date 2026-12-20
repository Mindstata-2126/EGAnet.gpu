/* SIMD polychoric engine (egk_simd.c) */
#ifndef EGK_SIMD_H
#define EGK_SIMD_H
#define EGK_POLY_KMAX 16
/* A source of polychoric tasks: table(src, t, jfm, &N, &missing) fills the
 * EGK_CUT x EGK_CUT table of task t (N < 0: undefined, result NaN). */
typedef struct egk_poly_src {
  void (*table)(const struct egk_poly_src *src, long t, int *jfm, int *N, int *missing);
  const void *ctx;
  int em;
  double ev, tol;
  int max_iter;
} egk_poly_src;
int egk_simd_isa(void);
int egk_simd_hw(void);
void egk_poly_engine(const egk_poly_src *src, long t0, long t1, double *out, int K, int isa);
/* glasso helpers (CPU) */
void egk_gl_nzmv(int p, const double *W, const double *beta, const int *nz, int nnz, double *acc, int isa);
void egk_gl_axpy(int p, double d, const double *v, double *r, int isa);
int egk_gl_isa(void);
#endif
