/*
 * EGAnet.gpu shared numerical kernels.
 *
 * This single source is compiled twice:
 *   - by the C compiler into the package library (CPU path, src/egk_cpu.c);
 *   - at run time by NVRTC into a CUDA module (GPU path, one thread per task).
 * Keeping one source guarantees that the CPU fallback and the GPU path run the
 * very same floating-point operations (NVRTC is invoked with --fmad=false so
 * that no fused multiply-adds are introduced).
 *
 * Contents
 *   1. Polychoric correlation of one item pair: faithful port of EGAnet 2.4.1
 *      src/polychoric_matrix.c (Beasley-Springer-Moro quantiles, 5-point
 *      Drezner-Wesolowsky bivariate normal CDF, Brent minimisation), plus an
 *      optional high-precision mode (Wichura AS241 quantiles, angular quadrature).
 *   2. (Graphical lasso path + EBIC selection: separate file egk_glasso.h,
 *      a clean-room implementation of Friedman, Hastie & Tibshirani (2008).)
 *   3. Walktrap community detection: line-by-line port of igraph's walktrap
 *      (Pons & Latapy; igraph 2.x src/community/walktrap): same graph
 *      construction, neighbour lists, heap (hence tie-breaking), lazy
 *      exact/approximate delta-sigma updates, random-walk summation order
 *      and max-modularity cut.
 *   4. TEFI (Von Neumann entropy fit index) as in EGAnet:::tefi_standard.
 *
 * Matrices are column-major (R layout), indices are 0-based.
 */
#ifndef EGAKERNELS_H
#define EGAKERNELS_H

#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define EGK_DEV __device__ static __forceinline__
#define EGK_INF (__longlong_as_double(0x7ff0000000000000ULL))
#define EGK_NAN (__longlong_as_double(0x7ff8000000000000ULL))
/* exp/log: by default the port of glibc's (egk_libm.h, pasted before this
 * file), so that GPU and CPU agree bitwise; -DEGK_CUDA_LIBM selects CUDA's
 * own functions (option EGAnet.gpu.gpu_libm = "cuda", results of <= 0.3.0) */
#ifdef EGK_CUDA_LIBM
#define EGK_EXP(x) exp(x)
#define EGK_LOG(x) log(x)
#else
#define EGK_EXP(x) egk_lm_exp(x)
#define EGK_LOG(x) egk_lm_log(x)
#endif
#else
#include <math.h>
#define EGK_DEV static inline
#define EGK_INF (INFINITY)
#define EGK_NAN (NAN)
#define EGK_EXP(x) exp(x)
#define EGK_LOG(x) log(x)
#endif

/* Work arrays whose size depends on the number of variables.
 *   GPU (NVRTC): fixed-size per-thread arrays; the module is compiled for the
 *     actual p via -DEGK_MAXP=p, so EGK_CAP(n) is the compile-time EGK_MAXP.
 *   CPU (EGK_CPU_WORKSPACE): arrays are carved from a per-thread workspace
 *     (src/egk_cpu.c) sized from the actual p, so there is no limit on p.
 *     EGK_RELEASE(first) returns everything allocated since `first` (LIFO);
 *     it must be called on every exit path of the allocating function. */
#ifdef EGK_CPU_WORKSPACE
#include <stddef.h>
void *egk_ws_alloc(size_t bytes);
void egk_ws_release(void *mark);
#define EGK_CAP(n) (n)
#define EGK_LOCAL(T, name, count) T *name = (T *) egk_ws_alloc(sizeof(T) * (size_t) (count))
#define EGK_RELEASE(first) egk_ws_release((void *) (first))
#elif defined(EGK_GPU_WORKSPACE)
/* GPU with large p: per-thread fixed-size arrays would exceed the per-thread
 * local memory limit, so each thread gets a block of `egk_g_ws_stride` bytes
 * of global memory (bound by the host before the launch, see egpu_launch).
 * The first 16 bytes of a block hold the bump offset and an overflow flag. */
extern "C" {
__device__ char *egk_g_ws;
__device__ unsigned long long egk_g_ws_stride;
}
__device__ static __forceinline__ char *egk_ws_block() {
  unsigned long long t = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
  return egk_g_ws + t * egk_g_ws_stride;
}
__device__ static __forceinline__ void *egk_ws_alloc(unsigned long long bytes) {
  char *blk = egk_ws_block();
  unsigned long long *hdr = (unsigned long long *) blk;
  unsigned long long need = (bytes + 15) / 16 * 16;
  if (16 + hdr[0] + need > egk_g_ws_stride) { hdr[1] = 1; return blk + 16; }
  void *ptr = blk + 16 + hdr[0];
  hdr[0] += need;
  return ptr;
}
__device__ static __forceinline__ void egk_ws_release(void *mark) {
  char *blk = egk_ws_block(), *m = (char *) mark;
  unsigned long long *hdr = (unsigned long long *) blk;
  if (!hdr[1] && m >= blk + 16 && m < blk + egk_g_ws_stride) hdr[0] = (unsigned long long) (m - (blk + 16));
}
__device__ static __forceinline__ int egk_ws_overflowed() {
  return (int) ((unsigned long long *) egk_ws_block())[1];
}
#define EGK_CAP(n) (n)
#define EGK_LOCAL(T, name, count) T *name = (T *) egk_ws_alloc(sizeof(T) * (unsigned long long) (count))
#define EGK_RELEASE(first) egk_ws_release((void *) (first))
#else
#ifndef EGK_MAXP
#define EGK_MAXP 64
#endif
#define EGK_CAP(n) EGK_MAXP
#define EGK_LOCAL(T, name, count) T name[count]
#define EGK_RELEASE(first) ((void) 0)
#endif

#define EGK_CUT 11
#define EGK_MISSING 99
#define EGK_DBL_MIN 2.2250738585072014e-308

/* ------------------------------------------------------------------------- */
/* 1. Polychoric correlations                                                 */
/* ------------------------------------------------------------------------- */

/* Beasley-Springer-Moro inverse normal CDF (EGAnet: bsm_inverse_cdf) */
EGK_DEV double egk_bsm_qnorm(double probability) {
  const double A[6] = {-39.69683028665376, 220.9460984245205, -275.928510446969, 138.357751867269, -30.66479806614716, 2.506628277459239};
  const double B[5] = {-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572};
  const double C[6] = {-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783};
  const double D[4] = {0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416};
  if (probability == 0) return -EGK_INF;
  if (probability == 1) return EGK_INF;
  double q, r, x;
  int not_lower_tail = probability >= 0.02425;
  if (not_lower_tail && probability <= 0.97575) {
    q = probability - 0.50;
    r = q * q;
    x = ((((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q) /
        (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1);
  } else {
    if (not_lower_tail) q = sqrt(-2 * EGK_LOG(1 - probability));
    else q = sqrt(-2 * EGK_LOG(probability));
    x = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) /
        ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1);
    if (not_lower_tail) x = -x;
  }
  return x;
}

/* Wichura (1988) AS241 PPND16, as in R's qnorm (lower tail, non-log) */
EGK_DEV double egk_as241_qnorm(double p) {
  if (p <= 0) return -EGK_INF;
  if (p >= 1) return EGK_INF;
  double q = p - 0.5, r, val;
  if (fabs(q) <= .425) {
    r = .180625 - q * q;
    val = q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r +
                  45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r +
                133.14166789178437745) * r + 3.387132872796366608) /
          (((((((r * 5226.495278852545925 + 28729.085735721942674) * r + 39307.89580009271061) * r +
               21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r +
            42.313330701600911252) * r + 1.);
    return val;
  }
  r = q < 0 ? p : 1 - p;
  r = sqrt(-EGK_LOG(r));
  if (r <= 5.) {
    r += -1.6;
    val = (((((((r * 7.7454501427834140764e-4 + .0227238449892691845833) * r + .24178072517745061177) * r +
               1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r +
            4.6303378461565452959) * r + 1.42343711074968357734) /
          (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r + .0151986665636164571966) * r +
               .14810397642748007459) * r + .68976733498510000455) * r + 1.6763848301838038494) * r +
            2.05319162663775882187) * r + 1.);
  } else {
    r += -5.;
    val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r + .0012426609473880784386) * r +
               .026532189526576123093) * r + .29656057182850489123) * r + 1.7848265399172913358) * r +
            5.4637849111641143699) * r + 6.6579046435011037772) /
          (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r +
               7.868691311456132591e-4) * r + .0148753612908506148525) * r + .13692988092273580531) * r +
            .59983220655588793769) * r + 1.);
  }
  if (q < 0.0) val = -val;
  return val;
}

/* Abramowitz-Stegun 7.1.26 erf (EGAnet: error_function) */
EGK_DEV double egk_as_erf(double x) {
  int sign_x = (x >= 0) ? 1 : -1;
  x = fabs(x);
  double t = 1 / (1 + 0.3275911 * x);
  double y = 1 - (((((1.061405429 * t + -1.453152027) * t) + 1.421413741) * t + -0.284496736) * t + 0.254829592) * t * EGK_EXP(-x * x);
  return sign_x * y;
}

EGK_DEV double egk_as_pnorm(double x) { return 0.5 * (1 + egk_as_erf(x / 1.41421356)); }

/* Exact standard normal CDF */
EGK_DEV double egk_pnorm(double z) { return 0.5 * erfc(-z * 0.70710678118654752440); }

/* Drezner-Wesolowsky bivariate normal CDF, 5-point rule (EGAnet: drezner_bivariate_normal).
 * p1, p2 are the marginal probabilities supplied by EGAnet (cumulative sample proportions). */
EGK_DEV double egk_drezner(double h1, double h2, double rho, double p1, double p2) {
  const double X[5] = {0.04691008, 0.23076534, 0.5, 0.76923466, 0.95308992};
  const double W[5] = {0.018854042, 0.038088059, 0.0452707394, 0.038088059, 0.018854042};
  if (h1 == -EGK_INF || h2 == -EGK_INF) return 0.0;
  if (h1 == EGK_INF) return p2;
  if (h2 == EGK_INF) return p1;
  /* rho = 0: the |rho| <= 0.7 branch below returns p1 * p2 + 0 * bv with a
   * finite bv >= 0, i.e. exactly p1 * p2 (first point of Brent's search) */
  if (rho == 0 && h1 == h1 && h2 == h2) return p1 * p2;
  double bv = 0.0, h3;
  double h12 = (h1 * h1 + h2 * h2) / 2;
  double rho_abs = fabs(rho);
  if (rho_abs <= 0.7) {
    double r1, rr2;
    h3 = h1 * h2;
    for (int i = 0; i < 5; i++) {
      r1 = rho * X[i];
      rr2 = 1 - r1 * r1;
      bv += W[i] * EGK_EXP((r1 * h3 - h12) / rr2) / sqrt(rr2);
    }
    bv = p1 * p2 + rho * bv;
  } else {
    double r2 = 1 - rho * rho;
    double r3 = sqrt(r2);
    if (rho < 0.0) { h2 = -h2; p2 = 1 - p2; }
    h3 = h1 * h2;
    double h7 = EGK_EXP(-h3 / 2.0);
    if (rho_abs < 1.0) {
      double h6 = fabs(h1 - h2);
      double h5 = h6 * h6 / 2.0;
      h6 = h6 / r3;
      double aa = 0.5 - h3 / 8.0;
      double ab = 3.0 - 2.0 * aa * h5;
      bv = 0.13298076 * h6 * ab * (1.0 - egk_as_pnorm(h6)) - EGK_EXP(-h5 / r2) * (ab + aa * r2) * 0.053051647;
      double r1, rr;
      for (int i = 0; i < 5; i++) {
        r1 = r3 * X[i];
        rr = r1 * r1;
        r2 = sqrt(1.0 - rr);
        bv += -W[i] * EGK_EXP(-h5 / rr) * (EGK_EXP(-h3 / (1.0 + r2)) / r2 / h7 - 1.0 - aa * rr);
      }
    }
    bv = bv * r3 * h7 + fmin(p1, p2);
    if (rho < 0) bv = p1 - bv;
  }
  return bv;
}

/* Integrate the correlation derivative of the bivariate Gaussian CDF
 * from independence to r. Substitution rho = sin(t) cancels its Jacobian.
 * Bound panel width by half the distance to the nearer singular endpoint.
 * The positive nodes and weights are the 16-point Gauss-Legendre rule. */
EGK_DEV double egk_bvn_lower(double h, double k, double r) {
  if (h == -EGK_INF || k == -EGK_INF) return 0.0;
  if (h == EGK_INF) return egk_pnorm(k);
  if (k == EGK_INF) return egk_pnorm(h);
  if (!(r >= -1.0 && r <= 1.0)) return EGK_NAN;
  if (r == 1.0) return egk_pnorm(fmin(h, k));
  if (r == -1.0) return fmax(0.0, egk_pnorm(h) - egk_pnorm(-k));
  const double x[8] = {0.09501250983763744,0.2816035507792589,0.4580167776572274,0.6178762444026438,
                       0.7554044083550030,0.8656312023878318,0.9445750230732326,0.9894009349916499};
  const double w[8] = {0.1894506104550685,0.1826034150449236,0.16915651939500254,0.14959598881657673,
                       0.12462897125553387,0.09515851168249278,0.06225352393864789,0.027152459411754095};
  const double sign = r < 0 ? -1.0 : 1.0;
  const double a = 0.5 * (h - sign*k), b = 0.5 * (h + sign*k);
  const double end = asin(fabs(r)), halfpi = 1.57079632679489662;
  double result = egk_pnorm(h) * egk_pnorm(k);
  for (double left = 0.0; left < end; ) {
    const double right = fmin(end, (left + halfpi)*0.5);
    const double radius = (right-left)*0.5, mid = left+radius;
    double panel = 0.0;
    for (int j=0; j<8; ++j) {
      for (int side=-1; side<=1; side+=2) {
        double t = mid + side*radius*x[j];
        double c = cos(t), p = 1.0 + sin(t);
        panel += w[j]*EGK_EXP(-a*a*p/(c*c) - b*b/p);
      }
    }
    result += sign*radius*panel*0.15915494309189534;
    left = right;
  }
  return fmax(0.0, fmin(fmin(egk_pnorm(h),egk_pnorm(k)),result));
}

typedef struct {
  double jf[EGK_CUT * EGK_CUT]; /* trimmed joint frequencies, row-major cat_X x cat_Y */
  double tx[EGK_CUT], ty[EGK_CUT]; /* thresholds */
  double px[EGK_CUT], py[EGK_CUT]; /* cumulative proportions */
  /* corners of the threshold lattice: corner a of X is the lower bound of
   * category a (a < cx) or the upper bound of category cx - 1 (a = cx), with
   * its cumulative proportion, exactly as egk_tp() gives them */
  double xh[EGK_CUT + 1], xp[EGK_CUT + 1], yh[EGK_CUT + 1], yp[EGK_CUT + 1];
  int cx, cy;
  int precise;
} egk_poly_state;

EGK_DEV void egk_tp(const double *t, const double *p, int cat, int index,
                    double *lt, double *ut, double *lp, double *up) {
  if (index == 0) { *lt = -EGK_INF; *lp = 0; *ut = t[index]; *up = p[index]; }
  else if (index == cat - 1) { *lt = t[index - 1]; *lp = p[index - 1]; *ut = EGK_INF; *up = 1; }
  else { *lt = t[index - 1]; *lp = p[index - 1]; *ut = t[index]; *up = p[index]; }
}

/* Fill the corner lattice of a state from its thresholds */
EGK_DEV void egk_poly_corners(egk_poly_state *st) {
  double lt, ut, lp, up;
  for (int i = 0; i < st->cx; i++) {
    egk_tp(st->tx, st->px, st->cx, i, &lt, &ut, &lp, &up);
    if (i == 0) { st->xh[0] = lt; st->xp[0] = lp; }
    st->xh[i + 1] = ut; st->xp[i + 1] = up;
  }
  for (int j = 0; j < st->cy; j++) {
    egk_tp(st->ty, st->py, st->cy, j, &lt, &ut, &lp, &up);
    if (j == 0) { st->yh[0] = lt; st->yp[0] = lp; }
    st->yh[j + 1] = ut; st->yp[j + 1] = up;
  }
}

/* Negative log-likelihood (EGAnet: polychoric_log_likelihood).
 * EGAnet evaluates the bivariate CDF at the four corners of every cell; a
 * corner is shared by up to four cells and the CDF is a pure function of its
 * arguments, so every corner of the lattice is evaluated once and the cell
 * probabilities are formed from the cached values in EGAnet's order,
 * ((D(u,u) - D(l,u)) - D(u,l)) + D(l,l): bitwise the same result with
 * (cx + 1)(cy + 1) instead of 4 cx cy evaluations. */
EGK_DEV double egk_poly_nll(double rho, const egk_poly_state *st) {
  double D[(EGK_CUT + 1) * (EGK_CUT + 1)];
  const int nx = st->cx + 1, ny = st->cy + 1;
  for (int a = 0; a < nx; a++)
    for (int b = 0; b < ny; b++)
      D[a * ny + b] = st->precise ? egk_bvn_lower(st->xh[a], st->yh[b], rho)
                                  : egk_drezner(st->xh[a], st->yh[b], rho, st->xp[a], st->yp[b]);
  double ll = 0.0, prob;
  for (int i = 0; i < st->cx; ++i) {
    for (int j = 0; j < st->cy; ++j) {
      prob = D[(i + 1) * ny + j + 1] - D[i * ny + j + 1] - D[(i + 1) * ny + j] + D[i * ny + j];
      if (prob <= 0 || prob != prob) prob = EGK_DBL_MIN;
      ll += st->jf[i * EGK_CUT + j] * EGK_LOG(prob);
    }
  }
  return -ll;
}

/* Brent minimisation on [-1, 1] (EGAnet: optimize), tol = 1e-5 in EGAnet */
EGK_DEV double egk_brent(const egk_poly_state *st, double tol, int max_iter) {
  const double ZEPS = 1e-10;
  double a = -1.0, b = 1.0, c = a + (b - a) / 2.0;
  double x = c, w = c, v = c;
  double fx = egk_poly_nll(x, st), fw = fx, fv = fx;
  double d = 0.0, e = 0.0;
  for (int iter = 0; iter < max_iter; ++iter) {
    double mid = (a + b) / 2.0;
    double tol1 = tol * fabs(x) + ZEPS;
    double tol2 = 2.0 * tol1;
    if (fabs(x - mid) <= (tol2 - (b - a) / 2.0)) break;
    double u, fu;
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
    fu = egk_poly_nll(u, st);
    if (fu <= fx) {
      if (u >= x) a = x; else b = x;
      v = w; w = x; x = u;
      fv = fw; fw = fx; fx = fu;
    } else {
      if (u < x) a = u; else b = u;
      if (fu <= fw || w == x) { v = w; w = u; fv = fw; fw = fu; }
      else if (fu <= fv || v == x || v == w) { v = u; fv = fu; }
    }
  }
  return x;
}

/* Polychoric correlation of columns i and j of an N x p integer matrix
 * (EGAnet: thresholds + optimize).  Returns NaN on invalid categories.
 * empty_method: 0 none, 1 zero, 2 all (EGAnet semantics, including the fact
 * that both non-"none" methods add the value to every cell). */
EGK_DEV double egk_polychoric_counts(const int *jfm, int N, int missing, int empty_method,
                                     double empty_value, int precise, double tol, int max_iter);
EGK_DEV int egk_poly_setup(const int *jfm, int N, int missing, int empty_method, double empty_value,
                           int precise, egk_poly_state *st);

EGK_DEV double egk_polychoric_pair(const int *X, int N, int i, int j, int empty_method,
                                   double empty_value, int precise, double tol, int max_iter) {
  int jfm[EGK_CUT * EGK_CUT];
  for (int k = 0; k < EGK_CUT * EGK_CUT; k++) jfm[k] = 0;
  int missing = 0;
  const int *xi = X + (long) i * N, *xj = X + (long) j * N;
  for (int k = 0; k < N; k++) {
    int a = xi[k], b = xj[k];
    if (a != EGK_MISSING && b != EGK_MISSING) {
      if (a < 0 || a >= EGK_CUT || b < 0 || b >= EGK_CUT) return EGK_NAN;
      jfm[a * EGK_CUT + b]++;
    } else {
      missing++;
    }
  }
  return egk_polychoric_counts(jfm, N, missing, empty_method, empty_value, precise, tol, max_iter);
}

/* Polychoric correlation from the EGK_CUT x EGK_CUT contingency table of a
 * pair (row = category of the first item), N rows of which `missing` had a
 * missing value. */
EGK_DEV double egk_polychoric_counts(const int *jfm, int N, int missing, int empty_method,
                                     double empty_value, int precise, double tol, int max_iter) {
  egk_poly_state st;
  if (!egk_poly_setup(jfm, N, missing, empty_method, empty_value, precise, &st)) return EGK_NAN;
  return egk_brent(&st, tol, max_iter);
}

/* Likelihood state of a pair from its table (EGAnet: thresholds, empty-cell
 * handling); returns 0 when the polychoric correlation is undefined (NaN). */
EGK_DEV int egk_poly_setup(const int *jfm, int N, int missing, int empty_method, double empty_value,
                           int precise, egk_poly_state *st) {
  int zr[EGK_CUT], zc[EGK_CUT], nzr = 0, nzc = 0;
  for (int r = 0; r < EGK_CUT; r++) {
    int rs = 0, cs = 0;
    for (int c = 0; c < EGK_CUT; c++) { rs += jfm[r * EGK_CUT + c]; cs += jfm[c * EGK_CUT + r]; }
    zr[r] = rs == 0; if (!zr[r]) nzr++;
    zc[r] = cs == 0; if (!zc[r]) nzc++;
  }
  st->precise = precise;
  int zero_count = 0, rc = 0;
  for (int r = 0; r < EGK_CUT; r++) {
    if (zr[r]) continue;
    int cc = 0;
    for (int c = 0; c < EGK_CUT; c++) {
      if (zc[c]) continue;
      st->jf[rc * EGK_CUT + cc] = (double) jfm[r * EGK_CUT + c];
      if (jfm[r * EGK_CUT + c] == 0) zero_count++;
      cc++;
    }
    rc++;
  }
  st->cx = nzr; st->cy = nzc;
  if (st->cx <= 0 || st->cy <= 0) return 0;
  double added_value = 0.0, added_sum = 0.0;
  if (zero_count > 0 && empty_method != 0) {
    added_value = empty_value > 1.0 ? 1 / (double) (st->cx * st->cy) : empty_value;
    for (int k = 0; k < st->cx; k++)
      for (int l = 0; l < st->cy; l++) { st->jf[k * EGK_CUT + l] += added_value; added_sum += added_value; }
  }
  for (int k = 0; k < st->cx; k++) st->px[k] = 0;
  for (int l = 0; l < st->cy; l++) st->py[l] = 0;
  for (int k = 0; k < st->cx; k++)
    for (int l = 0; l < st->cy; l++) { st->px[k] += st->jf[k * EGK_CUT + l]; st->py[l] += st->jf[k * EGK_CUT + l]; }
  double cases = N - missing + added_sum;
  for (int k = 0; k < st->cx; k++) st->px[k] = st->px[k] / cases;
  for (int l = 0; l < st->cy; l++) st->py[l] = st->py[l] / cases;
  for (int k = 1; k < st->cx; k++) st->px[k] += st->px[k - 1];
  for (int l = 1; l < st->cy; l++) st->py[l] += st->py[l - 1];
  for (int k = 0; k < st->cx; k++) st->tx[k] = precise ? egk_as241_qnorm(st->px[k]) : egk_bsm_qnorm(st->px[k]);
  for (int l = 0; l < st->cy; l++) st->ty[l] = precise ? egk_as241_qnorm(st->py[l]) : egk_bsm_qnorm(st->py[l]);
  egk_poly_corners(st);
  return 1;
}

/* ------------------------------------------------------------------------- */
/* 3. Walktrap (igraph port)                                                  */
/* ------------------------------------------------------------------------- */
/* Line-by-line port of igraph 2.x src/community/walktrap (Pons & Latapy):
 * the same graph construction (self-loop weight = mean incident weight,
 * neighbours in ascending order), the same neighbour lists and binary heap
 * (walktrap_heap.cpp, including its 0-rooted parent = index / 2 layout), the
 * same lazy exact / approximate delta-sigma updates (merge_communities), the
 * same random-walk accumulation order (Probabilities, sparse and dense
 * branches) and modularity summed over community ids. Ties between equal
 * delta-sigma values are therefore broken exactly as in igraph. Pointers are
 * replaced by indices (-1 = null). Probability vectors are stored densely;
 * this does not change any value because every omitted entry is an exact 0
 * (x + 0 * w == x, (x - 0)^2 == x * x, adding 0 to a sum is exact). */

typedef struct {
  int p;
  const double *A, *tw; /* adjacency with self-loops, vertex total weight */
  /* neighbours (edges between communities) */
  int *n1, *n2, *hi, *nx1, *pv1, *nx2, *pv2;
  double *ds, *w;
  unsigned char *ex;
  /* heap of neighbour indices, keyed by ds */
  int *H, hsize, hmax;
  /* communities 0 .. 2p - 2 */
  int *first_nb, *last_nb, *csize, *sub_of, *fm, *lm, *pslot;
  double *ctw, *ciw;
  int *members;
  /* probability vectors: p slots of p doubles */
  double *P;
  int *pfree, npfree;
  /* random-walk scratch (Probabilities static members) */
  double *t1, *t2;
  int *vl1, *vl2, *idm, cur_id;
  int nbc; /* number of communities created so far */
} egk_wt;

EGK_DEV void egk_wt_move_up(egk_wt *W, int index) {
  while (W->ds[W->H[index / 2]] > W->ds[W->H[index]]) {
    int tmp = W->H[index / 2];
    W->hi[W->H[index]] = index / 2;
    W->H[index / 2] = W->H[index];
    W->hi[tmp] = index;
    W->H[index] = tmp;
    index = index / 2;
  }
}

EGK_DEV void egk_wt_move_down(egk_wt *W, int index) {
  for (;;) {
    int mn = index;
    if ((2 * index < W->hsize) && (W->ds[W->H[2 * index]] < W->ds[W->H[mn]])) mn = 2 * index;
    if (2 * index + 1 < W->hsize && W->ds[W->H[2 * index + 1]] < W->ds[W->H[mn]]) mn = 2 * index + 1;
    if (mn != index) {
      int tmp = W->H[mn];
      W->hi[W->H[index]] = mn;
      W->H[mn] = W->H[index];
      W->hi[tmp] = index;
      W->H[index] = tmp;
      index = mn;
    } else {
      break;
    }
  }
}

EGK_DEV void egk_wt_heap_remove(egk_wt *W, int N) {
  if (W->hi[N] == -1 || W->hsize == 0) return;
  int last_N = W->H[--W->hsize];
  W->H[W->hi[N]] = last_N;
  W->hi[last_N] = W->hi[N];
  egk_wt_move_up(W, W->hi[last_N]);
  egk_wt_move_down(W, W->hi[last_N]);
  W->hi[N] = -1;
}

EGK_DEV void egk_wt_heap_add(egk_wt *W, int N) {
  if (W->hsize >= W->hmax) return;
  W->hi[N] = W->hsize++;
  W->H[W->hi[N]] = N;
  egk_wt_move_up(W, W->hi[N]);
}

EGK_DEV void egk_wt_heap_update(egk_wt *W, int N) {
  if (W->hi[N] == -1) return;
  egk_wt_move_up(W, W->hi[N]);
  egk_wt_move_down(W, W->hi[N]);
}

/* Community::add_neighbor: append N to the neighbour list of community c */
EGK_DEV void egk_wt_list_add(egk_wt *W, int c, int N) {
  int L = W->last_nb[c];
  if (L >= 0) {
    if (W->n1[L] == c) W->nx1[L] = N; else W->nx2[L] = N;
    if (W->n1[N] == c) W->pv1[N] = L; else W->pv2[N] = L;
  } else {
    W->first_nb[c] = N;
    if (W->n1[N] == c) W->pv1[N] = -1; else W->pv2[N] = -1;
  }
  W->last_nb[c] = N;
}

/* Community::remove_neighbor (same assumptions on list order as igraph) */
EGK_DEV void egk_wt_list_remove(egk_wt *W, int c, int N) {
  if (W->n1[N] == c) {
    if (W->nx1[N] >= 0) W->pv1[W->nx1[N]] = W->pv1[N];
    else W->last_nb[c] = W->pv1[N];
    if (W->pv1[N] >= 0) {
      int Q = W->pv1[N];
      if (W->n1[Q] == c) W->nx1[Q] = W->nx1[N]; else W->nx2[Q] = W->nx1[N];
    } else {
      W->first_nb[c] = W->nx1[N];
    }
  } else {
    if (W->nx2[N] >= 0) {
      int X = W->nx2[N];
      if (W->n1[X] == c) W->pv1[X] = W->pv2[N]; else W->pv2[X] = W->pv2[N];
    } else {
      W->last_nb[c] = W->pv2[N];
    }
    if (W->pv2[N] >= 0) W->nx2[W->pv2[N]] = W->nx2[N];
    else W->first_nb[c] = W->nx2[N];
  }
}

EGK_DEV void egk_wt_remove_neighbor(egk_wt *W, int N) {
  egk_wt_list_remove(W, W->n1[N], N);
  egk_wt_list_remove(W, W->n2[N], N);
  egk_wt_heap_remove(W, N);
}

/* new Neighbor in slot N, then Communities::add_neighbor */
EGK_DEV void egk_wt_add_neighbor(egk_wt *W, int N, int c1, int c2, double ds, double w, int ex) {
  W->n1[N] = c1; W->n2[N] = c2; W->ds[N] = ds; W->w[N] = w; W->ex[N] = (unsigned char) ex;
  W->nx1[N] = -1; W->pv1[N] = -1; W->nx2[N] = -1; W->pv2[N] = -1; W->hi[N] = -1;
  egk_wt_list_add(W, c1, N);
  egk_wt_list_add(W, c2, N);
  egk_wt_heap_add(W, N);
}

EGK_DEV int egk_wt_next(const egk_wt *W, int N, int c) { return W->n1[N] == c ? W->nx1[N] : W->nx2[N]; }
EGK_DEV int egk_wt_other(const egk_wt *W, int N, int c) { return W->n1[N] == c ? W->n2[N] : W->n1[N]; }

/* Probabilities(community): `steps` random-walk transitions from the uniform
 * distribution on the members (in member-list order), scaled by D^-1/2 */
EGK_DEV void egk_wt_proba(egk_wt *W, int community, int steps, double *P) {
  const int n = W->p;
  const double *A = W->A, *tw = W->tw;
  double *tv1 = W->t1, *tv2 = W->t2;
  int *v1 = W->vl1, *v2 = W->vl2;
  int nb1 = 0, nb2 = 0;
  double initial_proba = 1. / (double) W->csize[community];
  int last = W->members[W->lm[community]];
  for (int m = W->fm[community]; m != last; m = W->members[m]) {
    tv1[m] = initial_proba;
    v1[nb1++] = m;
  }
  for (int t = 0; t < steps; t++) {
    W->cur_id++;
    if (nb1 > (n / 2)) {
      nb2 = n;
      for (int i = 0; i < n; i++) tv2[i] = 0.;
      if (nb1 == n) {
        for (int i = 0; i < n; i++) {
          double proba = tv1[i] / tw[i];
          for (int j = 0; j < n; j++) if (A[i + j * n] != 0.0) tv2[j] += proba * A[i + j * n];
        }
      } else {
        for (int k = 0; k < nb1; k++) {
          int a = v1[k];
          double proba = tv1[a] / tw[a];
          for (int j = 0; j < n; j++) if (A[a + j * n] != 0.0) tv2[j] += proba * A[a + j * n];
        }
      }
    } else {
      nb2 = 0;
      for (int k = 0; k < nb1; k++) {
        int a = v1[k];
        double proba = tv1[a] / tw[a];
        for (int j = 0; j < n; j++) {
          double wj = A[a + j * n];
          if (wj == 0.0) continue;
          if (W->idm[j] == W->cur_id) {
            tv2[j] += proba * wj;
          } else {
            tv2[j] = proba * wj;
            W->idm[j] = W->cur_id;
            v2[nb2++] = j;
          }
        }
      }
    }
    double *tt = tv2; tv2 = tv1; tv1 = tt;
    int *ti = v2; v2 = v1; v1 = ti;
    nb1 = nb2;
  }
  /* keep the swapped scratch buffers, as igraph's static members do */
  W->t1 = tv1; W->t2 = tv2; W->vl1 = v1; W->vl2 = v2;
  for (int i = 0; i < n; i++) P[i] = 0.;
  if (nb1 == n) {
    for (int i = 0; i < n; i++) P[i] = tv1[i] / sqrt(tw[i]);
  } else {
    for (int k = 0; k < nb1; k++) P[v1[k]] = tv1[v1[k]] / sqrt(tw[v1[k]]);
  }
}

EGK_DEV double *egk_wt_P(egk_wt *W, int c, int steps) {
  if (W->pslot[c] < 0) {
    W->pslot[c] = W->pfree[--W->npfree];
    egk_wt_proba(W, c, steps, W->P + (long) W->pslot[c] * W->p);
  }
  return W->P + (long) W->pslot[c] * W->p;
}

EGK_DEV void egk_wt_drop_P(egk_wt *W, int c) {
  if (W->pslot[c] >= 0) { W->pfree[W->npfree++] = W->pslot[c]; W->pslot[c] = -1; }
}

/* Communities::compute_delta_sigma */
EGK_DEV double egk_wt_delta_sigma(egk_wt *W, int a, int b, int steps) {
  double *Pa = egk_wt_P(W, a, steps);
  double *Pb = egk_wt_P(W, b, steps);
  double r = 0.0;
  for (int i = 0; i < W->p; i++) r += (Pa[i] - Pb[i]) * (Pa[i] - Pb[i]);
  return r * (double) W->csize[a] * (double) W->csize[b] / (double) (W->csize[a] + W->csize[b]);
}

EGK_DEV double egk_wt_modularity(const egk_wt *W, double total_weight) {
  double Q = 0.0;
  for (int i = 0; i < W->nbc; i++)
    if (W->sub_of[i] == 0) Q += (W->ciw[i] - W->ctw[i] * W->ctw[i] / total_weight);
  return Q / total_weight;
}

/* Communities::merge_communities(merge_N); mc1, mc2, mds, mw are merge_N's
 * fields (its slot has already been removed from lists and heap). Each new
 * neighbour reuses the slot of the neighbour it replaces. */
EGK_DEV void egk_wt_merge(egk_wt *W, int c1, int c2, double mds, double mw) {
  const int nc = W->nbc;
  W->fm[nc] = W->fm[c1];
  W->lm[nc] = W->lm[c2];
  W->members[W->lm[c1]] = W->fm[c2];
  W->csize[nc] = W->csize[c1] + W->csize[c2];
  W->sub_of[nc] = 0;
  W->ctw[nc] = W->ctw[c1] + W->ctw[c2];
  W->ciw[nc] = W->ciw[c1] + W->ciw[c2] + mw;
  W->first_nb[nc] = -1; W->last_nb[nc] = -1; W->pslot[nc] = -1;
  W->sub_of[c1] = nc;
  W->sub_of[c2] = nc;
  if (W->pslot[c1] >= 0 && W->pslot[c2] >= 0) {
    double w1 = W->csize[c1] / (double) (W->csize[c1] + W->csize[c2]);
    double w2 = W->csize[c2] / (double) (W->csize[c1] + W->csize[c2]);
    double *P1 = W->P + (long) W->pslot[c1] * W->p, *P2 = W->P + (long) W->pslot[c2] * W->p;
    for (int i = 0; i < W->p; i++) P1[i] = P1[i] * w1 + P2[i] * w2;
    W->pslot[nc] = W->pslot[c1];
    W->pslot[c1] = -1;
  }
  egk_wt_drop_P(W, c1);
  egk_wt_drop_P(W, c2);
  const double s1 = W->csize[c1], s2 = W->csize[c2];
  int N1 = W->first_nb[c1], N2 = W->first_nb[c2];
  while (N1 >= 0 && N2 >= 0) {
    int k1 = egk_wt_other(W, N1, c1), k2 = egk_wt_other(W, N2, c2);
    if (k1 < k2) {
      int tmp = N1;
      N1 = egk_wt_next(W, N1, c1);
      egk_wt_remove_neighbor(W, tmp);
      double ds = ((double) (W->csize[c1] + W->csize[k1]) * W->ds[tmp] + s2 * mds) /
                  ((double) (W->csize[c1] + W->csize[c2] + W->csize[k1]));
      egk_wt_add_neighbor(W, tmp, k1, nc, ds, W->w[tmp], 0);
    }
    if (k2 < k1) {
      int tmp = N2;
      N2 = egk_wt_next(W, N2, c2);
      egk_wt_remove_neighbor(W, tmp);
      double ds = (s1 * mds + (double) (W->csize[c2] + W->csize[k2]) * W->ds[tmp]) /
                  ((double) (W->csize[c1] + W->csize[c2] + W->csize[k2]));
      egk_wt_add_neighbor(W, tmp, k2, nc, ds, W->w[tmp], 0);
    }
    if (k1 == k2) {
      int tmp1 = N1, tmp2 = N2;
      int exact = W->ex[N1] && W->ex[N2];
      N1 = egk_wt_next(W, N1, c1);
      N2 = egk_wt_next(W, N2, c2);
      egk_wt_remove_neighbor(W, tmp1);
      egk_wt_remove_neighbor(W, tmp2);
      double w = W->w[tmp1] + W->w[tmp2];
      double ds = ((double) (W->csize[c1] + W->csize[k1]) * W->ds[tmp1] +
                   (double) (W->csize[c2] + W->csize[k1]) * W->ds[tmp2] -
                   (double) W->csize[k1] * mds) /
                  ((double) (W->csize[c1] + W->csize[c2] + W->csize[k1]));
      egk_wt_add_neighbor(W, tmp1, k1, nc, ds, w, exact);
    }
  }
  if (N1 < 0) {
    while (N2 >= 0) {
      int k = egk_wt_other(W, N2, c2);
      int tmp = N2;
      N2 = egk_wt_next(W, N2, c2);
      egk_wt_remove_neighbor(W, tmp);
      double ds = (s1 * mds + (double) (W->csize[c2] + W->csize[k]) * W->ds[tmp]) /
                  ((double) (W->csize[c1] + W->csize[c2] + W->csize[k]));
      egk_wt_add_neighbor(W, tmp, k, nc, ds, W->w[tmp], 0);
    }
  }
  if (N2 < 0) {
    while (N1 >= 0) {
      int k = egk_wt_other(W, N1, c1);
      int tmp = N1;
      N1 = egk_wt_next(W, N1, c1);
      egk_wt_remove_neighbor(W, tmp);
      double ds = ((double) (W->csize[c1] + W->csize[k]) * W->ds[tmp] + s2 * mds) /
                  ((double) (W->csize[c1] + W->csize[c2] + W->csize[k]));
      egk_wt_add_neighbor(W, tmp, k, nc, ds, W->w[tmp], 0);
    }
  }
  W->nbc++;
}

/* Walktrap on a weighted undirected graph given by |net| (p x p, diagonal
 * ignored).  Output membership after EGAnet post-processing (unconnected and
 * singleton nodes -> 0 meaning NA, labels by first appearance).  Returns the
 * maximum modularity (NaN for a graph without edges). */
EGK_DEV double egk_walktrap(int p, const double *net, int steps, int *membership) {
  const int nc_max = 2 * p;
  EGK_LOCAL(double, A, EGK_CAP(p) * EGK_CAP(p)); /* adjacency incl. self-loops */
  EGK_LOCAL(double, tw, EGK_CAP(p));             /* vertex total weight incl. loop */
  EGK_LOCAL(int, deg, EGK_CAP(p));
  /* neighbour pool: one slot per edge i < j (+1 so that it is never empty) */
  EGK_LOCAL(int, n1, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(int, n2, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(int, hi, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(int, nx1, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(int, pv1, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(int, nx2, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(int, pv2, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(int, H, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(double, ds, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(double, wv, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(unsigned char, ex, EGK_CAP(p) * (EGK_CAP(p) - 1) / 2 + 1);
  EGK_LOCAL(int, first_nb, 2 * EGK_CAP(p));
  EGK_LOCAL(int, last_nb, 2 * EGK_CAP(p));
  EGK_LOCAL(int, csize, 2 * EGK_CAP(p));
  EGK_LOCAL(int, sub_of, 2 * EGK_CAP(p));
  EGK_LOCAL(int, fm, 2 * EGK_CAP(p));
  EGK_LOCAL(int, lm, 2 * EGK_CAP(p));
  EGK_LOCAL(int, pslot, 2 * EGK_CAP(p));
  EGK_LOCAL(double, ctw, 2 * EGK_CAP(p));
  EGK_LOCAL(double, ciw, 2 * EGK_CAP(p));
  EGK_LOCAL(int, members, EGK_CAP(p));
  EGK_LOCAL(double, P, EGK_CAP(p) * EGK_CAP(p));
  EGK_LOCAL(int, pfree, EGK_CAP(p));
  EGK_LOCAL(double, t1, EGK_CAP(p));
  EGK_LOCAL(double, t2, EGK_CAP(p));
  EGK_LOCAL(int, vl1, EGK_CAP(p));
  EGK_LOCAL(int, vl2, EGK_CAP(p));
  EGK_LOCAL(int, idm, EGK_CAP(p));
  EGK_LOCAL(int, merge_a, EGK_CAP(p));
  EGK_LOCAL(int, merge_b, EGK_CAP(p));
  EGK_LOCAL(double, Q, EGK_CAP(p) + 1);
  EGK_LOCAL(int, comm, EGK_CAP(p));
  EGK_LOCAL(int, cnt, 2 * EGK_CAP(p));
  EGK_LOCAL(int, map, 2 * EGK_CAP(p));
  /* Graph::convert_from_igraph: edges of the EGAnet igraph object are the
   * upper triangle in row-major order; vertex weights sum neighbours in
   * ascending order; G.total_weight sums edges in edge order. */
  double Gtw = 0.0;
  int E = 0;
  for (int i = 0; i < p; i++) {
    double st = 0.0;
    int d = 0;
    for (int j = 0; j < p; j++) {
      double w = (i == j) ? 0.0 : fabs(net[i + j * p]);
      A[i + j * p] = w;
      if (w != 0.0) { st += w; d++; }
    }
    double loop = d == 0 ? 1.0 : st / (double) d;
    A[i + i * p] = loop;
    tw[i] = st + loop;
    deg[i] = d + 1;
  }
  for (int i = 0; i < p; i++)
    for (int j = i + 1; j < p; j++)
      if (A[i + j * p] != 0.0) { Gtw += A[i + j * p]; E++; }
  egk_wt W;
  W.p = p; W.A = A; W.tw = tw;
  W.n1 = n1; W.n2 = n2; W.hi = hi; W.nx1 = nx1; W.pv1 = pv1; W.nx2 = nx2; W.pv2 = pv2;
  W.ds = ds; W.w = wv; W.ex = ex; W.H = H; W.hsize = 0; W.hmax = E;
  W.first_nb = first_nb; W.last_nb = last_nb; W.csize = csize; W.sub_of = sub_of;
  W.fm = fm; W.lm = lm; W.pslot = pslot; W.ctw = ctw; W.ciw = ciw; W.members = members;
  W.P = P; W.pfree = pfree; W.npfree = p;
  W.t1 = t1; W.t2 = t2; W.vl1 = vl1; W.vl2 = vl2; W.idm = idm; W.cur_id = 0;
  W.nbc = p;
  for (int i = 0; i < p; i++) { members[i] = -1; idm[i] = 0; pfree[i] = p - 1 - i; }
  for (int c = 0; c < nc_max; c++) {
    first_nb[c] = -1; last_nb[c] = -1; pslot[c] = -1; sub_of[c] = 0;
    ctw[c] = 0.0; ciw[c] = 0.0; csize[c] = 0; fm[c] = -1; lm[c] = -1;
  }
  for (int i = 0; i < p; i++) { fm[i] = i; lm[i] = i; csize[i] = 1; }
  double Qbest = EGK_NAN;
  int nmerge = 0;
  if (E > 0) {
    /* Communities::Communities: one neighbour per edge, (i, j) in order */
    int slot = 0;
    for (int i = 0; i < p; i++)
      for (int j = i + 1; j < p; j++) {
        double w = A[i + j * p];
        if (w == 0.0) continue;
        ctw[i] += w / 2.;
        ctw[j] += w / 2.;
        double dl = -1. / (double) (deg[i] < deg[j] ? deg[i] : deg[j]);
        egk_wt_add_neighbor(&W, slot++, i, j, dl, w, 0);
      }
    int N = H[0];
    while (!ex[N]) {
      ds[N] = egk_wt_delta_sigma(&W, n1[N], n2[N], steps);
      egk_wt_heap_update(&W, N);
      ex[N] = 1;
      N = H[0];
    }
    Q[0] = egk_wt_modularity(&W, Gtw);
    /* merge_nearest_communities until the heap is empty */
    while (W.hsize > 0) {
      N = H[0];
      while (!ex[N]) {
        ds[N] = egk_wt_delta_sigma(&W, n1[N], n2[N], steps);
        egk_wt_heap_update(&W, N);
        ex[N] = 1;
        N = H[0];
      }
      int c1 = n1[N], c2 = n2[N];
      double mds = ds[N], mw = wv[N];
      egk_wt_remove_neighbor(&W, N);
      egk_wt_merge(&W, c1, c2, mds, mw);
      merge_a[nmerge] = c1; merge_b[nmerge] = c2;
      nmerge++;
      Q[nmerge] = egk_wt_modularity(&W, Gtw);
    }
    /* igraph_vector_which_max: first maximum */
    int best_m = 0;
    for (int m = 1; m <= nmerge; m++) if (Q[m] > Q[best_m]) best_m = m;
    Qbest = Q[best_m];
    /* igraph_community_to_membership for the first best_m merges */
    for (int v = 0; v < p; v++) comm[v] = v;
    for (int m = 0; m < best_m; m++)
      for (int v = 0; v < p; v++)
        if (comm[v] == merge_a[m] || comm[v] == merge_b[m]) comm[v] = p + m;
  } else {
    for (int v = 0; v < p; v++) comm[v] = v;
  }
  /* EGAnet post-processing: unconnected -> NA, singletons -> NA, reindex */
  for (int c = 0; c < nc_max; c++) { cnt[c] = 0; map[c] = 0; }
  for (int v = 0; v < p; v++) if (deg[v] > 1) cnt[comm[v]]++;
  int next = 0;
  for (int v = 0; v < p; v++) {
    if (deg[v] <= 1 || cnt[comm[v]] <= 1) { membership[v] = 0; continue; }
    if (map[comm[v]] == 0) map[comm[v]] = ++next;
    membership[v] = map[comm[v]];
  }
  EGK_RELEASE(A);
  return Qbest;
}

/* ------------------------------------------------------------------------- */
/* 4. TEFI (EGAnet:::tefi_standard with EGAnet:::matrix_entropy)              */
/* ------------------------------------------------------------------------- */

/* -sum(diag(rho %*% log(rho, base)), na.rm = TRUE) for rho = C[idx, idx] / q */
EGK_DEV double egk_matrix_entropy(int p, const double *C, const int *idx, int q) {
  const double lb = EGK_LOG(2.718282);
  double h = 0.0;
  for (int a = 0; a < q; a++) {
    double dsum = 0.0;
    for (int k = 0; k < q; k++) {
      double r1 = C[idx[a] + idx[k] * p] / q;
      double r2 = C[idx[k] + idx[a] * p] / q;
      dsum += r1 * (EGK_LOG(r2) / lb);
    }
    if (dsum != dsum) continue;
    h += dsum;
  }
  return -h;
}

/* VN.Entropy.Fit of |C| for membership wc (0 = NA, communities 1..K) */
EGK_DEV double egk_tefi(int p, const double *C, const int *wc) {
  EGK_LOCAL(double, Ca, EGK_CAP(p) * EGK_CAP(p));
  EGK_LOCAL(int, idx, EGK_CAP(p));
  EGK_LOCAL(int, sub, EGK_CAP(p));
  for (int k = 0; k < p * p; k++) Ca[k] = fabs(C[k]);
  int q = 0, K = 0;
  for (int v = 0; v < p; v++) if (wc[v] > 0) { idx[q++] = v; if (wc[v] > K) K = wc[v]; }
  double Hvn = egk_matrix_entropy(p, Ca, idx, q);
  double sumwc = 0.0;
  int nwc = 0;
  for (int c = 1; c <= K; c++) {
    int qs = 0;
    for (int v = 0; v < p; v++) if (wc[v] == c) sub[qs++] = v;
    double h;
    if (qs == 0) continue;
    h = egk_matrix_entropy(p, Ca, sub, qs);
    if (h != h) continue;
    sumwc += h; nwc++;
  }
  double mean_wc = nwc > 0 ? sumwc / nwc : EGK_NAN;
  double sum_wc = mean_wc * K;
  double mean_H = mean_wc - Hvn;
  EGK_RELEASE(Ca);
  return mean_H + ((Hvn - sum_wc) * sqrt((double) K));
}

#endif /* EGAKERNELS_H */
