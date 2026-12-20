/*
 * EGAnet.gpu: graphical lasso path with EBIC model selection.
 *
 * Clean-room implementation written from the published description of the
 * algorithm (see CLEANROOM.md in the package sources):
 *   J. Friedman, T. Hastie, R. Tibshirani (2008). Sparse inverse covariance
 *   estimation with the graphical lasso. Biostatistics 9(3), 432-441.
 * with the coordinate-descent lasso of
 *   J. Friedman, T. Hastie, H. Hoefling, R. Tibshirani (2007). Pathwise
 *   coordinate optimization. Annals of Applied Statistics 1(2), 302-332;
 *   J. Friedman, T. Hastie, R. Tibshirani (2010). Regularization paths for
 *   generalized linear models via coordinate descent. J. Stat. Softw. 33(1)
 * (soft-thresholding update, residual bookkeeping, active-set passes, warm
 * starts along a decreasing penalty path). EBIC selection and the network
 * transform follow EGAnet (AGPL >= 3): EGAnet:::glasso_legacy, logGaus,
 * edge_count, wi2net and the gamma back-off of EGAnet:::glasso_wrapper.
 *
 * Copyright (C) 2026 Mindstrata Group. License: AGPL (>= 3).
 *
 * Problem (penalty rho > 0, S a covariance/correlation matrix):
 *   maximise  log det(Theta) - tr(S Theta) - rho * sum_{i != j} |Theta_ij|
 *   (- rho * sum_i Theta_ii as well when the diagonal is penalised).
 * Block coordinate descent on W = Theta^{-1}: for each column j, with
 * V = W[-j,-j] and u = S[-j,j], solve the lasso
 *   min_beta  1/2 beta' V beta - u' beta + rho * ||beta||_1
 * by cyclic coordinate descent and set W[-j,j] = W[j,-j] = V beta.  The
 * diagonal of W is fixed at S_jj (+ rho if penalised).  At convergence
 *   Theta_jj = 1 / (W_jj - W[-j,j]' beta),  Theta[-j,j] = -beta Theta_jj.
 *
 * Two stopping rules (argument 'rule' of egk_ebicglasso):
 *   GL_RULE_REL  glasso's published rule (Friedman, Hastie & Tibshirani 2008;
 *                glasso documentation of 'thr'): stop when the average
 *                absolute change of W over a sweep is below
 *                thr * ave|offdiag S| -- what EGAnet computes (thr = 1e-4);
 *   GL_RULE_ABS  drive the iteration to the numerical solution (max |change
 *                of W| over a full sweep < tol, default 1e-13), so the result
 *                does not depend on the iteration path.
 *
 * Execution model.  One "group" of lanes works on one replicate: on the CPU a
 * group is a single thread (GL_NLANE = 1); on the GPU it is one warp of 32
 * lanes.  Every array element is written by exactly one lane, loops whose
 * iterations are independent are split over lanes, and every sum is
 * evaluated in the same serial order by the lane that owns it (or
 * redundantly by all lanes), so the CPU and GPU produce identical results.
 *
 * Matrices are column-major, indices 0-based.
 */
#ifndef EGK_GLASSO_H
#define EGK_GLASSO_H

#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define GL_LANE ((int) (threadIdx.x & 31))
#define GL_NLANE 32
#define GL_SYNC() __syncwarp()
#else
#define GL_LANE 0
#define GL_NLANE 1
#define GL_SYNC() ((void) 0)
#endif

#define GL_FOR(i, n) for (int i = GL_LANE; i < (n); i += GL_NLANE)

/* CPU fast path (one replicate per thread): the products W[i,l] beta[l] of
 * the matrix-vector products are summed only over the nonzero coefficients,
 * column by column with a vector over the rows i (src/egk_simd.c).  Exact:
 * every row receives its terms in the same order l = 0..p-1, and a skipped
 * term W[i,l] * (+0) is a signed zero, which leaves a sum that started at +0
 * unchanged -- provided W[i,l] is finite, so the sparse form is used only
 * while every entry of W is finite (else the dense loops below run). */
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define GL_CPU_FAST 0
#else
#define GL_CPU_FAST 1
void egk_gl_nzmv(int p, const double *W, const double *beta, const int *nz, int nnz, double *acc, int isa);
void egk_gl_axpy(int p, double d, const double *v, double *r, int isa);
int egk_gl_isa(void);
#endif

/* maximum number of EBIC gamma values (back-off sequence) */
#define EGK_MAXG 8
/* cap on coordinate-descent passes in one lasso sub-problem */
#define GL_MAXPASS 100000
/* inner (lasso) tolerance of the first sweep and its ratio to the last
 * sweep's change of W */
#define GL_TIN0 1e-4
#define GL_TIN_RATIO 1e-2
/* stopping rules of gl_solve: absolute (converged) and glasso's relative rule */
#define GL_RULE_ABS 0
#define GL_RULE_REL 1
/* inner (lasso) tolerance of the relative rule, as a fraction of the outer one */
#define GL_REL_INNER 0.1

/* Maximum over the lanes of a group (exact, order independent) */
EGK_DEV double gl_group_max(double v) {
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
  for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, o));
#endif
  return v;
}

/* Number of doubles of scratch per replicate */
EGK_DEV long gl_scratch_doubles(int p, int ng) {
  return (long) (4 + ng) * p * p + 2L * p;
}

/* Lasso sub-problem for column j.
 *   W    p x p current estimate of Sigma (only W[-j,-j] is read)
 *   S    p x p input matrix (u = S[-j,j])
 *   beta length p (beta[j] unused, kept 0), warm start on entry
 *   r    length p scratch: residual r = u - V beta
 * Returns the number of coordinate passes. */
EGK_DEV int gl_lasso(int p, int j, const double *W, const double *S, double rho,
                     double tol, int mean_rule, double *beta, double *r, int *nzb, int isa) {
  const double *u = S + (long) j * p;
#if GL_CPU_FAST
  if (nzb) {
    int nnz = 0;
    for (int l = 0; l < p; l++) if (l != j && beta[l] != 0.0) nzb[nnz++] = l;
    egk_gl_nzmv(p, W, beta, nzb, nnz, r, isa);
    for (int i = 0; i < p; i++) r[i] = (i == j) ? 0.0 : u[i] - r[i];
  } else
#endif
  /* fresh residual (each element summed serially by its owner lane) */
  GL_FOR(i, p) {
    if (i == j) { r[i] = 0.0; continue; }
    double acc = 0.0;
    for (int l = 0; l < p; l++) {
      if (l == j) continue;
      acc += W[i + (long) l * p] * beta[l];
    }
    r[i] = u[i] - acc;
  }
  GL_SYNC();
  int pass = 0, full = 1;
  while (pass < GL_MAXPASS) {
    pass++;
    double dmax = 0.0, dsum = 0.0;
    for (int k = 0; k < p; k++) {
      if (k == j) continue;
      double bk = beta[k];
      if (!full && bk == 0.0) continue; /* active-set pass: nonzero coefficients only */
      double vkk = W[k + (long) k * p];
      double z = r[k] + vkk * bk;
      double nb;
      if (z > rho) nb = (z - rho) / vkk;
      else if (z < -rho) nb = (z + rho) / vkk;
      else nb = 0.0;
      double d = nb - bk;
      if (d == 0.0) continue;
      GL_SYNC(); /* every lane has read beta[k] and r[k] */
      if (GL_LANE == 0) beta[k] = nb;
      const double *vk = W + (long) k * p;
#if GL_CPU_FAST
      if (nzb) {
        double rj = r[j];
        egk_gl_axpy(p, d, vk, r, isa);
        r[j] = rj;
      } else
#endif
      GL_FOR(i, p) {
        if (i != j) r[i] -= d * vk[i];
      }
      GL_SYNC();
      double ad = d < 0 ? -d : d;
      if (ad > dmax) dmax = ad;
      dsum += ad;
    }
    /* mean_rule: average absolute change over the p - 1 coefficients */
    double crit = mean_rule ? dsum / (double) (p - 1) : dmax;
    if (crit < tol) {
      if (full) break;   /* a full pass made no material change: converged */
      full = 1;          /* active set converged: verify with a full pass */
    } else {
      full = 0;          /* iterate on the active set */
    }
  }
  return pass;
}

/* Graphical lasso at penalty rho with warm start (W, Bt) on entry.
 *   Bt p x p: column j holds the lasso coefficients of column j.
 *   On exit K (p x p) holds Theta.  Returns the number of outer sweeps. */
EGK_DEV int gl_solve(int p, const double *S, double rho, int ipen, double tol, int rule,
                     int maxit, double *W, double *Bt, double *K, double *r) {
  GL_FOR(i, p) W[i + (long) i * p] = S[i + (long) i * p] + (ipen ? rho : 0.0);
  GL_SYNC();
  int sweep = 0;
  int *nzb = 0, isa = 0;
#if GL_CPU_FAST
  /* sparse products while W is finite (r + p .. r + 2p - 1 is free scratch) */
  {
    int fin = 1;
    for (long t = 0; t < (long) p * p && fin; t++) fin = W[t] - W[t] == 0.0;
    if (fin) { nzb = (int *) (r + p); isa = egk_gl_isa(); }
  }
#endif
  if (p > 1 && rule != GL_RULE_ABS) {
    /* Published glasso stopping rule (Friedman, Hastie & Tibshirani 2008,
     * Sec. 2; glasso documentation of 'thr'): sweeps stop when the average
     * absolute change of the off-diagonal elements of W over a sweep is below
     * tol = thr * ave|offdiag S| (scaled by the caller).  The published
     * sources do not specify the tolerance of the inner lasso; here every
     * lasso sub-problem stops when the average absolute change of its p - 1
     * coefficients over a pass is below GL_REL_INNER * tol (own choice:
     * an order of magnitude tighter than the outer rule, so that the outer
     * change of W reflects the block coordinate descent, not inexact inner
     * solves). */
    double tin = GL_REL_INNER * tol;
    double npair = (double) p * (double) (p - 1);
    while (sweep < maxit) {
      sweep++;
      double sdw = 0.0;
      for (int j = 0; j < p; j++) {
        double *beta = Bt + (long) j * p;
        gl_lasso(p, j, W, S, rho, tin, 1, beta, r, nzb, isa);
#if GL_CPU_FAST
        if (nzb) {
          /* r[] <- W[, -j] beta[-j] over the nonzero coefficients */
          int nnz = 0;
          for (int l = 0; l < p; l++) if (l != j && beta[l] != 0.0) nzb[nnz++] = l;
          egk_gl_nzmv(p, W, beta, nzb, nnz, r, isa);
          int fin = 1;
          for (int i = 0; i < p; i++) {
            if (i == j) { r[i] = 0.0; continue; }
            double acc = r[i];
            double d = acc - W[i + (long) j * p];
            r[i] = d < 0 ? -d : d;
            W[i + (long) j * p] = acc;
            W[j + (long) i * p] = acc;
            fin &= acc - acc == 0.0;
          }
          if (!fin) nzb = 0;
        } else
#endif
        /* new column w12 = V beta; |change| parked in r (free after the
         * lasso) and summed serially so that all lanes agree bitwise */
        GL_FOR(i, p) {
          if (i == j) { r[i] = 0.0; continue; }
          double acc = 0.0;
          for (int l = 0; l < p; l++) {
            if (l == j) continue;
            acc += W[i + (long) l * p] * beta[l];
          }
          double d = acc - W[i + (long) j * p];
          r[i] = d < 0 ? -d : d;
          W[i + (long) j * p] = acc;
          W[j + (long) i * p] = acc;
        }
        GL_SYNC();
        /* each column update changes the pair (i, j) and (j, i) */
        for (int i = 0; i < p; i++) sdw += 2.0 * r[i];
        GL_SYNC();
      }
      if (sdw / npair < tol) break;
    }
  } else if (p > 1) {
    /* Inexact inner solves while W is still far from convergence: the lasso
     * tolerance follows the last sweep's change of W (never looser than
     * GL_TIN0, never tighter than tol); the path stops only after a sweep
     * with the final tolerance whose change of W is below tol. */
    double tin = GL_TIN0 > tol ? GL_TIN0 : tol;
    while (sweep < maxit) {
      sweep++;
      double dw = 0.0;
      for (int j = 0; j < p; j++) {
        double *beta = Bt + (long) j * p;
        gl_lasso(p, j, W, S, rho, tin, 0, beta, r, nzb, isa);
#if GL_CPU_FAST
        if (nzb) {
          int nnz = 0;
          for (int l = 0; l < p; l++) if (l != j && beta[l] != 0.0) nzb[nnz++] = l;
          egk_gl_nzmv(p, W, beta, nzb, nnz, r, isa);
          int fin = 1;
          for (int i = 0; i < p; i++) {
            if (i == j) continue;
            double acc = r[i];
            double old = W[i + (long) j * p];
            double d = acc - old;
            if (d < 0) d = -d;
            if (d > dw) dw = d;
            W[i + (long) j * p] = acc;
            W[j + (long) i * p] = acc;
            fin &= acc - acc == 0.0;
          }
          if (!fin) nzb = 0;
        } else
#endif
        /* new column: w12 = V beta; lane i owns W[i,j] and W[j,i] */
        GL_FOR(i, p) {
          if (i == j) continue;
          double acc = 0.0;
          for (int l = 0; l < p; l++) {
            if (l == j) continue;
            acc += W[i + (long) l * p] * beta[l];
          }
          double old = W[i + (long) j * p];
          double d = acc - old;
          if (d < 0) d = -d;
          if (d > dw) dw = d;
          W[i + (long) j * p] = acc;
          W[j + (long) i * p] = acc;
        }
        GL_SYNC();
      }
      dw = gl_group_max(dw);
      if (dw < tol && tin <= tol) break;
      tin = GL_TIN_RATIO * dw;
      if (tin > GL_TIN0) tin = GL_TIN0;
      if (tin < tol) tin = tol;
    }
  }
  /* precision matrix from the final coefficients */
  for (int j = 0; j < p; j++) {
    const double *beta = Bt + (long) j * p;
    double acc = 0.0;
    for (int l = 0; l < p; l++) {
      if (l == j) continue;
      acc += W[l + (long) j * p] * beta[l];
    }
    double tjj = 1.0 / (W[j + (long) j * p] - acc);
    GL_FOR(i, p) K[i + (long) j * p] = (i == j) ? tjj : -beta[i] * tjj;
  }
  GL_SYNC();
  return sweep;
}

/* log det(K) by LU with partial pivoting on a copy A (p x p, overwritten).
 * Returns the log-determinant as log(det(K)) in R: NaN if det < 0, -Inf if
 * det == 0.  Row eliminations are split over lanes. */
EGK_DEV double gl_logdet(int p, const double *K, double *A) {
  long pp = (long) p * p;
  for (long t = GL_LANE; t < pp; t += GL_NLANE) A[t] = K[t];
  GL_SYNC();
  int sign = 1;
  double ld = 0.0;
  for (int c = 0; c < p; c++) {
    int piv = c;
    double best = A[c + (long) c * p];
    best = best < 0 ? -best : best;
    for (int i = c + 1; i < p; i++) {
      double v = A[i + (long) c * p];
      v = v < 0 ? -v : v;
      if (v > best) { best = v; piv = i; }
    }
    if (best == 0.0) { GL_SYNC(); return -EGK_INF; }
    GL_SYNC();
    if (piv != c) {
      sign = -sign;
      GL_FOR(l, p) {
        double t = A[c + (long) l * p];
        A[c + (long) l * p] = A[piv + (long) l * p];
        A[piv + (long) l * p] = t;
      }
      GL_SYNC();
    }
    double d = A[c + (long) c * p];
    if (d < 0) { sign = -sign; ld += EGK_LOG(-d); } else ld += EGK_LOG(d);
    for (int i = c + 1 + GL_LANE; i < p; i += GL_NLANE) {
      double m = A[i + (long) c * p] / d;
      for (int l = c + 1; l < p; l++) A[i + (long) l * p] -= m * A[c + (long) l * p];
    }
    GL_SYNC();
  }
  return sign > 0 ? ld : EGK_NAN;
}

/* EBICglasso along the lambda path (lambda ascending, length nl) with the
 * gamma back-off sequence gammas[0..ngamma-1].
 *   lik, E  (length nl): log-likelihood and edge count per lambda
 *   net     (p x p): selected network (EGAnet::wi2net of the selected Theta)
 *   info    (4): selected index (1-based), lambda, gamma, EBIC
 *   scr     scratch of gl_scratch_doubles(p, ngamma) doubles */
EGK_DEV void egk_ebicglasso(int p, const double *S, double n, const double *lambda, int nl,
                            double tol, int rule, int maxit, int ipen, int count_diag, int ngamma,
                            const double *gammas, double *lik, double *E, double *net,
                            double *info, double *scr) {
  if (ngamma > EGK_MAXG) ngamma = EGK_MAXG;
  if (ngamma < 1) ngamma = 1;
  long pp = (long) p * p;
  double *W = scr, *Bt = W + pp, *K = Bt + pp, *A = K + pp, *best = A + pp;
  double *r = best + (long) ngamma * pp;
  double half_n = n / 2.0, logn = EGK_LOG(n), logp = EGK_LOG((double) p);
  double best_ebic[EGK_MAXG];
  int best_k[EGK_MAXG];
  for (int g = 0; g < ngamma; g++) { best_ebic[g] = EGK_INF; best_k[g] = -1; }

  /* relative rule: tol is glasso's 'thr', scaled by ave|offdiag S| */
  double tol_eff = tol;
  if (rule != GL_RULE_ABS && p > 1) {
    double so = 0.0;
    for (int j = 0; j < p; j++)
      for (int i = 0; i < p; i++)
        if (i != j) { double v = S[i + (long) j * p]; so += v < 0 ? -v : v; }
    tol_eff = tol * so / ((double) p * (double) (p - 1));
  }

  /* cold start at the largest penalty: W = S, beta = 0 */
  for (long t = GL_LANE; t < pp; t += GL_NLANE) { W[t] = S[t]; Bt[t] = 0.0; }
  GL_SYNC();

  for (int k = nl - 1; k >= 0; k--) {
    gl_solve(p, S, lambda[k], ipen, tol_eff, rule, maxit, W, Bt, K, r);
    double ld = gl_logdet(p, K, A);
    double tr = 0.0;
    double nnz = 0.0;
    for (int i = 0; i < p; i++) {
      double acc = 0.0;
      for (int l = 0; l < p; l++) acc += S[i + (long) l * p] * K[l + (long) i * p];
      tr += acc;
      for (int l = 0; l < p; l++) {
        double v = K[i + (long) l * p];
        if (v == v && v != 0.0) nnz += 1.0; /* sum(K != 0, na.rm = TRUE) */
      }
    }
    double L = half_n * (ld - tr);
    double Ek = (nnz - (count_diag ? (double) p : 0.0)) * 0.5;
    if (GL_LANE == 0) { lik[k] = L; E[k] = Ek; }
    for (int g = 0; g < ngamma; g++) {
      double ebic = -2.0 * L + Ek * logn + 4.0 * Ek * gammas[g] * logp;
      /* descending lambda: "<=" keeps the first minimum in ascending order,
       * as which.min(); NaN never wins */
      if (ebic <= best_ebic[g]) {
        best_ebic[g] = ebic;
        best_k[g] = k;
        double *bg = best + (long) g * pp;
        for (long t = GL_LANE; t < pp; t += GL_NLANE) bg[t] = K[t];
      }
    }
    GL_SYNC();
  }

  /* selection with back-off: next gamma while a node is left unconnected */
  for (int g = 0; g < ngamma; g++) {
    const double *Kb = best + (long) g * pp;
    int kk = best_k[g];
    /* wi2net: -cov2cor(K), zero diagonal, symmetric from the upper triangle */
    GL_FOR(j, p) {
      for (int i = 0; i < p; i++) {
        double v;
        if (kk < 0) v = EGK_NAN;
        else if (i == j) v = 0.0;
        else {
          int a = i < j ? i : j, b = i < j ? j : i;
          double sa = sqrt(1.0 / Kb[a + (long) a * p]);
          double sb = sqrt(1.0 / Kb[b + (long) b * p]);
          v = -(sa * Kb[a + (long) b * p] * sb);
        }
        net[i + (long) j * p] = v;
      }
    }
    GL_SYNC();
    int empty = 0;
    for (int j = 0; j < p && !empty; j++) {
      double cs = 0.0;
      for (int i = 0; i < p; i++) {
        double v = net[i + (long) j * p];
        if (v == v) cs += v < 0 ? -v : v;
      }
      if (cs == 0.0) empty = 1;
    }
    if (GL_LANE == 0) {
      info[0] = kk < 0 ? EGK_NAN : (double) (kk + 1);
      info[1] = kk < 0 ? EGK_NAN : lambda[kk];
      info[2] = gammas[g];
      info[3] = kk < 0 ? EGK_NAN : best_ebic[g];
    }
    GL_SYNC();
    if (!empty || gammas[g] <= 0.0) break;
  }
}

#endif /* EGK_GLASSO_H */
