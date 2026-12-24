/* CUDA entry points (compiled at run time by NVRTC together with egakernels.h).
 * One GPU thread processes one task (one item pair of one replicate for the
 * polychoric kernel; one replicate for the walktrap kernel; one warp per
 * replicate for the EBICglasso kernel, see egk_glasso.h). */

extern "C" __global__ void k_polychoric(int B, int N, int p, const int *X, int npairs,
                                        const int *pi, const int *pj, int empty_method,
                                        double empty_value, int precise, double tol,
                                        int max_iter, double *R) {
  long t = (long) blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (long) B * npairs) return;
  int b = (int) (t / npairs), q = (int) (t % npairs);
  int i = pi[q], j = pj[q];
  double r = egk_polychoric_pair(X + (long) b * N * p, N, i, j, empty_method, empty_value,
                                 precise, tol, max_iter);
  double *Rb = R + (long) b * p * p;
  Rb[i + j * p] = r;
  Rb[j + i * p] = r;
}

/* ws: per-thread workspace (only used when compiled with EGK_GPU_WORKSPACE;
 * the host binds egk_g_ws to it). An overflow is reported as memb[b * p] = -1. */
extern "C" __global__ void k_walktrap(int B, int p, const double *net, int steps, int *memb,
                                      double *Q, char *ws) {
  long b = (long) blockIdx.x * blockDim.x + threadIdx.x;
  (void) ws;
  if (b >= B) return;
  Q[b] = egk_walktrap(p, net + b * p * p, steps, memb + b * p);
#ifdef EGK_GPU_WORKSPACE
  if (egk_ws_overflowed()) memb[b * p] = -1;
#endif
}

/* Elementwise check used by the self-test */
extern "C" __global__ void k_bvn(int n, const double *h, const double *k, const double *r,
                                 int method, const double *p1, const double *p2, double *out) {
  long t = (long) blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  out[t] = method == 0 ? egk_drezner(h[t], k[t], r[t], p1[t], p2[t])
                       : egk_bvn_lower(h[t], k[t], r[t]);
}


/* EBICglasso along the lambda path: one warp (32 lanes) per replicate, see
 * egk_glasso.h (clean-room implementation, identical operations on the CPU).
 * scr: per-replicate scratch of gl_scratch_doubles(p, ngamma) doubles. */
extern "C" __global__ void k_ebicglasso(int B, int p, const double *S, double n,
                                        const double *lambda, int nl, double tol, int rule, int maxit,
                                        int ipen, int count_diag, int ngamma,
                                        const double *gammas, double *lik, double *E,
                                        double *net, double *info, double *scr) {
  long b = ((long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (b >= B) return; /* the whole warp exits together */
  int ng = ngamma > EGK_MAXG ? EGK_MAXG : (ngamma < 1 ? 1 : ngamma);
  long pp = (long) p * p;
  egk_ebicglasso(p, S + b * pp, n, lambda + b * nl, nl, tol, rule, maxit, ipen, count_diag, ngamma,
                 gammas, lik + b * nl, E + b * nl, net + b * pp, info + 4 * b,
                 scr + b * gl_scratch_doubles(p, ng));
}

/* glibc-port exp (fn 0) / log (fn 1), elementwise, for the self-test */
extern "C" __global__ void k_libm(int n, const double *x, int fn, double *out) {
  long t = (long) blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  out[t] = fn ? EGK_LOG(x[t]) : EGK_EXP(x[t]);
}

/* Polychoric correlations of tasks t0 .. t0 + cnt - 1 (task = replicate
 * t / npairs, pair t % npairs) into out[0 .. cnt - 1], for the CPU+GPU work
 * queue (src/egk_cpu.c, egk_het_polychoric). dense = 1: replicate b is
 * X + b N p (N x p, missing 99, invalid categories give NaN, as
 * egk_polychoric_pair); dense = 0: replicate b is X[idx[, ids[b]], ] with X
 * an N0 x p matrix whose values are known to be valid (as tab_idx). */
extern "C" __global__ void k_poly_tasks(long long t0, int cnt, int dense, int N0, int N, int p,
                                        const int *X, const int *idx, const int *ids, int npairs,
                                        const int *pi, const int *pj, int empty_method,
                                        double empty_value, int precise, double tol, int max_iter,
                                        double *out) {
  long t = (long) blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt) return;
  long g = (long) t0 + t;
  int b = (int) (g / npairs), q = (int) (g % npairs);
  int i = pi[q], j = pj[q];
  if (dense) {
    out[t] = egk_polychoric_pair(X + (long) b * N * p, N, i, j, empty_method, empty_value, precise, tol,
                                 max_iter);
    return;
  }
  int jfm[EGK_CUT * EGK_CUT];
  for (int k = 0; k < EGK_CUT * EGK_CUT; k++) jfm[k] = 0;
  int missing = 0;
  const int *rows = idx + (long) (ids[b] - 1) * N;
  const int *xi = X + (long) i * N0, *xj = X + (long) j * N0;
  for (int k = 0; k < N; k++) {
    int r = rows[k] - 1, a = xi[r], c = xj[r];
    if (a != EGK_MISSING && c != EGK_MISSING) jfm[a * EGK_CUT + c]++;
    else missing++;
  }
  out[t] = egk_polychoric_counts(jfm, N, missing, empty_method, empty_value, precise, tol, max_iter);
}

// One warp per item pair. Consecutive lanes read consecutive replicates.
extern "C" __global__ void egk_pairs(const int *x, int b, int p, int *out) {
  int id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if(id>=p*p)return;
  int i=id%p,j=id/p;
  if(i>j)return;
  int lane=threadIdx.x%32,same=0,valid=0;
  for(long long k=lane;k<b;k+=32){
    int u=x[(long long)i*b+k],w=x[(long long)j*b+k];
    int ok=(u!=(-2147483647-1))&(w!=(-2147483647-1));
    same+=ok&(u==w);valid+=ok;
  }
  for(int k=16;k;k>>=1){
    same+=__shfl_down_sync(0xffffffff,same,k);
    valid+=__shfl_down_sync(0xffffffff,valid,k);
  }
  if(!lane){
    out[id]=out[i*p+j]=same;
    out[p*p+id]=out[p*p+i*p+j]=valid;
  }
}
