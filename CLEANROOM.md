# Clean-room reimplementation of the graphical lasso kernel

EGA.optimization 0.2.0 contained a graphical-lasso kernel (`egk_lasso`, `egk_lasinv1`,
`egk_connect`, `egk_glasso`, the EBIC driver in `inst/kernels/egakernels.h`,
the warp version `gw_*` / `k_ebicglasso_warp` in `inst/kernels/egakernels_cuda.cu`)
that was a line-by-line translation of the Fortran of the CRAN package
`glasso` 1.11, licensed GPL-2 (version 2 only). GPL-2-only code cannot be
combined with AGPL-3 code, so that kernel was removed and replaced by a new
implementation, `inst/kernels/egk_glasso.h` (plus the entry point
`k_ebicglasso` in `egakernels_cuda.cu` and the CPU wrapper
`egk_cpu_ebicglasso` in `src/egk_cpu.c`).

## Sources used for the new code

Algorithm (published papers, not code):

1. J. Friedman, T. Hastie, R. Tibshirani (2008). Sparse inverse covariance
   estimation with the graphical lasso. *Biostatistics* 9(3), 432–441,
   doi:10.1093/biostatistics/kxm045 — block coordinate descent on
   W = Θ⁻¹, lasso sub-problem per column, w₁₂ = W₁₁β, diagonal of W fixed at
   s_jj (+ ρ when penalised), recovery Θ_jj = 1/(w_jj − w₁₂ᵀβ),
   Θ₁₂ = −βΘ_jj, warm starts along the penalty path.
2. J. Friedman, T. Hastie, H. Höfling, R. Tibshirani (2007). Pathwise
   coordinate optimization. *Ann. Appl. Stat.* 1(2), 302–332 — the
   soft-thresholding coordinate update of the lasso.
3. J. Friedman, T. Hastie, R. Tibshirani (2010). Regularization paths for
   generalized linear models via coordinate descent. *J. Stat. Softw.* 33(1)
   — residual bookkeeping, active-set passes followed by a full verification
   pass, warm starts.

EBIC selection and the network transform (AGPL ≥ 3, same licence as this
package): the R sources of EGAnet 2.4.1 as printed from the installed package
— `EGAnet:::glasso_legacy` (λ sequence, `which.min` of EBIC), `logGaus`,
`edge_count`, `wi2net` (`-cov2cor`, zero diagonal, `Matrix::forceSymmetric`,
i.e. the upper triangle) and the γ back-off of `EGAnet:::glasso_wrapper`.

Stopping rule of `precision = "egnet"` (published descriptions, not code):

4. Friedman, Hastie & Tibshirani (2008), Sec. 2 (the paper cited in item 1):
   the block coordinate descent is stopped when the average absolute change
   in W is less than a threshold times the average absolute off-diagonal
   element of the empirical covariance matrix S.
5. The help pages of the CRAN package `glasso` 1.11 (`?glasso`,
   `?glassopath`, printed with `tools::Rd2txt`): argument `thr`, "Threshold
   for convergence. Default value is 1e-4. Iterations stop when average
   absolute parameter change is less than thr * ave(abs(offdiag(s)))";
   argument `rholist` of `glassopath`, "actual path is computed from largest
   to smallest value of rho" (warm starts along the path, as in item 1).
   `penalize.diagonal` and `maxit` (limit on outer iterations) as documented.
   The help pages say nothing about the inner lasso tolerance or the
   order of operations inside a sweep; those are the kernel's own choices.
6. How EGAnet calls glasso (AGPL ≥ 3, R source printed from the installed
   package): `EGAnet:::glasso_legacy` calls `glasso::glassopath(s = S,
   rholist = lambda, trace = 0, penalize.diagonal = ...)`, i.e. with glasso's
   default `thr = 1e-4` (EGA/bootEGA/UVA do not pass a `thr`).

The rule was tuned only against glasso as a black box (`EGAnet::EBICglasso.qgraph`
outputs): of two inner rules tried (largest vs average coefficient change,
threshold 1× or 0.1× the outer one) the one closest to EGAnet's networks at
the same speed as the 0.2.0 kernel was kept.

Generic numerics written from textbook knowledge: log-determinant by LU
decomposition with partial pivoting.

## How independence was kept

* The `glasso` Fortran (`glasso.f`) and the R code of the `glasso` package were
  not opened while writing the new kernel, nor while adding the `"egnet"`
  stopping rule (only the package's help pages were read, see item 5).
* The bodies of the old translated functions were not read. The old code was
  deleted from the working tree by line range
  (`sed -i '452,828d' egakernels.h`, `sed -i '43,362d' egakernels_cuda.cu`)
  after printing only the section-header lines that delimit it. What was read
  of the old code is its *interface*: the signature of the EBIC driver and of
  the CUDA kernel, the R glue (`R/backend.R`, `R/ega_core.R`) and the CPU
  wrapper in `src/egk_cpu.c` (output layout: `lik`, `E`, `net`,
  `info = (opt, lambda, gamma, criterion)`).
* The old kernel was used only as a black box: an installed copy of
  EGA.optimization 0.2.0 in a separate library for timing, and `glasso` itself
  through `EGAnet::EBICglasso.qgraph` / `glasso::glassopath` for the
  comparison tests.
* Caveat for the record: the implementation was written by an AI model
  (Claude) whose training data may include publicly available source code of
  `glasso`. No such code was consulted or reproduced; the design differs from
  `glasso` in the points listed below.

## Design of the new kernel (differences from glasso)

* Two stopping rules (argument `precision`, since the second 0.3.0 revision):
  * `"egnet"` (default) — glasso's **published** stopping rule, implemented
    from its description only (sources below): a sweep over all columns is
    repeated until the *average* absolute change of the off-diagonal elements
    of W over the sweep is below `thr × ave|offdiag S|`, `thr = 1e-4` as in
    EGAnet's calls. The inner lasso tolerance is not specified in the
    published sources; the kernel's own choice is: each lasso stops when the
    average absolute change of its p − 1 coefficients over a pass is below
    0.1 × that outer threshold (`GL_REL_INNER`). Results are therefore not
    bitwise glasso's: both stop about 1e-5 from the optimum, along different
    iteration paths.
  * `"converged"` — the original design of the clean-room kernel: sweeps are
    repeated until the largest absolute change of any element of W is below
    `tol` (default 1e-13, option `EGA.optimization.glasso.tol`, or `thr` if the user
    gives it); each lasso is iterated until the largest coefficient change is
    below an inner tolerance that starts at 1e-4 and then follows 1e-2 × the
    previous sweep's change of W, down to `tol` (inexact inner solves far from
    the solution); the path stops only after a sweep run with the final
    tolerance.
* Lasso by cyclic coordinate descent with a maintained residual vector,
  recomputed fresh at each sub-problem, and active-set passes.
* No connected-component pre-screening: block-diagonal structure is found by
  the coordinate descent itself (cross-block coefficients are exactly 0 by
  soft-thresholding).
* The lasso coefficients of every column are stored and reused as warm start
  for the next column update and the next λ (λ processed from largest to
  smallest, cold start W = S, β = 0).
* Lane model: one code path for one CPU thread (1 lane) and one CUDA warp
  (32 lanes) per replicate; element-wise loops are split over lanes, sums are
  serial, so the CPU and GPU give bitwise-identical networks.
* The best Θ for each γ of the back-off sequence is kept while the path is
  computed (`<=` in descending λ reproduces `which.min`'s first minimum).

## Numerical limits

The default stopping rules target agreement with EGAnet. Small differences in the fitted matrix can change the selected model or the partition near a tie. Compare results on your data before substituting this backend.

## Optional precise polychoric path

This snapshot replaces the experimental BVNU translation. The bivariate normal CDF integrates the correlation derivative from independence using rho = sin(t), with a 16-point Gauss-Legendre rule on panels that narrow near +/- pi/2. See the tests against mvtnorm and the CPU/CUDA comparison in tests/testthat/test-bvn.R.
