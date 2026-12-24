# Batched correlations ----------------------------------------------------------

.ega_int <- function(name) {
  # Access to EGAnet internals that define the reference semantics.
  f <- get0(name, envir = asNamespace("EGAnet"), inherits = FALSE)
  if (is.null(f)) {
    stop("EGAnet internal '", name, "' not found; EGA.optimization requires EGAnet >= 2.4.0", call. = FALSE)
  }
  f
}

# Mode for continuous data on the CPU (option EGA.optimization.continuous):
#   "torch" (default): Pearson correlations and parametric bootstrap samples by
#     torch matrix products, as in previous versions;
#   "egnet": EGAnet's own R code replicate by replicate (MASS_mvrnorm_quick,
#     auto.correlate with forcePD): bitwise what EGAnet::bootEGA computes,
#     without torch. Not the default because torch's products differ from R's
#     BLAS in the last bits, so it changes results relative to earlier
#     versions of this package.
.egnet_dense <- function(device, rng = "EGAnet") {
  device == "cpu" && rng == "EGAnet" &&
    identical(match.arg(getOption("EGA.optimization.continuous", "torch"), c("torch", "egnet")), "egnet")
}

# Number of distinct non-missing values per column for an N x p x B array
# (p x B integer matrix), counted in C (exact for any device).
.categories <- function(X, device = "cpu") {
  d <- dim(X)
  if (d[1] < 2 && !anyNA(X)) return(matrix(1L, d[2], d[3]))
  .Call(egk_cpu_categories, .dbl(X), as.integer(d[1]), as.integer(d[2]), as.integer(d[3]), .omp_threads())
}

.omp_threads <- function() as.integer(getOption("EGA.optimization.threads", max(1L, parallel::detectCores())))

# Resampling bootstrap kept as (original data, row indices) -------------------
# Replicate b is X0[idx[, b], ]; it is materialised only when a replicate needs
# an R code path. .rs_* helpers give the N x p x B view of either form.
.is_rs <- function(X) inherits(X, "egpu_resample")
.rs_dim <- function(X) if (.is_rs(X)) c(nrow(X$idx), ncol(X$X0), ncol(X$idx)) else dim(X)
.rs_sub <- function(X, ids) {
  if (!.is_rs(X)) return(X[, , ids, drop = FALSE])
  n <- nrow(X$idx)
  out <- X$X0[as.vector(X$idx[, ids, drop = FALSE]), , drop = FALSE]
  aperm(array(out, c(n, length(ids), ncol(X$X0))), c(1, 3, 2))
}
.rs_materialise <- function(X) if (.is_rs(X)) .rs_sub(X, seq_len(ncol(X$idx))) else X

# Pearson correlations of an N x p x B array (no missing values) via torch
.pearson_batch <- function(X, device) {
  .load_torch()
  x <- torch::torch_tensor(aperm(X, c(3, 1, 2)), dtype = torch::torch_float64(), device = device)
  .pearson_t(x)
}

# Pearson correlations of a B x N x p float64 tensor; returns a p x p x B array
.pearson_t <- function(x) {
  .load_torch()
  p <- x$size(3)
  x <- x - x$mean(dim = 2, keepdim = TRUE)
  C <- torch::torch_matmul(x$transpose(2, 3), x)
  s <- torch::torch_sqrt(torch::torch_diagonal(C, dim1 = 2, dim2 = 3))
  R <- C / (s$unsqueeze(3) * s$unsqueeze(2))
  R <- aperm(as.array(R$cpu()), c(2, 3, 1))
  for (i in seq_len(p)) R[i, i, ] <- 1
  R
}

# Distinct values per column of a B x N x p tensor without missing values (p x B)
.categories_t <- function(x) {
  .load_torch()
  N <- x$size(2)
  if (N < 2) return(matrix(1L, x$size(3), x$size(1)))
  srt <- torch::torch_sort(x, dim = 2)[[1]]
  ch <- (torch::torch_diff(srt, dim = 2) != 0)$sum(dim = 2) + 1L
  t(matrix(as.integer(as.array(ch$cpu())), x$size(1), x$size(3)))
}

# is_positive_definite() for a batch (eigenvalues > machine epsilon)
.is_pd_batch <- function(R, device) {
  B <- dim(R)[3]
  if (device == "cpu") return(.is_pd_cpu(R))
  .load_torch()
  if (anyNA(R)) {
    return(vapply(seq_len(B), function(b) {
      r <- R[, , b]
      !anyNA(r) && all(eigen(r, symmetric = TRUE, only.values = TRUE)$values > .Machine$double.eps)
    }, logical(1)))
  }
  t <- torch::torch_tensor(aperm(R, c(3, 1, 2)), dtype = torch::torch_float64(), device = device)
  ev <- as.array(torch::linalg_eigvalsh(t)$cpu())
  if (B == 1) ev <- matrix(ev, nrow = 1)
  apply(ev, 1, function(e) all(e > .Machine$double.eps))
}

# CPU version without torch: a Cholesky certificate (egk_cpu_pd_cert) settles
# the clear cases; the rest is decided by eigenvalues. A result within 1e-10
# (relative) of the eps threshold is ambiguous for any two eigen solvers, so
# there the solver of the previous versions is used (R's eigen() when the
# batch has missing values, torch's eigvalsh otherwise) -- the decision is
# therefore identical to theirs.
.is_pd_cpu <- function(R) {
  d <- dim(R); p <- d[1]; B <- d[3]
  eps <- .Machine$double.eps
  has_na <- anyNA(R)
  ok <- .Call(egk_cpu_pd_cert, .dbl(R), as.integer(p), seq_len(B), .omp_threads()) == 1L
  res <- ok
  amb <- integer()
  nc <- which(!ok)
  if (length(nc)) {
    # smallest and largest |eigenvalue| as eigen(symmetric = TRUE) computes
    # them (same LAPACK call, in C); NA for slices with missing values
    mm <- .Call(egk_cpu_eig_minmax, .dbl(R), as.integer(p), as.integer(nc))
    for (q in seq_along(nc)) {
      b <- nc[q]; lo <- mm[1, q]
      if (is.na(lo)) {
        r <- R[, , b]
        if (anyNA(r)) { res[b] <- FALSE; next }
        lo <- min(eigen(r, symmetric = TRUE, only.values = TRUE)$values)
        mx <- max(abs(eigen(r, symmetric = TRUE, only.values = TRUE)$values))
      } else mx <- mm[2, q]
      if (has_na) { res[b] <- lo > eps; next }
      band <- 1e-10 * max(1, mx)
      if (lo > eps + band) res[b] <- TRUE
      else if (lo < eps - band) res[b] <- FALSE
      else amb <- c(amb, b)
    }
  }
  if (length(amb)) {
    .load_torch()
    t <- torch::torch_tensor(aperm(R[, , amb, drop = FALSE], c(3, 1, 2)), dtype = torch::torch_float64(), device = "cpu")
    ev <- as.array(torch::linalg_eigvalsh(t)$cpu())
    if (length(amb) == 1) ev <- matrix(ev, nrow = 1)
    res[amb] <- apply(ev, 1, function(e) all(e > eps))
  }
  res
}

# EGAnet::auto.correlate(corr = "pearson") for each replicate of an N x p x B array.
# Returns p x p x B. Replicates that need code paths not batched here (mixed
# categorical/continuous variables, missing continuous data, zero variance)
# are computed by EGAnet itself on the CPU.
.auto_correlate_batch <- function(X, device, na.data = "pairwise", ordinal.categories = 7,
                                  forcePD = TRUE, empty.method = "none", empty.value = "none",
                                  threads = 1L, poly_precise = FALSE, poly_tol = 1e-5) {
  d <- .rs_dim(X); N <- d[1]; p <- d[2]; B <- d[3]
  dense_egnet <- isTRUE(attr(X, "egnet_dense")) || (.is_rs(X) && isTRUE(X$egnet_dense))
  # resampled ordinal data (all values integers in 0..10 or NA, see
  # .generate_bootstrap): categories, missingness and polychorics are computed
  # from the row indices, the replicates are never copied
  fast <- .is_rs(X) && isTRUE(X$int010)
  if (fast) {
    rc <- .Call(egk_cpu_resample_cats, X$Xi, nrow(X$Xi), as.integer(p), X$idx, as.integer(N), as.integer(B))
    cats <- rc[[1]]; has_na <- rc[[2]]
  } else {
    if (.is_rs(X)) X <- .rs_materialise(X)
    cats <- .categories(X, device)
    if (!is.matrix(cats)) cats <- matrix(cats, nrow = p)
    has_na <- apply(X, 3, anyNA)
  }
  categorical <- cats <= ordinal.categories
  all_cat <- colSums(categorical) == p
  all_cont <- colSums(categorical) == 0
  zero_sd <- colSums(cats <= 1) > 0
  R <- NULL
  em <- switch(empty.method, none = 0L, zero = 1L, all = 2L)
  ev <- if (empty.method == "none") 0 else if (is.character(empty.value)) {
    switch(empty.value, none = 0, point_five = 0.5, one_over = 2)
  } else empty.value
  put <- function(R, ids, val) {
    if (is.null(R)) {
      if (length(ids) == B) return(val)
      R <- array(NA_real_, c(p, p, B))
    }
    R[, , ids] <- val
    R
  }
  # categorical replicates -> polychoric kernel
  idx <- which(all_cat & !zero_sd & (na.data == "pairwise" | !has_na))
  if (length(idx) && fast) {
    # no recoding / range exclusions possible: the data are integers in 0..10
    pr <- which(upper.tri(diag(p)), arr.ind = TRUE)
    .simd_apply()
    plan <- if (device == "cuda") list(mode = 1L, tune = NULL)
            else if (!poly_precise) .het_plan("poly", length(idx) * nrow(pr), N) else list(mode = 0L)
    R <- if (plan$mode != 0L) {
      # on the GPU (or CPU + GPU) straight from the row indices: the data and
      # the indices are copied to the device once, no replicate is built
      put(R, idx, .k_poly_het(X$Xi, X$idx, idx, pr, mode = plan$mode, tasks = length(idx) * nrow(pr),
                              empty.method = em, empty.value = ev, precise = poly_precise, tol = poly_tol,
                              threads = threads, tune = plan$tune)$R)
    } else put(R, idx, .Call(egk_cpu_polychoric_idx, X$Xi, nrow(X$Xi), as.integer(p), X$idx, as.integer(N),
                           as.integer(idx), as.integer(pr[, 1] - 1L), as.integer(pr[, 2] - 1L), em,
                           as.double(ev), as.integer(poly_precise), as.double(poly_tol), 100L,
                           as.integer(threads)))
  } else if (length(idx)) {
    Xi <- .rs_sub(X, idx)
    # EGAnet: continuous2categorical() recodes non-integer categorical values
    if (any(Xi != round(Xi), na.rm = TRUE)) {
      for (b in seq_along(idx)) for (j in seq_len(p)) {
        v <- Xi[, j, b]; nn <- !is.na(v)
        if (any(v[nn] != as.integer(v[nn]))) Xi[nn, j, b] <- as.numeric(factor(v[nn]))
      }
    }
    if (any(Xi < 0 | Xi > 10, na.rm = TRUE)) {
      bad <- idx[apply(Xi, 3, function(m) any(m < 0 | m > 10, na.rm = TRUE))]
      idx <- setdiff(idx, bad)
      Xi <- .rs_sub(X, idx)
    }
    if (length(idx)) {
      Xi[is.na(Xi)] <- 99
      R <- put(R, idx, .k_polychoric(Xi, device = device, empty.method = em, empty.value = ev,
                                     precise = poly_precise, tol = poly_tol, threads = threads))
    }
  }
  # continuous replicates without missing values -> torch Pearson (or, with
  # option EGA.optimization.continuous = "egnet", EGAnet's own code below)
  idx2 <- if (dense_egnet) integer() else which(all_cont & !has_na & !zero_sd)
  if (length(idx2)) R <- put(R, idx2, .pearson_batch(.rs_sub(X, idx2), device))
  # everything else -> EGAnet on the CPU (exact reference path)
  done <- logical(B); done[c(idx, idx2)] <- TRUE
  rest <- which(!done)
  if (is.null(R)) R <- array(NA_real_, c(p, p, B))
  for (b in rest) {
    R[, , b] <- suppressWarnings(EGAnet::auto.correlate(
      .rs_sub(X, b)[, , 1], corr = "pearson", ordinal.categories = ordinal.categories, forcePD = forcePD,
      na.data = na.data, empty.method = empty.method, empty.value = empty.value,
      verbose = FALSE
    ))
  }
  # forcePD on the batched replicates
  batched <- which(done)
  if (forcePD && length(batched)) {
    pd <- .is_pd_batch(if (length(batched) == B) R else R[, , batched, drop = FALSE], device)
    for (b in batched[!pd]) {
      R[, , b] <- as.matrix(Matrix::nearPD(R[, , b], corr = TRUE, ensureSymmetry = TRUE, keepDiag = TRUE)$mat)
    }
  }
  attr(R, "cpu_fallback") <- length(rest)
  R
}

# Correlations for any `corr` option of EGAnet for an N x p x B array, or for
# a B x N x p device tensor (parametric bootstrap data never leave the device
# when they are continuous and complete, the usual case).
.correlate_batch <- function(X, corr, device, na.data, threads, ellipse) {
  if (inherits(X, "torch_tensor")) {
    ord <- if (!is.null(ellipse$ordinal.categories)) ellipse$ordinal.categories else 7
    complete <- !as.logical(torch::torch_isnan(X)$any()$item())
    if (complete && corr %in% c("auto", "pearson")) {
      cats <- .categories_t(X)
      if (corr == "pearson" || all(cats > ord)) {
        R <- .pearson_t(X)
        if (is.null(ellipse$forcePD) || isTRUE(ellipse$forcePD)) {
          pd <- .is_pd_batch(R, device)
          for (b in which(!pd)) {
            R[, , b] <- as.matrix(Matrix::nearPD(R[, , b], corr = TRUE, ensureSymmetry = TRUE, keepDiag = TRUE)$mat)
          }
        }
        attr(R, "cpu_fallback") <- 0L
        return(R)
      }
    }
    X <- aperm(as.array(X$cpu()), c(2, 3, 1))
  }
  dense_egnet <- isTRUE(attr(X, "egnet_dense")) || (.is_rs(X) && isTRUE(X$egnet_dense))
  if (corr != "auto") X <- .rs_materialise(X)
  B <- .rs_dim(X)[3]
  if (corr == "auto") {
    args <- list(X = X, device = device, na.data = na.data, threads = threads)
    for (a in c("ordinal.categories", "forcePD", "empty.method", "empty.value")) {
      if (!is.null(ellipse[[a]])) args[[a]] <- ellipse[[a]]
    }
    if (isTRUE(ellipse$polychoric.precise)) args$poly_precise <- TRUE
    if (!is.null(ellipse$polychoric.tol)) args$poly_tol <- ellipse$polychoric.tol
    return(do.call(.auto_correlate_batch, args))
  }
  if (corr == "pearson" && !anyNA(X) && !dense_egnet) return(.pearson_batch(X, device))
  osc <- .ega_int("obtain_sample_correlations")
  R <- array(NA_real_, c(dim(X)[2], dim(X)[2], B))
  for (b in seq_len(B)) {
    R[, , b] <- do.call(osc, c(list(data = X[, , b], n = NULL, corr = corr, na.data = na.data,
                                    verbose = FALSE, needs_usable = FALSE), ellipse))$correlation_matrix
  }
  R
}
