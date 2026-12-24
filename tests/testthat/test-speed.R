# Speed-stage invariants: every fast path is bitwise equal to the scalar one.
# Synthetic data only.

syn_ord <- function(p, N, cats, seed) {
  set.seed(seed)
  k <- max(1L, ceiling(p / 6))
  L <- matrix(0, p, k)
  for (j in seq_len(p)) L[j, ((j - 1) %% k) + 1] <- runif(1, 0.45, 0.8)
  S <- L %*% (matrix(0.3, k, k) + diag(0.7, k)) %*% t(L); diag(S) <- 1
  Z <- MASS::mvrnorm(N, rep(0, p), S)
  th <- if (cats == 2) matrix(rnorm(p, 0, 0.5), p, 1) else t(apply(matrix(rnorm((cats - 1) * p), p), 1, sort))
  X <- sapply(seq_len(p), function(j) findInterval(Z[, j], th[j, ]))
  colnames(X) <- sprintf("V%02d", seq_len(p))
  X
}

resamples <- function(X, B, seed) {
  set.seed(seed)
  A <- array(0L, c(nrow(X), ncol(X), B))
  for (b in seq_len(B)) A[, , b] <- X[sample.int(nrow(X), nrow(X), TRUE), ]
  A
}

test_that("polychoric: AVX-512, AVX2 and scalar kernels give identical bits", {
  hw <- .Call(EGA.optimization:::egk_simd_set, NA_integer_)[2]
  old <- options(EGA.optimization.simd = "auto"); on.exit(options(old))
  for (cfg in list(c(10, 2), c(8, 5), c(6, 11))) {
    A <- resamples(syn_ord(cfg[1], 250, cfg[2], cfg[1] + cfg[2]), 40, 1)
    A[sample(length(A), 30)] <- 99L
    res <- lapply(c("scalar", "avx2", "avx512")[seq_len(hw + 1)], function(lv) {
      options(EGA.optimization.simd = lv)
      EGA.optimization:::.k_polychoric(A, device = "cpu", threads = 2L)
    })
    for (r in res[-1]) expect_identical(r, res[[1]])
  }
})

test_that("kernels do not depend on the number of threads", {
  A <- resamples(syn_ord(9, 300, 5, 3), 24, 2)
  r1 <- EGA.optimization:::.k_polychoric(A, device = "cpu", threads = 1L)
  r4 <- EGA.optimization:::.k_polychoric(A, device = "cpu", threads = 4L)
  expect_identical(r1, r4)
  lam <- EGA.optimization:::.lambda_matrix(r1, 100, 0.1)
  g1 <- EGA.optimization:::.k_ebicglasso(r1, 300, lam, gammas = c(0.5, 0.25, 0), device = "cpu", threads = 1L)
  g4 <- EGA.optimization:::.k_ebicglasso(r1, 300, lam, gammas = c(0.5, 0.25, 0), device = "cpu", threads = 4L)
  expect_identical(g1, g4)
})

test_that("sparse glasso products equal the dense loops (scalar vs SIMD)", {
  set.seed(5)
  p <- 30
  S <- array(0, c(p, p, 6))
  for (b in 1:6) S[, , b] <- cor(MASS::mvrnorm(200, rep(0, p), diag(0.6, p) + 0.4))
  lam <- EGA.optimization:::.lambda_matrix(S, 50, 0.1)
  old <- options(EGA.optimization.simd = "scalar"); on.exit(options(old))
  .Call(EGA.optimization:::egk_simd_set, 0L)
  a <- EGA.optimization:::.k_ebicglasso(S, 200, lam, device = "cpu", threads = 2L)
  .Call(EGA.optimization:::egk_simd_set, 99L)
  b <- EGA.optimization:::.k_ebicglasso(S, 200, lam, device = "cpu", threads = 2L)
  expect_identical(a, b)
})

test_that("CPU positive-definiteness check agrees with eigen()", {
  set.seed(7)
  R <- array(0, c(8, 8, 60))
  for (b in 1:60) {
    A <- cov2cor(crossprod(matrix(rnorm(64), 8)))
    if (b %% 3 == 0) {
      e <- eigen(A, TRUE); v <- e$values; v[8] <- if (b %% 2) -1e-3 else 1e-4
      A <- e$vectors %*% diag(v) %*% t(e$vectors)
    }
    R[, , b] <- A
  }
  ref <- apply(R, 3, function(r) all(eigen(r, symmetric = TRUE, only.values = TRUE)$values > .Machine$double.eps))
  expect_identical(EGA.optimization:::.is_pd_cpu(R), ref)
  mm <- .Call(EGA.optimization:::egk_cpu_eig_minmax, R, 8L, 1:60)
  expect_identical(mm[1, ], apply(R, 3, function(r) min(eigen(r, symmetric = TRUE, only.values = TRUE)$values)))
})

test_that("continuous = \"egnet\": correlations are bitwise EGAnet's", {
  X <- syn_ord(8, 200, 5, 11)
  old <- options(EGA.optimization.continuous = "egnet"); on.exit(options(old))
  for (ty in c("parametric", "resampling")) {
    set.seed(3)
    a <- suppressWarnings(EGAnet::bootEGA(X, iter = 12, type = ty, seed = 2, ncores = 1,
                                          plot.itemStability = FALSE, verbose = FALSE))
    set.seed(3)
    b <- bootEGA_gpu(X, iter = 12, type = ty, seed = 2, device = "cpu", louvain.rng = "caller",
                     plot.itemStability = FALSE, verbose = FALSE)
    expect_identical(b$bootCorrs, a$bootCorrs)
  }
})
