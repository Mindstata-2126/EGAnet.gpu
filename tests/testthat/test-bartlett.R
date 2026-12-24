# rng = "bartlett": named, non-default mode of the parametric bootstrap.
# Distributional equivalence is shown in the speed-stage study
# (tools/bartlett_equiv.R); here: reproducibility, invariances, argument
# checks and the first two moments of the correlations against theory.
syn_cont <- function(p, N, seed) {
  set.seed(seed)
  L <- matrix(0, p, 2); for (j in seq_len(p)) L[j, (j - 1) %% 2 + 1] <- runif(1, 0.55, 0.75)
  S <- L %*% matrix(c(1, 0.3, 0.3, 1), 2) %*% t(L); diag(S) <- 1
  X <- matrix(rnorm(N * p), N, p) %*% chol(S); colnames(X) <- sprintf("V%02d", seq_len(p)); X
}

test_that("bartlett mode is reproducible, chunk-independent and leaves the RNG alone", {
  X <- syn_cont(8, 200, 1)
  set.seed(5); before <- .Random.seed
  b1 <- bootEGA_gpu(X, iter = 60, seed = 9, rng = "bartlett", plot.itemStability = FALSE, verbose = FALSE, device = "cpu")
  expect_identical(.Random.seed, before)
  b2 <- bootEGA_gpu(X, iter = 60, seed = 9, rng = "bartlett", chunk = 7, plot.itemStability = FALSE,
                    verbose = FALSE, device = "cpu")
  expect_identical(b1$bootCorrs, b2$bootCorrs)
  expect_identical(b1$boot.wc, b2$boot.wc)
  expect_identical(attr(b1, "gpu")$rng, "bartlett")
  expect_s3_class(b1, "bootEGA")
  # not the replicates of the default generator
  b0 <- bootEGA_gpu(X, iter = 60, seed = 9, plot.itemStability = FALSE, verbose = FALSE, device = "cpu")
  expect_false(identical(b0$bootCorrs, b1$bootCorrs))
  for (d in devices()) {
    bd <- bootEGA_gpu(X, iter = 60, seed = 9, rng = "bartlett", plot.itemStability = FALSE, verbose = FALSE, device = d)
    expect_identical(bd$bootCorrs, b1$bootCorrs)
  }
})

test_that("bartlett mode rejects configurations it does not cover", {
  X <- syn_cont(8, 200, 2)
  expect_error(bootEGA_gpu(X, iter = 5, seed = 1, type = "resampling", rng = "bartlett", plot.itemStability = FALSE,
                           verbose = FALSE, device = "cpu"), "parametric")
  expect_error(bootEGA_gpu(X, iter = 5, seed = 1, corr = "spearman", rng = "bartlett", plot.itemStability = FALSE,
                           verbose = FALSE, device = "cpu"), "Pearson")
  S <- cor(X)
  expect_error(suppressWarnings(bootEGA_gpu(S, n = 8, iter = 5, seed = 1, rng = "bartlett", plot.itemStability = FALSE,
                           verbose = FALSE, device = "cpu")), "more cases")
})

test_that("bartlett correlations have the moments of sample correlations", {
  S <- matrix(c(1, 0.6, 0.2, 0.6, 1, -0.3, 0.2, -0.3, 1), 3)
  N <- 50; B <- 20000
  mv <- EGAnet:::mvrnorm_precompute(cases = N, Sigma = S)
  seeds <- EGAnet:::reproducible_seeds(B, 42)
  R <- EGA.optimization:::.bartlett_batch(seq_len(B), seeds, mv, N, 3, "cpu")
  for (ij in list(c(1, 2), c(1, 3), c(2, 3))) {
    r <- R[ij[1], ij[2], ]; rho <- S[ij[1], ij[2]]
    m_th <- rho * (1 - (1 - rho^2) / (2 * (N - 1)))           # Olkin-Pratt, O(1/N^2)
    v_th <- (1 - rho^2)^2 / (N - 1) * (1 + 11 * rho^2 / (2 * (N - 1)))
    expect_lt(abs(mean(r) - m_th), 4.5 * sqrt(v_th / B) + 2e-4)
    expect_lt(abs(var(r) / v_th - 1), 0.05)
  }
  expect_true(all(apply(R, 3, function(m) isSymmetric(m) && all(diag(m) == 1))))
})
