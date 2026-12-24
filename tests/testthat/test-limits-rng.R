# More than 64 variables, Louvain RNG semantics, walktrap ties, batch size.

sim_items <- function(p, n, seed) {
  set.seed(seed)
  L <- matrix(0, p, 4)
  for (j in seq_len(p)) L[j, (j - 1) %% 4 + 1] <- .6
  S <- tcrossprod(L); diag(S) <- 1
  Z <- MASS::mvrnorm(n, rep(0, p), S)
  X <- apply(Z, 2, function(z) findInterval(z, c(-1.5, -.5, .5, 1.5)) + 1L)
  colnames(X) <- paste0("V", seq_len(p))
  X
}
lab <- function(w) { w <- as.matrix(w); w[is.na(w)] <- -1; unname(w) }

test_that("more than 64 variables: EGA and bootEGA match EGAnet on every device", {
  X <- sim_items(70, 500, 70)
  set.seed(1); ref <- suppressWarnings(EGAnet::EGA(X, plot.EGA = FALSE))
  # EGA() does not pass 'thr' to glasso: converged reference network directly
  conv_net <- EGAnet::EBICglasso.qgraph(ref$correlation, n = 500, thr = 1e-14,
                                        gamma = attr(ref$network, "methods")$gamma)
  set.seed(1); rb <- suppressWarnings(suppressMessages(EGAnet::bootEGA(
    X, iter = 8, type = "resampling", seed = 2, ncores = 1, plot.itemStability = FALSE, verbose = FALSE)))
  for (d in devices()) {
    e <- suppressWarnings(EGA_gpu(X, plot.EGA = FALSE, seed = 1, device = d))
    expect_identical(lab(e$wc), lab(ref$wc))
    expect_lt(max(abs(unclass(e$network) - unclass(ref$network))), 1e-4)
    expect_equal(e$TEFI, ref$TEFI, tolerance = 1e-12)
    ec <- suppressWarnings(EGA_gpu(X, plot.EGA = FALSE, seed = 1, device = d, precision = "converged"))
    expect_identical(lab(ec$wc), lab(ref$wc))
    expect_lt(max(abs(unclass(ec$network) - unclass(conv_net))), 1e-10)
    set.seed(1)
    b <- suppressWarnings(suppressMessages(bootEGA_gpu(
      X, iter = 8, type = "resampling", seed = 2, ncores = 2, plot.itemStability = FALSE,
      verbose = FALSE, device = d, louvain.rng = "caller")))
    expect_identical(lab(b$boot.wc), lab(rb$boot.wc))
  }
})

test_that("louvain.rng = 'caller' reproduces EGAnet::bootEGA(ncores = 1) one to one", {
  D <- fx("data")$data
  for (type in c("parametric", "resampling")) {
    set.seed(77)
    ref <- suppressWarnings(suppressMessages(EGAnet::bootEGA(
      D$weak, iter = 40, type = type, seed = 4, ncores = 1, plot.itemStability = FALSE, verbose = FALSE)))
    state_after_ref <- .Random.seed
    for (d in devices()) {
      set.seed(77)
      b <- suppressWarnings(suppressMessages(bootEGA_gpu(
        D$weak, iter = 40, type = type, seed = 4, ncores = 2, plot.itemStability = FALSE,
        verbose = FALSE, device = d, louvain.rng = "caller")))
      expect_identical(lab(b$boot.wc), lab(ref$boot.wc))
      expect_identical(b$boot.ndim, ref$boot.ndim)
      expect_equal(b$stability$item.stability$item.stability,
                   ref$stability$item.stability$item.stability)
      # the caller's RNG state is restored, as by EGAnet
      expect_identical(.Random.seed, state_after_ref)
    }
  }
})

test_that("louvain.rng = 'seed' is reproducible regardless of the caller's RNG state", {
  D <- fx("data")$data
  d <- devices()[length(devices())]
  set.seed(1); a <- bootEGA_gpu(D$weak, iter = 30, seed = 9, plot.itemStability = FALSE, verbose = FALSE, device = d)
  set.seed(2); b <- bootEGA_gpu(D$weak, iter = 30, seed = 9, plot.itemStability = FALSE, verbose = FALSE, device = d)
  expect_identical(a$boot.wc, b$boot.wc)
})

test_that("walktrap breaks ties exactly as igraph (equal weights, unweighted graphs)", {
  set.seed(31)
  for (d in devices()) {
    mism <- 0; tot <- 0
    for (it in 1:150) {
      p <- sample(c(5, 8, 12, 20), 1)
      vals <- if (it %% 2) c(0, 0, 1) else c(0, 0, .1, .2)
      A <- matrix(sample(vals, p * p, TRUE), p)
      A[lower.tri(A)] <- t(A)[lower.tri(A)]; diag(A) <- 0
      steps <- sample(c(2L, 4L, 7L), 1)
      ref <- suppressWarnings(as.numeric(EGAnet::community.detection(A, algorithm = "walktrap", steps = steps)))
      tot <- tot + 1
      if (!identical(unname(walktrap_gpu(A, steps = steps, device = d)), ref)) mism <- mism + 1
    }
    expect_equal(mism, 0, label = paste(d, "mismatches out of", tot))
  }
})

test_that("default batch size respects the device memory budget", {
  expect_identical(EGA.optimization:::.auto_chunk(12, 300, "cuda"), 1000L)
  expect_identical(EGA.optimization:::.auto_chunk(200, 300, "cpu"), 1000L)
  old <- options(EGA.optimization.memory = 1e8); on.exit(options(old), add = TRUE)
  small <- EGA.optimization:::.auto_chunk(200, 300, "cuda")
  expect_lt(small, 1000L)
  expect_gte(small, 1L)
})
