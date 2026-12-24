# GPU phase: glibc-identical exp/log on the GPU, CPU + GPU work queue, device = "auto".
# Synthetic data only.

hz_data <- function(p, N, cats, seed) {
  set.seed(seed)
  Z <- matrix(rnorm(N * p), N) %*% chol(matrix(0.35, p, p) + diag(0.65, p))
  br <- if (cats == 2) 0.2 else c(-1.4, -0.4, 0.5, 1.3)[seq_len(cats - 1)]
  X <- matrix(as.integer(findInterval(Z, br)), N)
  colnames(X) <- sprintf("V%02d", seq_len(p))
  X
}

test_that("the glibc exp/log port equals libm bitwise on the CPU (when libm is that variant)", {
  ns <- asNamespace("EGA.optimization")
  skip_if_not(ns$.libm_matches(), "libm is not glibc's FMA variant: CPU/GPU mixing disabled")
  set.seed(1)
  x <- c(runif(2e4, -745, 710), runif(2e4, -1e-3, 1e-3), 0, -0, Inf, -Inf, 1024, -1024)
  expect_identical(.Call(ns$egk_cpu_libm, x, 0L), exp(x))
  y <- c(runif(2e4), 1 + (runif(2e4) - 0.5) * 0.14, 2^-1074 * (1:100), 1e300 * runif(100), 0, 1, Inf)
  expect_identical(.Call(ns$egk_cpu_libm, y, 1L), log(y))
})

test_that("CPU work-queue path (mode 0) equals the existing CPU kernels", {
  ns <- asNamespace("EGA.optimization")
  X0 <- hz_data(10, 200, 5, 2); X0[sample(length(X0), 20)] <- 99L
  B <- 30; idx <- matrix(sample.int(200, 200 * B, TRUE), 200)
  pr <- which(upper.tri(diag(10)), arr.ind = TRUE)
  ref <- .Call(ns$egk_cpu_polychoric_idx, X0, 200L, 10L, idx, 200L, seq_len(B), as.integer(pr[, 1] - 1L),
               as.integer(pr[, 2] - 1L), 0L, 0, 0L, 1e-5, 100L, 4L)
  expect_identical(ns$.k_poly_het(X0, idx, seq_len(B), pr, 0L, B * nrow(pr), threads = 3L)$R, ref)
  lam <- ns$.lambda_matrix(ref, 100, 0.1)
  g <- ns$.k_ebicglasso(ref, 200, lam, gammas = c(0.5, 0.25, 0), device = "cpu", threads = 4L)
  h <- ns$.k_gl_het(ref, 200, lam, 0L, threads = 3L)
  expect_identical(h$net, g$net); expect_identical(h$info, g$info); expect_identical(h$lik, g$lik)
})

test_that("device = 'auto' without a usable split equals device = 'cpu'", {
  old <- options(EGA.optimization.split = "never"); on.exit(options(old))
  X <- hz_data(9, 150, 4, 3)
  a <- bootEGA_gpu(X, iter = 20, type = "resampling", seed = 1, device = "cpu", plot.itemStability = FALSE, verbose = FALSE)
  b <- bootEGA_gpu(X, iter = 20, type = "resampling", seed = 1, device = "auto", plot.itemStability = FALSE, verbose = FALSE)
  expect_identical(a$boot.wc, b$boot.wc); expect_identical(a$bootGraphs, b$bootGraphs)
  expect_null(asNamespace("EGA.optimization")$.egpu_state$auto) # flag restored after the call
})

test_that("GPU exp/log (glibc port) are bitwise libm's", {
  skip_if_not(cuda_ok(), "CUDA backend not available")
  ns <- asNamespace("EGA.optimization")
  skip_if_not(ns$.libm_matches())
  set.seed(2)
  x <- c(runif(1e5, -745, 710), runif(1e5, -750, -700), runif(1e4, -1e-3, 1e-3), 0, -Inf, Inf, 1024)
  expect_identical(ns$.k_libm(x, 0L, "cuda"), exp(x))
  y <- c(runif(1e5), 1 + (runif(1e5) - 0.5) * 0.14, 2^-1074 * (1:1000), 1e300 * runif(1e3), 1, Inf)
  expect_identical(ns$.k_libm(y, 1L, "cuda"), log(y))
})

test_that("GPU-only, CPU-only and split runs give identical polychorics and glasso", {
  skip_if_not(cuda_ok(), "CUDA backend not available")
  ns <- asNamespace("EGA.optimization")
  skip_if_not(ns$.libm_matches())
  for (cfg in list(c(8, 2), c(12, 5))) {
    p <- cfg[1]; N <- 300; B <- 40
    X0 <- hz_data(p, N, cfg[2], p); X0[sample(length(X0), 30)] <- 99L
    idx <- matrix(sample.int(N, N * B, TRUE), N)
    pr <- which(upper.tri(diag(p)), arr.ind = TRUE)
    r0 <- ns$.k_poly_het(X0, idx, seq_len(B), pr, 0L, B * nrow(pr))$R
    expect_identical(ns$.k_poly_het(X0, idx, seq_len(B), pr, 1L, B * nrow(pr))$R, r0)
    expect_identical(ns$.k_poly_het(X0, idx, seq_len(B), pr, 2L, B * nrow(pr), tune = c(256, 1, 128, 0.5))$R, r0)
    A <- array(0L, c(N, p, 4)); for (b in 1:4) A[, , b] <- X0[idx[, b], ]
    expect_identical(ns$.k_poly_het_dense(A, pr, 2L, tune = c(64, 1, 64, 0.5))$R, r0[, , 1:4])
    lam <- ns$.lambda_matrix(r0[, , 1:8], 100, 0.1)
    g0 <- ns$.k_gl_het(r0[, , 1:8], N, lam, 0L)
    g2 <- ns$.k_gl_het(r0[, , 1:8], N, lam, 2L, tune = c(2, 1, 2, 0.5))
    expect_identical(g2$net, g0$net); expect_identical(g2$info, g0$info); expect_identical(g2$E, g0$E)
  }
})

test_that("device = 'auto' with a forced split equals device = 'cpu' (bootEGA)", {
  skip_if_not(cuda_ok(), "CUDA backend not available")
  skip_if_not(asNamespace("EGA.optimization")$.libm_matches())
  old <- options(EGA.optimization.split = "always", EGA.optimization.dispatch_file = tempfile(fileext = ".rds"))
  on.exit(options(old))
  X <- hz_data(10, 200, 5, 5)
  a <- bootEGA_gpu(X, iter = 24, type = "resampling", seed = 2, device = "cpu", plot.itemStability = FALSE, verbose = FALSE)
  b <- bootEGA_gpu(X, iter = 24, type = "resampling", seed = 2, device = "auto", plot.itemStability = FALSE, verbose = FALSE)
  expect_identical(a$boot.wc, b$boot.wc); expect_identical(a$bootGraphs, b$bootGraphs)
  expect_identical(a$EGA$network, b$EGA$network)
})
