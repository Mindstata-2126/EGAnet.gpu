# ref: EGAnet::bootEGA with defaults; conv: the same with glasso run to
# convergence. Default precision: networks to glasso's tolerance (5e-5);
# precision = "converged": networks equal conv to 1e-10. Everything else is
# compared with both.
cmp_boot <- function(b, ref, d, conv, net_tol = 5e-5) {
  expect_identical(unname(b$boot.wc), unname(ref$boot.wc))
  expect_identical(unname(b$boot.wc), unname(conv$boot.wc))
  expect_identical(b$boot.ndim, ref$boot.ndim)
  expect_equal(b$TEFI, ref$TEFI, tolerance = tol_num(d))
  expect_equal(b$bootCorrs[1:5], ref$bootCorrs, tolerance = tol_num(d))
  for (k in 1:5) {
    expect_lt(max(abs(b$bootGraphs[[k]] - (if (net_tol < 1e-8) conv else ref)$bootGraphs[[k]])), net_tol)
  }
  expect_equal(b$summary.table, ref$summary.table)
  expect_equal(b$frequency, ref$frequency)
  expect_equal(b$stability$dimension.stability, ref$dimension.stability)
  expect_equal(b$stability$item.stability$item.stability, ref$item.stability)
  expect_identical(b$stability$item.stability$membership$bootstrap, ref$bootstrap)
}

test_that("bootEGA_gpu (parametric) reproduces EGAnet::bootEGA replicate by replicate", {
  D <- fx("data")$data; B <- fx("boot")
  for (d in devices()) {
    b <- bootEGA_gpu(D$four, iter = 100, type = "parametric", ncores = 1, seed = 1,
                     plot.itemStability = FALSE, verbose = FALSE, device = d)
    expect_s3_class(b, "bootEGA")
    cmp_boot(b, B$parametric, d, fx("conv")$boot$parametric)
    bc <- bootEGA_gpu(D$four, iter = 100, type = "parametric", ncores = 1, seed = 1,
                      plot.itemStability = FALSE, verbose = FALSE, device = d,
                      precision = "converged")
    cmp_boot(bc, B$parametric, d, fx("conv")$boot$parametric, net_tol = 1e-10)
  }
})

test_that("bootEGA_gpu (resampling) reproduces EGAnet::bootEGA replicate by replicate", {
  D <- fx("data")$data; B <- fx("boot")
  for (d in devices()) {
    b <- bootEGA_gpu(D$four, iter = 100, type = "resampling", ncores = 1, seed = 2,
                     plot.itemStability = FALSE, verbose = FALSE, device = d)
    cmp_boot(b, B$resampling, d, fx("conv")$boot$resampling)
  }
})

test_that("reference structure and chunking are honoured", {
  D <- fx("data")$data; B <- fx("boot")
  for (d in devices()) {
    b <- bootEGA_gpu(D$cross, iter = 60, ncores = 1, seed = 3, plot.itemStability = FALSE,
                     verbose = FALSE, structure = c(1, 1, 2, 2, 3, 2, 1, 3, 1, 4, 4, 4),
                     chunk = 25, device = d)
    cmp_boot(b, B$struct, d, fx("conv")$boot$struct)
  }
})

test_that("EGAnet methods accept bootEGA_gpu output", {
  D <- fx("data")$data
  b <- bootEGA_gpu(D$weak, iter = 20, seed = 5, plot.itemStability = FALSE, verbose = FALSE,
                   device = devices()[length(devices())])
  expect_output(print(b), "Bootstrap Samples")
  is <- itemStability(b, IS.plot = FALSE)
  expect_s3_class(is, "itemStability")
  ds <- dimensionStability(b, IS.plot = FALSE)
  expect_s3_class(ds, "dimensionStability")
  expect_equal(ds$dimension.stability, b$stability$dimension.stability)
})

test_that("torch RNG gives statistically equivalent bootstraps", {
  D <- fx("data")$data; B <- fx("boot")
  d <- devices()[length(devices())]
  b <- bootEGA_gpu(D$four, iter = 100, seed = 1, rng = "torch", plot.itemStability = FALSE,
                   verbose = FALSE, device = d)
  expect_equal(dim(b$boot.wc), c(100, 12))
  # same population structure: modal dimensionality within the reference range
  expect_true(as.numeric(names(which.max(table(b$boot.ndim)))) %in% unique(B$parametric$boot.ndim))
  b2 <- bootEGA_gpu(D$four, iter = 100, seed = 1, rng = "torch", plot.itemStability = FALSE,
                    verbose = FALSE, device = d)
  expect_identical(b$boot.wc, b2$boot.wc)
})
