test_that("normal quantiles: AS241 equals qnorm, BSM is EGAnet's approximation", {
  p <- c(1e-12, 1e-6, 0.001, 0.02425, 0.1, 0.3, 0.5, 0.77, 0.97575, 0.999, 1 - 1e-9)
  expect_equal(EGA.optimization:::.k_qnorm(p, 1L), qnorm(p), tolerance = 1e-15)
  expect_lt(max(abs(EGA.optimization:::.k_qnorm(p, 0L) - qnorm(p))), 1e-6)
})

test_that("Angular BVN matches mvtnorm (TVPACK) to 1e-13 on CPU and GPU", {
  g <- fx("poly")$grid
  for (d in devices()) {
    v <- EGA.optimization:::.k_bvn(g$h, g$k, g$r, method = 1L, device = d)
    expect_lt(max(abs(v - g$p)), 1e-13, label = d)
  }
})

test_that("EGAnet Drezner-Wesolowsky approximation is reproduced (error < 1e-6)", {
  g <- fx("poly")$grid
  for (d in devices()) {
    v <- EGA.optimization:::.k_bvn(g$h, g$k, g$r, method = 0L, p1 = g$p1, p2 = g$p2, device = d)
    expect_lt(max(abs(v - g$p)), 1e-6, label = d)
  }
  # CPU and GPU agree to rounding
  if (cuda_ok()) {
    a <- EGA.optimization:::.k_bvn(g$h, g$k, g$r, 0L, g$p1, g$p2, device = "cpu")
    b <- EGA.optimization:::.k_bvn(g$h, g$k, g$r, 0L, g$p1, g$p2, device = "cuda")
    expect_lt(max(abs(a - b)), 1e-14)
  }
})
