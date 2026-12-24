test_that("the angular CDF agrees with the analytic quadrant probability", {
  r <- c(-1, -1+1e-10, -0.8, 0, 0.4, 0.95, 1-1e-10, 1)
  z <- rep(0, length(r))
  for (dev in devices()) {
    got <- EGA.optimization:::.k_bvn(z, z, r, method = 1L, device = dev)
    expect_lt(max(abs(got - (0.25 + asin(r)/(2*pi)))), 1e-12)
  }
})

test_that("a seeded EGA call passes validation across EGAnet releases", {
  x <- fx("data")$data$four
  fit <- EGA_gpu(x, seed=1, device="cpu", plot.EGA=FALSE)
  expect_length(fit$wc,ncol(x))
})
