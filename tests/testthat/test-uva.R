test_that("UVA_gpu reproduces EGAnet::UVA", {
  D <- fx("data")$data; U <- fx("uva")$uva; C <- fx("conv")$uva
  for (d in devices()) {
    u <- UVA_gpu(D$cross, cut.off = 0.25, device = d)
    expect_s3_class(u, "UVA")
    expect_identical(u$redundant, U$redundant)
    expect_identical(u$keep_remove, U$keep_remove)
    expect_lt(max(abs(u$wto$matrix - U$wto)), 1e-4)
    uc <- UVA_gpu(D$cross, cut.off = 0.25, device = d, precision = "converged")
    expect_identical(uc$redundant, C$redundant)
    expect_identical(uc$keep_remove, U$keep_remove)
    expect_equal(uc$wto$matrix, C$wto, tolerance = 1e-10)
    expect_equal(uc$wto$pairwise, C$pairwise, tolerance = 1e-10)
  }
})

test_that("wto_gpu equals EGAnet::wto (single and batched)", {
  G <- fx("glasso")$gl; W <- fx("uva")$wto
  for (d in devices()) {
    for (nm in names(W)) expect_equal(wto_gpu(G[[nm]]$optnet, device = d), W[[nm]], tolerance = 1e-12)
    A <- simplify2array(lapply(G[names(W)], `[[`, "optnet"))
    expect_equal(unname(wto_gpu(A, device = d)[, , 2]), unname(W[[2]]), tolerance = 1e-12)
  }
})
