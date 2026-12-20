test_that("polychoric_gpu reproduces EGAnet::polychoric.matrix", {
  D <- fx("data")$data; P <- fx("poly")$poly
  for (d in devices()) for (nm in c("four", "weak", "cross", "na", "sparse", "uni")) {
    R <- polychoric_gpu(D[[nm]], device = d)
    expect_lt(max(abs(R - P[[nm]])), tol_poly(d), label = paste(d, nm))
    expect_identical(dimnames(R), dimnames(P[[nm]]))
  }
})

test_that("empty-cell corrections follow EGAnet", {
  D <- fx("data")$data; P <- fx("poly")$poly
  for (d in devices()) {
    expect_lt(max(abs(polychoric_gpu(D$sparse, empty.method = "zero", empty.value = "point_five", device = d) -
                        P$sparse_zero_half)), tol_poly(d))
    expect_lt(max(abs(polychoric_gpu(D$sparse, empty.method = "all", empty.value = "one_over", device = d) -
                        P$sparse_all_oneover)), tol_poly(d))
  }
})

test_that("batched input equals per-matrix results", {
  D <- fx("data")$data
  X <- simplify2array(D[c("four", "weak", "cross")])
  for (d in devices()) {
    R <- polychoric_gpu(X, device = d)
    expect_equal(dim(R), c(12, 12, 3))
    expect_lt(max(abs(R[, , 2] - polychoric_gpu(D$weak, device = d))), 1e-12)
  }
})

test_that("precise mode matches a high-precision ML reference", {
  D <- fx("data")$data; ex <- fx("poly")$poly_exact
  for (d in devices()) {
    R <- polychoric_gpu(D$four, precise = TRUE, tol = 1e-10, device = d)
    expect_lt(max(abs(R[ex[, 1:2]] - ex[, 3])), 1e-6, label = d)
  }
})
