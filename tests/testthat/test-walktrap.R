test_that("walktrap_gpu reproduces igraph walktrap as used by EGAnet", {
  W <- fx("walktrap")
  for (d in devices()) {
    mism <- 0
    for (i in seq_along(W$nets)) {
      m <- walktrap_gpu(W$nets[[i]], device = d)
      if (!identical(unname(m), W$wt[[i]])) mism <- mism + 1
    }
    expect_equal(mism, 0, label = d)
    for (i in seq_along(W$wt_steps)) {
      expect_identical(unname(walktrap_gpu(W$nets[[i]], steps = 7, device = d)), W$wt_steps[[i]])
    }
  }
})

test_that("walktrap agrees with live igraph on glasso networks", {
  skip_if_not_installed("igraph")
  G <- fx("glasso")$gl
  for (d in devices()) for (nm in names(G)) {
    net <- G[[nm]]$optnet
    ref <- suppressWarnings(as.numeric(EGAnet::community.detection(net, algorithm = "walktrap")))
    expect_identical(unname(walktrap_gpu(net, device = d)), ref)
  }
})

test_that("batched walktrap handles empty and disconnected networks", {
  A <- array(0, c(6, 6, 2))
  A[1, 2, 2] <- A[2, 1, 2] <- 0.3
  A[3, 4, 2] <- A[4, 3, 2] <- 0.4
  for (d in devices()) {
    m <- walktrap_gpu(A, device = d)
    expect_true(all(is.na(m[, 1])))
    expect_equal(m[, 2], c(1, 1, 2, 2, NA, NA))
  }
})
