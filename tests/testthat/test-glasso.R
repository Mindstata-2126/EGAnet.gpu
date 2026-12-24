# Two stopping rules of the package's graphical lasso (argument 'precision'):
#   "egnet" (default)  glasso's published relative rule with thr = 1e-4, as
#                      EGAnet runs it. Reference fx("glasso") = EGAnet defaults:
#                      same lambda, same sparsity, values to ~1e-5 (both are
#                      that far from the optimum, along different paths).
#   "converged"        run to the numerical solution. Reference fx("conv") =
#                      EGAnet/glasso with thr = 1e-14: values to 1e-10.

test_that("default precision follows EGAnet's defaults (lambda, sparsity, values)", {
  P <- fx("poly")$poly; G <- fx("glasso")$gl
  for (d in devices()) for (nm in names(G)) {
    net <- EBICglasso_gpu(P[[nm]], n = 300, device = d)
    expect_lt(max(abs(net - G[[nm]]$optnet)), 5e-5, label = paste(d, nm, "vs EGAnet default"))
    expect_identical(net != 0, G[[nm]]$optnet != 0)
    m <- attr(net, "methods"); mr <- attr(G[[nm]]$optnet, "methods")
    expect_equal(m$lambda, mr$lambda, tolerance = 1e-12)
    expect_lt(abs(m$criterion - mr$criterion), 1e-3)
    expect_identical(names(m), names(mr))
  }
})

test_that("precision = 'converged' equals converged EGAnet::EBICglasso.qgraph", {
  P <- fx("poly")$poly; G <- fx("glasso")$gl; C <- fx("conv")$gl
  for (d in devices()) for (nm in names(G)) {
    net <- EBICglasso_gpu(P[[nm]], n = 300, device = d, precision = "converged")
    expect_lt(max(abs(net - C[[nm]]$optnet)), 1e-10, label = paste(d, nm, "vs converged"))
    expect_lt(max(abs(net - G[[nm]]$optnet)), 1e-4, label = paste(d, nm, "vs default glasso"))
    expect_identical(net != 0, C[[nm]]$optnet != 0)
    m <- attr(net, "methods")
    expect_equal(m$lambda, attr(G[[nm]]$optnet, "methods")$lambda, tolerance = 1e-12)
    expect_equal(m$criterion, attr(C[[nm]]$optnet, "methods")$criterion, tolerance = 1e-10)
  }
})

test_that("per-lambda log-likelihoods and edge counts follow the reference paths", {
  P <- fx("poly")$poly; G <- fx("glasso")$gl; C <- fx("conv")$gl
  for (d in devices()) for (nm in names(C)) {
    S <- array(P[[nm]], c(12, 12, 1))
    lam <- matrix(C[[nm]]$lambda)
    r <- EGA.optimization:::.k_ebicglasso(S, 300, lam, device = d, precision = "converged")
    expect_lt(max(abs(r$lik[, 1] - C[[nm]]$loglik)), 1e-8)
    expect_identical(r$E[, 1], apply(C[[nm]]$wi, 3, function(K) sum(K != 0) / 2))
    expect_equal(unname(r$info["opt", 1]), which.min(C[[nm]]$ebic))
    r <- EGA.optimization:::.k_ebicglasso(S, 300, lam, device = d)
    expect_lt(max(abs(r$lik[, 1] - G[[nm]]$loglik)), 0.05)
    expect_gte(mean(r$E[, 1] == apply(G[[nm]]$wi, 3, function(K) sum(K != 0) / 2)), 0.95)
    expect_equal(unname(r$info["opt", 1]), which.min(G[[nm]]$ebic))
  }
})

test_that("thr is honoured in both directions; penalize.diagonal is supported", {
  P <- fx("poly")$poly; G <- fx("glasso"); C <- fx("conv")
  for (d in devices()) {
    a <- EBICglasso_gpu(P$four, n = 300, device = d)
    expect_identical(EBICglasso_gpu(P$four, n = 300, thr = 1e-4, device = d), a)
    loose <- EBICglasso_gpu(P$four, n = 300, thr = 1e-2, device = d)
    expect_gt(max(abs(loose - a)), 1e-6)                       # looser than the default
    tight <- EBICglasso_gpu(P$four, n = 300, thr = 1e-10, device = d)
    expect_lt(max(abs(tight - G$gl_tight)), 1e-9)              # EGAnet with thr = 1e-10
    expect_lt(max(abs(tight - C$gl$four$optnet)), 1e-9)
    ac <- EBICglasso_gpu(P$four, n = 300, device = d, precision = "converged")
    lc <- EBICglasso_gpu(P$four, n = 300, thr = 1e-3, device = d, precision = "converged")
    expect_gt(max(abs(lc - ac)), 1e-8)                         # explicit thr: absolute tolerance
    old <- options(EGA.optimization.glasso.tol = 1e-3)
    expect_identical(EBICglasso_gpu(P$four, n = 300, device = d, precision = "converged"), lc)
    options(old)
    expect_lt(max(abs(EBICglasso_gpu(P$four, n = 300, penalize.diagonal = TRUE, device = d) -
                        G$gl_pd)), 5e-5)
    expect_lt(max(abs(EBICglasso_gpu(P$four, n = 300, penalize.diagonal = TRUE, device = d,
                                     precision = "converged") - C$gl_pd)), 1e-10)
  }
  expect_error(EBICglasso_gpu(P$four, n = 300, device = "cpu", precision = "exact"))
  expect_error(EBICglasso_gpu(P$four, n = 300, device = "cpu", thr = -1), "thr")
})

test_that("the CPU and GPU kernels give identical networks", {
  skip_if_not(cuda_ok())
  P <- fx("poly")$poly
  S <- simplify2array(P[c("four", "weak", "cross", "uni", "na", "sparse")])
  for (pr in c("egnet", "converged")) {
    a <- EBICglasso_gpu(S, n = 300, device = "cpu", backoff = TRUE, precision = pr)
    b <- EBICglasso_gpu(S, n = 300, device = "cuda", backoff = TRUE, precision = pr)
    expect_identical(a$network, b$network)
    expect_identical(a$info[1:3, ], b$info[1:3, ])
  }
})

test_that("batched glasso equals single runs", {
  P <- fx("poly")$poly
  S <- simplify2array(P[c("four", "weak", "cross")])
  for (d in devices()) for (pr in c("egnet", "converged")) {
    b <- EBICglasso_gpu(S, n = 300, device = d, precision = pr)
    expect_lt(max(abs(b$network[, , 3] - EBICglasso_gpu(P$cross, n = 300, device = d,
                                                         precision = pr))), 1e-14)
  }
})

test_that("trivial and degenerate inputs", {
  for (d in devices()) {
    W <- diag(6); W[1, 2] <- W[2, 1] <- 0.01
    expect_true(all(EBICglasso_gpu(W, n = 100, device = d) == 0))
    expect_true(all(EBICglasso_gpu(W, n = 100, device = d, precision = "converged") == 0))
    R <- matrix(.5, 5, 5); diag(R) <- 1
    net <- EBICglasso_gpu(R, n = 200, device = d)
    expect_true(isSymmetric(unclass(net) + 0, check.attributes = FALSE))
    expect_lt(max(abs(net - EGAnet::EBICglasso.qgraph(R, n = 200))), 5e-5)
    netc <- EBICglasso_gpu(R, n = 200, device = d, precision = "converged")
    expect_lt(max(abs(netc - EGAnet::EBICglasso.qgraph(R, n = 200, thr = 1e-14))), 1e-10)
  }
})
