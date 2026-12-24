# Default precision ("egnet"): partitions, dimensions and TEFI equal EGAnet's
# defaults (fx("ega")), networks to glasso's own tolerance. precision =
# "converged": all numerical parts equal EGAnet run with glasso to convergence
# (fx("conv")).
same_partition <- function(e, ref) {
  expect_identical(e$wc, ref$wc)
  expect_equal(e$n.dim, ref$n.dim)
  expect_identical(e$dim.variables, ref$dim.variables)
  expect_equal(e$TEFI, ref$TEFI, tolerance = 1e-12)
}

test_that("EGA_gpu returns objects identical to EGAnet::EGA", {
  D <- fx("data")$data; E <- fx("ega"); C <- fx("conv")
  for (d in devices()) for (nm in names(E$ega)) {
    e <- suppressWarnings(EGA_gpu(D[[nm]], plot.EGA = FALSE, device = d, seed = 42))
    expect_s3_class(e, "EGA")
    same_partition(e, E$ega[[nm]])
    expect_lt(max(abs(e$network - E$ega[[nm]]$network)), 5e-5)
    expect_identical(e$network != 0, E$ega[[nm]]$network != 0)
    expect_identical(attributes(e)$unidimensional, attributes(E$ega[[nm]])$unidimensional)
    ec <- suppressWarnings(EGA_gpu(D[[nm]], plot.EGA = FALSE, device = d, seed = 42,
                                   precision = "converged"))
    expect_equal(unclass(ec), unclass(C$ega[[nm]]), tolerance = 1e-10, label = paste(d, nm))
    same_partition(ec, E$ega[[nm]])
  }
})

test_that("unidimensionality methods LE and expand follow EGAnet", {
  D <- fx("data")$data; E <- fx("ega")$ega_uni; C <- fx("conv")$ega_uni
  for (d in devices()) {
    for (pr in c("egnet", "converged")) {
      le <- EGA_gpu(D$uni, uni.method = "LE", plot.EGA = FALSE, device = d, seed = 42, precision = pr)
      same_partition(le, E$LE)
      ex <- EGA_gpu(D$uni, uni.method = "expand", plot.EGA = FALSE, device = d, seed = 42, precision = pr)
      same_partition(ex, E$expand)
      if (pr == "converged") {
        expect_equal(unclass(le), unclass(C$LE), tolerance = 1e-10)
        expect_equal(unclass(ex), unclass(C$expand), tolerance = 1e-10)
      } else {
        expect_lt(max(abs(le$network - E$LE$network)), 5e-5)
        expect_lt(max(abs(ex$network - E$expand$network)), 5e-5)
      }
    }
  }
})

test_that("correlation-matrix input and EGAnet methods work", {
  P <- fx("poly")$poly; E <- fx("ega"); C <- fx("conv")
  for (d in devices()) {
    e <- EGA_gpu(P$weak, n = 300, plot.EGA = FALSE, device = d, seed = 42)
    same_partition(e, E$ega_corr)
    expect_lt(max(abs(e$network - E$ega_corr$network)), 5e-5)
    ec <- EGA_gpu(P$weak, n = 300, plot.EGA = FALSE, device = d, seed = 42, precision = "converged")
    expect_equal(unclass(ec), unclass(C$ega_corr), tolerance = 1e-10)
    expect_output(print(e), "Number of communities")
    expect_output(summary(e), "TEFI")
  }
})

test_that("TEFI kernel equals EGAnet::tefi", {
  E <- fx("ega")$ega; tf <- fx("uva")$tefi
  for (nm in names(tf)) {
    e <- E[[nm]]
    v <- EGA.optimization:::.k_tefi(array(e$correlation, c(12, 12, 1)), matrix(as.numeric(e$wc)))
    expect_equal(v, tf[[nm]], tolerance = 1e-12)
  }
})

test_that("non-accelerated configurations are delegated to EGAnet", {
  D <- fx("data")$data
  expect_message(e <- EGA_gpu(D$four, model = "TMFG", plot.EGA = FALSE, device = "cpu"), "EGAnet::EGA")
  expect_s3_class(e, "EGA")
})
