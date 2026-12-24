# selftest(): installation checks and stage-by-stage agreement with EGAnet
# on synthetic data; the caller's RNG state is left untouched.
test_that("selftest(quick = TRUE) passes and reports every stage", {
  for (d in devices()) {
    set.seed(99); before <- .Random.seed
    st <- EGA.optimization::selftest(quick = TRUE, device = d, verbose = FALSE)
    expect_identical(.Random.seed, before)
    expect_s3_class(st, "egpu_selftest")
    expect_true(st$ok, label = paste(d, paste(st$stages$detail[!st$stages$agree], collapse = "; ")))
    expect_true(st$install$kernels)
    expect_true(all(c("stage", "device", "agree", "max_diff", "time_pkg", "time_egnet", "speedup") %in%
                      names(st$stages)))
    expect_gte(nrow(st$stages), 4L)
    expect_true(all(st$stages$max_diff < 5e-5))
    if (d == "cuda") expect_true(any(grepl("GPU vs CPU", st$stages$stage)))
    expect_output(print(st), "all stages agree with EGAnet")
  }
})

test_that("selftest notes a missing GPU instead of failing", {
  skip_if(nzchar(Sys.getenv("EGANET_GPU_SKIP_CUDA")) || cuda_ok(), "a GPU may be available")
  st <- EGA.optimization::selftest(quick = TRUE, device = "cuda", verbose = FALSE)
  expect_false(st$install$gpu_usable)
  expect_true(all(st$stages$device == "cpu"))
})
