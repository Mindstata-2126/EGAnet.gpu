test_that("gpu_info reports a consistent state", {
  info <- gpu_info()
  expect_type(info, "list")
  expect_true(all(c("torch_cuda", "kernels") %in% names(info)))
  if (isTRUE(info$kernels)) {
    expect_true(info$torch_cuda)
    expect_match(info$compute_capability, "^[0-9]+\\.[0-9]+$")
  }
})

test_that("CUDA backend works when a GPU is present", {
  skip_if_not(cuda_ok(), "CUDA backend not available")
  x <- torch::torch_randn(64, 64, dtype = torch::torch_float64(), device = "cuda")
  y <- as.array(torch::torch_matmul(x, x)$cpu())
  xc <- as.array(x$cpu())
  expect_lt(max(abs(y - xc %*% xc)), 1e-12)
})

test_that("requesting cuda without a GPU is an error, not a silent CPU run", {
  skip_if(isTRUE(tryCatch(torch::cuda_is_available(), error = function(e) FALSE)), "GPU present")
  expect_error(EGA_gpu(matrix(sample(1:5, 300, TRUE), 30), device = "cuda"), "cuda")
})
