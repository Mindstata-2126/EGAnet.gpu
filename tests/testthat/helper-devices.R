# Devices to test: always "cpu"; "cuda" when the GPU backend initialises.
# Set EGANET_GPU_SKIP_CUDA=1 to test the CPU path only.
cuda_ok <- function() {
  if (nzchar(Sys.getenv("EGANET_GPU_SKIP_CUDA"))) return(FALSE)
  isTRUE(tryCatch(EGA.optimization::gpu_info()$kernels, error = function(e) FALSE))
}
devices <- function() if (cuda_ok()) c("cpu", "cuda") else "cpu"
options(EGA.optimization.cache_dir = file.path(tempdir(), "egpu-cache"))  # never write to the user cache during tests
fx <- function(name) readRDS(test_path("fixtures", paste0(name, ".rds")))
# Tolerances: the CPU path runs EGAnet's polychoric operations in the same
# order (bitwise-equal results expected); the graphical lasso is compared with
# glasso run to convergence (fixtures conv.rds, 1e-10); on the GPU the kernels
# evaluate exp()/log() with the glibc port (bitwise equal to the CPU where
# libm is glibc's FMA variant); the GPU tolerances cover other C libraries,
# option EGA.optimization.gpu_libm = "cuda" and the precise mode (sin/asin/erfc of
# libdevice), where Brent's method can turn last-bit differences into
# differences far below its own tolerance (1e-5).
tol_poly <- function(device) if (device == "cpu") 1e-12 else 1e-7
tol_num <- function(device) if (device == "cpu") 1e-12 else 1e-6
strip_plot <- function(e) { e$plot.EGA <- NULL; e }
