#' EGA.optimization: GPU-accelerated Exploratory Graph Analysis
#'
#' Drop-in replacements for the main \pkg{EGAnet} functions:
#' \code{\link{EGA_gpu}}, \code{\link{bootEGA_gpu}} and \code{\link{UVA_gpu}}
#' take the same arguments and return the same classes as \code{EGA},
#' \code{bootEGA} and \code{UVA}; \code{itemStability} and
#' \code{dimensionStability} are re-exported from \pkg{EGAnet} and accept the
#' returned objects.
#'
#' The device is chosen with the \code{device} argument or the option
#' \code{EGA.optimization.device} (\code{"cuda"} by default). Requesting
#' \code{"cuda"} when no usable GPU is present is an error, never a silent
#' switch to the CPU.
#'
#' Compare the CPU and CUDA paths on your workload. Performance depends on
#' sample size, item count, replicates, hardware and warm-up. See bench/compare.R.
#'
#' @keywords internal
#' @useDynLib EGA.optimization, .registration = TRUE, .fixes = ""
"_PACKAGE"
