% Please edit documentation in R/dispatch.R.
\name{gpu_dispatch}
\alias{gpu_dispatch}
\title{Device dispatch of \code{device = "auto"}}
\usage{
gpu_dispatch(calibrate = FALSE)
}
\arguments{
\item{calibrate}{Re-measure the throughputs (a few seconds, including the start of CUDA) and
rewrite the calibration file.}
}
\value{
A list with \code{key} (hardware), \code{rates} (tasks per second
of each device at two problem sizes), \code{libm_matches}, \code{gpu_usable}
and, when it failed, \code{gpu_error}.
}
\description{
Reports the hardware seen by the package (CPU instruction set and threads,
GPU name, compute capability and FP32:FP64 throughput ratio) and the
calibrated throughputs that \code{device = "auto"} uses to decide, per
kernel call, whether the polychoric and EBICglasso tasks are shared between
the CPU and the GPU. The split never changes results: each task is computed
by the same operations on either device (the GPU evaluates exp/log with a
port of the C library's functions), so \code{device = "auto"} returns
exactly what \code{device = "cpu"} returns. When the C library is not the
variant the port reproduces, or no GPU is usable, "auto" runs on the CPU.
}
\examples{
\dontrun{
gpu_dispatch()
}
}
