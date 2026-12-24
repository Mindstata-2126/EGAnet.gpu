# Compute backends ------------------------------------------------------------
#
# Two kinds of work are distinguished:
#   * dense, batched linear algebra and random number generation, done with
#     {torch} on the selected device ("cuda" or "cpu");
#   * inherently sequential algorithms (polychoric ML by Brent's method, the
#     glasso coordinate-descent path, walktrap agglomeration) which are run as
#     one-thread-per-task kernels. On "cuda" the kernels are compiled at run
#     time with NVRTC (shipped with libtorch) and launched via the CUDA driver
#     API; on "cpu" the same C source is compiled into the package library.

.egpu_state <- new.env(parent = emptyenv())

#' Information about the GPU backend
#'
#' Reports whether \pkg{torch} sees a CUDA device and whether the run-time
#' kernel compiler (NVRTC bundled with libtorch) and the CUDA driver could be
#' initialised.
#'
#' @return A list with elements \code{torch_cuda}, \code{kernels},
#'   \code{compute_capability}, \code{nvrtc_version}, \code{nvrtc_path},
#'   \code{cuda_path} and \code{error} (if initialisation failed).
#' @examples
#' gpu_info()
#' @export
gpu_info <- function() {
  .load_torch()
  torch_cuda <- isTRUE(tryCatch(torch::cuda_is_available(), error = function(e) FALSE))
  init <- tryCatch(.egpu_init(), error = function(e) e)
  ok <- !inherits(init, "error")
  list(
    torch_cuda = torch_cuda,
    kernels = ok,
    compute_capability = if (ok) paste(init[1:2], collapse = ".") else NA_character_,
    nvrtc_version = if (ok) paste(init[3:4], collapse = ".") else NA_character_,
    nvrtc_path = .egpu_state$nvrtc_path,
    cuda_path = .egpu_state$cuda_path,
    error = if (ok) NULL else conditionMessage(init)
  )
}

# {torch} is needed only for the CUDA device and for the dense continuous-data
# paths (Pearson, parametric generation, wTO); it is loaded on first use.
# Loading torch draws from R's random number generator, which would shift the
# Louvain stream of the call that happens to load it; the RNG state is
# therefore saved and restored around the load, so results never depend on
# whether torch was already loaded in the session.
.load_torch <- function() {
  if (isNamespaceLoaded("torch")) return(invisible(TRUE))
  g <- globalenv()
  had <- exists(".Random.seed", envir = g, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = g, inherits = FALSE)
  on.exit(if (had) assign(".Random.seed", old, envir = g)
          else if (exists(".Random.seed", envir = g, inherits = FALSE)) rm(".Random.seed", envir = g))
  loadNamespace("torch")
  invisible(TRUE)
}

# Locate the NVRTC shared library shipped with libtorch
.find_nvrtc <- function() {
  env <- Sys.getenv("EGANET_GPU_NVRTC", "")
  if (nzchar(env)) return(env)
  dirs <- unique(c(
    file.path(system.file(package = "torch"), "lib"),
    Sys.getenv("TORCH_HOME", ""),
    file.path(Sys.getenv("CUDA_HOME", ""), c("lib64", "bin"))
  ))
  dirs <- dirs[nzchar(dirs) & dir.exists(dirs)]
  pattern <- if (.Platform$OS.type == "windows") {
    "^nvrtc64_[0-9]+.*\\.dll$"
  } else {
    "^libnvrtc(-[0-9a-f]+)?\\.so(\\.[0-9]+)+$"
  }
  for (d in dirs) {
    f <- list.files(d, pattern = pattern, full.names = TRUE)
    f <- f[!grepl("builtins", f)]
    if (length(f)) return(f[1])
  }
  stop(
    "NVRTC library not found. It is part of the CUDA build of libtorch ",
    "(torch::install_torch() with CUDA). Set EGANET_GPU_NVRTC to its path.",
    call. = FALSE
  )
}

.find_cuda_driver <- function() {
  env <- Sys.getenv("EGANET_GPU_CUDA", "")
  if (nzchar(env)) return(env)
  if (.Platform$OS.type == "windows") "nvcuda.dll" else "libcuda.so.1"
}

.egpu_init <- function() {
  if (!is.null(.egpu_state$init)) return(.egpu_state$init)
  .load_torch()
  if (!isTRUE(tryCatch(torch::cuda_is_available(), error = function(e) FALSE))) {
    stop("torch does not see a CUDA device (torch::cuda_is_available() is FALSE)", call. = FALSE)
  }
  .egpu_state$nvrtc_path <- .find_nvrtc()
  .egpu_state$cuda_path <- .find_cuda_driver()
  # torch first, so that both use the device's primary context
  invisible(torch::torch_zeros(1, device = "cuda"))
  builtins <- list.files(dirname(.egpu_state$nvrtc_path),
                         pattern = "^(lib)?nvrtc-builtins.*\\.(so|dll)", full.names = TRUE)
  builtins <- if (length(builtins)) builtins[1] else ""
  init <- .Call(egpu_init, .egpu_state$cuda_path, .egpu_state$nvrtc_path, builtins, 0L)
  .egpu_state$init <- init
  init
}

.kernel_source <- function() {
  if (is.null(.egpu_state$source)) {
    lm <- system.file("kernels", "egk_libm.h", package = "EGA.optimization")
    h <- system.file("kernels", "egakernels.h", package = "EGA.optimization")
    gl <- system.file("kernels", "egk_glasso.h", package = "EGA.optimization")
    cu <- system.file("kernels", "egakernels_cuda.cu", package = "EGA.optimization")
    if (!nzchar(lm) || !nzchar(h) || !nzchar(gl) || !nzchar(cu)) stop("kernel sources not found in the installed package", call. = FALSE)
    .egpu_state$source <- paste(c(readLines(lm, warn = FALSE), readLines(h, warn = FALSE),
                                  readLines(gl, warn = FALSE), readLines(cu, warn = FALSE)), collapse = "\n")
  }
  .egpu_state$source
}

# Largest p for which GPU kernels keep their work arrays in per-thread local
# memory (fast, coalesced). Above it the module is compiled with
# EGK_GPU_WORKSPACE and the walktrap kernel takes its arrays from a global
# memory workspace, so there is no limit on p (only device memory).
.GPU_LOCAL_MAXP <- 64L

# Bytes of per-thread workspace needed by egk_walktrap() for p variables:
# a neighbour pool of p (p - 1) / 2 + 1 slots (8 ints, 2 doubles, 1 byte each),
# two p x p double matrices and ~40 vectors of length <= 2p, 16-byte aligned.
.walktrap_ws_bytes <- function(p) 16 + 25 * p^2 + 16 * p^2 + 400 * p + 4096

# Compile (once per number of variables) and return the CUDA module.
# Compiled images are cached on disk (tools::R_user_dir("EGA.optimization", "cache"),
# or option EGA.optimization.cache_dir; FALSE disables), keyed by a hash of the kernel
# source, compile options, device architecture and NVRTC version.
.egpu_module <- function(p) {
  key <- paste0("p", p, if (.gpu_libm() == "cuda") "c")
  if (!is.null(.egpu_state$modules[[key]])) return(.egpu_state$modules[[key]])
  init <- .egpu_init()
  arch <- paste0(init[1], init[2])
  base <- c("--fmad=false", "--std=c++14",
            if (.gpu_libm() == "cuda") "-DEGK_CUDA_LIBM",
            if (p > .GPU_LOCAL_MAXP) "-DEGK_GPU_WORKSPACE" else paste0("-DEGK_MAXP=", max(as.integer(p), 2L)))
  src <- .kernel_source()
  cache_dir <- getOption("EGA.optimization.cache_dir", tools::R_user_dir("EGA.optimization", "cache"))
  cache_file <- NULL
  if (!isFALSE(cache_dir)) {
    tag <- paste(c(src, base, arch, init[3:4]), collapse = "\r")
    tf <- tempfile(); on.exit(unlink(tf), add = TRUE)
    writeLines(tag, tf)
    cache_file <- file.path(cache_dir, paste0("egakernels-sm", arch, "-", key, "-",
                                              unname(tools::md5sum(tf)), ".bin"))
  }
  img <- NULL
  if (!is.null(cache_file) && file.exists(cache_file)) {
    img <- tryCatch(readBin(cache_file, "raw", file.info(cache_file)$size), error = function(e) NULL)
  }
  mod <- if (!is.null(img)) tryCatch(.Call(egpu_load, img), error = function(e) NULL) else NULL
  if (is.null(mod)) {
    img <- tryCatch(
      .Call(egpu_compile, src, c(paste0("--gpu-architecture=sm_", arch), base)),
      error = function(e) {
        # NVRTC older than the device: fall back to PTX for the device's virtual arch
        .Call(egpu_compile, src, c(paste0("--gpu-architecture=compute_", arch), base))
      }
    )
    mod <- .Call(egpu_load, img)
    if (!is.null(cache_file)) {
      # atomic write: temp file + rename
      try({
        dir.create(dirname(cache_file), recursive = TRUE, showWarnings = FALSE)
        tmp <- paste0(cache_file, ".", Sys.getpid(), ".tmp")
        writeBin(img, tmp)
        file.rename(tmp, cache_file)
      }, silent = TRUE)
    }
  }
  if (is.null(.egpu_state$modules)) .egpu_state$modules <- list()
  .egpu_state$modules[[key]] <- mod
  mod
}

# exp/log inside the GPU kernels (option EGA.optimization.gpu_libm):
#   "glibc" (default): a port of the GNU C Library's exp/log (FMA variants,
#     inst/kernels/egk_libm.h), so that GPU results are bitwise equal to the
#     CPU's on systems whose libm is that variant (see .libm_matches());
#   "cuda": CUDA's own exp/log, the results of EGA.optimization <= 0.3.0 on the GPU.
.gpu_libm <- function() match.arg(getOption("EGA.optimization.gpu_libm", "glibc"), c("glibc", "cuda"))

# TRUE when the running libm's exp/log are bitwise those of egk_libm.h (checked
# once per session on 2^20 arguments over all code paths): only then can CPU
# and GPU results be mixed (device = "auto" splits) without changing a bit.
.libm_matches <- function() {
  if (is.null(.egpu_state$libm_ok)) .egpu_state$libm_ok <- isTRUE(.Call(egk_libm_check, 1048576L))
  .egpu_state$libm_ok
}

# Argument kind codes understood by egpu_launch()
.K <- c(dbl = 0L, int = 1L, dbl_scalar = 2L, int_scalar = 3L, dbl_scratch = 4L, int_scratch = 5L)

# ws: NULL or c(argument index, bytes per thread) of the workspace buffer
.egpu_launch <- function(p, kernel, args, kinds, out, nthreads, block = 64L, ws = NULL) {
  mod <- .egpu_module(p)
  .Call(egpu_launch, mod, kernel, args, unname(.K[kinds]), out, as.integer(nthreads),
        as.integer(block), if (is.null(ws)) NULL else as.double(ws))
}

# Resolve the device requested by the user
# "auto" (see dispatch.R) is run as "cpu" with the split flag set for the
# duration of the calling function: its results are those of "cpu".
.resolve_device <- function(device, envir = parent.frame()) {
  device <- match.arg(device, c("cuda", "cpu", "auto"))
  if (device == "auto") {
    .enter_auto(envir)
    return("cpu")
  }
  if (device == "cuda") {
    ok <- tryCatch({ .egpu_init(); TRUE }, error = function(e) {
      stop(
        "device = \"cuda\" was requested but the GPU backend is unavailable: ",
        conditionMessage(e), "\nUse device = \"cpu\" to run on the CPU explicitly.",
        call. = FALSE
      )
    })
  }
  device
}

# Threads of the CPU kernels: all logical CPUs unless ncores is given (or the
# option EGA.optimization.threads is set); results do not depend on the number.
.cpu_threads <- function(ncores) {
  if (missing(ncores) || is.null(ncores)) {
    ncores <- getOption("EGA.optimization.threads", max(1L, parallel::detectCores()))
  }
  as.integer(max(1L, ncores))
}

# CPU instruction set for the polychoric kernel: option EGA.optimization.simd =
# "auto" (default: best available), "avx512", "avx2" or "scalar". All give
# bitwise identical results; the SIMD paths are used only when the CPU has
# FMA and the vector exp/log pass a self-test against the running libm.
.simd_levels <- c(scalar = 0L, avx2 = 1L, avx512 = 2L)
.simd_apply <- function() {
  o <- getOption("EGA.optimization.simd", "auto")
  w <- if (identical(o, "auto")) 99L else .simd_levels[[match.arg(o, names(.simd_levels))]]
  .Call(egk_simd_set, as.integer(w))
}

# Kernels with device dispatch -------------------------------------------------

# X: integer array N x p x B (missing coded as 99); returns p x p x B array
.k_polychoric <- function(X, device, empty.method = 0L, empty.value = 0, precise = FALSE,
                          tol = 1e-5, max_iter = 100L, threads = 1L) {
  d <- dim(X); N <- d[1]; p <- d[2]; B <- d[3]
  pr <- which(upper.tri(diag(p)), arr.ind = TRUE)
  pi <- as.integer(pr[, 1] - 1L); pj <- as.integer(pr[, 2] - 1L)
  storage.mode(X) <- "integer"
  if (device == "cuda") {
    res <- .egpu_launch(
      p, "k_polychoric",
      list(B, N, p, X, length(pi), pi, pj, as.integer(empty.method), as.double(empty.value),
           as.integer(precise), as.double(tol), as.integer(max_iter), B * p * p),
      c("int_scalar", "int_scalar", "int_scalar", "int", "int_scalar", "int", "int",
        "int_scalar", "dbl_scalar", "int_scalar", "dbl_scalar", "int_scalar", "dbl_scratch"),
      c(rep(FALSE, 12), TRUE), nthreads = B * length(pi), block = 64L
    )
    R <- res[[13]]
  } else {
    # p x p x B array with unit diagonal, filled in C
    .simd_apply()
    plan <- if (!precise) .het_plan("poly", B * length(pi), N) else list(mode = 0L)
    if (plan$mode == 2L) {
      return(.k_poly_het_dense(X, pr, mode = 2L, empty.method = empty.method, empty.value = empty.value,
                               tol = tol, max_iter = max_iter, threads = threads, tune = plan$tune)$R)
    }
    return(.Call(egk_cpu_polychoric, B, N, p, X, pi, pj, as.integer(empty.method),
                 as.double(empty.value), as.integer(precise), as.double(tol),
                 as.integer(max_iter), as.integer(threads)))
  }
  R <- array(R, c(p, p, B))
  for (i in seq_len(p)) R[i, i, ] <- 1
  R
}

# Stopping rule of the glasso kernel (egk_glasso.h).
#  precision = "egnet": glasso's published rule, as EGAnet runs it -- sweeps
#    stop when the average absolute change of W is below thr * ave|offdiag S|
#    (thr = 1e-4 by default; any user value is used as given).
#  precision = "converged": run to the numerical solution -- largest change of
#    W over a sweep below an absolute tolerance: thr if the user gave it,
#    otherwise getOption("EGA.optimization.glasso.tol", 1e-13).
# Returns c(tol, rule) with rule 1 = relative, 0 = absolute.
.glasso_precisions <- c("egnet", "converged")
.glasso_rule <- function(precision = "egnet", thr = 1e-4, thr_given = FALSE) {
  precision <- match.arg(precision, .glasso_precisions)
  if (!is.numeric(thr) || length(thr) != 1L || !is.finite(thr) || thr <= 0) {
    stop("'thr' must be a single positive number", call. = FALSE)
  }
  if (precision == "egnet") return(c(tol = as.double(thr), rule = 1))
  tol <- if (isTRUE(thr_given)) thr else getOption("EGA.optimization.glasso.tol", 1e-13)
  c(tol = as.double(tol), rule = 0)
}

# S: p x p x B correlations; lambda: nl x B; returns list(net, info, lik, E)
.k_ebicglasso <- function(S, n, lambda, thr = 1e-4, maxit = 1e4, penalize.diagonal = FALSE,
                          countDiagonal = FALSE, gammas = 0.5, device, threads = 1L,
                          precision = "egnet", thr_given = FALSE) {
  d <- dim(S); p <- d[1]; B <- d[3]; nl <- nrow(lambda)
  tr <- .glasso_rule(precision, thr, thr_given)
  tol <- tr[["tol"]]; rule <- as.integer(tr[["rule"]])
  if (length(gammas) > 8L) stop("at most 8 gamma values are supported", call. = FALSE)
  if (device == "cuda") {
    # one warp per replicate; scratch (4 + G) p^2 + 2 p doubles per replicate (egk_glasso.h)
    G <- length(gammas)
    dsz <- (4 + G) * p * p + 2 * p
    res <- .egpu_launch(
      p, "k_ebicglasso",
      list(B, p, as.double(S), as.double(n), as.double(lambda), nl, tol, rule,
           as.integer(maxit), as.integer(penalize.diagonal), as.integer(countDiagonal),
           length(gammas), as.double(gammas), B * nl, B * nl, B * p * p, B * 4,
           as.double(B) * dsz),
      c("int_scalar", "int_scalar", "dbl", "dbl_scalar", "dbl", "int_scalar", "dbl_scalar",
        "int_scalar", "int_scalar", "int_scalar", "int_scalar", "int_scalar", "dbl",
        "dbl_scratch", "dbl_scratch", "dbl_scratch", "dbl_scratch", "dbl_scratch"),
      c(rep(FALSE, 13), TRUE, TRUE, TRUE, TRUE, FALSE), nthreads = 32L * B, block = 128L
    )
    out <- list(lik = res[[14]], E = res[[15]], net = res[[16]], info = res[[17]])
  } else {
    plan <- .het_plan("glasso", B, p)
    if (plan$mode == 2L) {
      r <- .k_gl_het(S, n, lambda, mode = 2L, thr = thr, maxit = maxit, penalize.diagonal = penalize.diagonal,
                     countDiagonal = countDiagonal, gammas = gammas, threads = threads, tune = plan$tune,
                     precision = precision, thr_given = thr_given)
      r$stats <- NULL
      return(r)
    }
    # outputs come back with their final dimensions (no copies)
    r <- .Call(egk_cpu_ebicglasso, B, p, .dbl(S), as.double(n), .dbl(lambda), nl,
               tol, rule, as.integer(maxit), as.integer(penalize.diagonal),
               as.integer(countDiagonal), as.double(gammas), as.integer(threads))
    info <- r[[4]]
    dimnames(info) <- list(c("opt", "lambda", "gamma", "criterion"), NULL)
    return(list(net = r[[3]], info = info, lik = r[[1]], E = r[[2]]))
  }
  list(
    net = array(out$net, c(p, p, B)),
    info = matrix(out$info, nrow = 4, dimnames = list(c("opt", "lambda", "gamma", "criterion"), NULL)),
    lik = matrix(out$lik, nrow = nl),
    E = matrix(out$E, nrow = nl)
  )
}

# net: p x p x B; returns list(membership = p x B integer (0 = NA), modularity)
.k_walktrap <- function(net, steps = 4L, device, threads = 1L) {
  d <- dim(net); p <- d[1]; B <- d[3]
  if (device == "cuda") {
    big <- p > .GPU_LOCAL_MAXP
    stride <- if (big) 16 * ceiling(.walktrap_ws_bytes(p) / 16) else 16
    # workspace (bytes, passed as a dbl_scratch length in doubles)
    ws_len <- if (big) B * stride / 8 else 1
    res <- .egpu_launch(
      p, "k_walktrap",
      list(B, p, as.double(net), as.integer(steps), B * p, B, ws_len),
      c("int_scalar", "int_scalar", "dbl", "int_scalar", "int_scratch", "dbl_scratch", "dbl_scratch"),
      c(FALSE, FALSE, FALSE, FALSE, TRUE, TRUE, FALSE), nthreads = B, block = 64L,
      ws = if (big) c(7, stride) else NULL
    )
    if (any(res[[5]] < 0)) stop("internal error: GPU walktrap workspace overflow (please report)", call. = FALSE)
    out <- list(res[[5]], res[[6]])
  } else {
    out <- .Call(egk_cpu_walktrap, B, p, .dbl(net), as.integer(steps), as.integer(threads))
  }
  list(membership = matrix(out[[1]], nrow = p), modularity = out[[2]])
}

# TEFI for many replicates (always on the CPU: negligible cost; no limit on p)
.k_tefi <- function(C, wc) {
  d <- dim(C); p <- d[1]; B <- d[3]
  wc <- wc; wc[is.na(wc)] <- 0L
  storage.mode(wc) <- "integer"
  .Call(egk_cpu_tefi, B, p, .dbl(C), wc)
}

# A double vector/array for .Call without copying (C code reads it only)
.dbl <- function(x) if (is.double(x)) x else as.double(x)

# Bivariate normal CDF (method 0: EGAnet Drezner-Wesolowsky with supplied
# marginals p1, p2; method 1: angular quadrature) and quantiles, for validation.
.k_bvn <- function(h, k, r, method = 1L, p1 = stats::pnorm(h), p2 = stats::pnorm(k), device = "cpu") {
  n <- length(h)
  if (device == "cuda") {
    res <- .egpu_launch(
      2L, "k_bvn",
      list(n, as.double(h), as.double(k), as.double(r), as.integer(method), as.double(p1),
           as.double(p2), n),
      c("int_scalar", "dbl", "dbl", "dbl", "int_scalar", "dbl", "dbl", "dbl_scratch"),
      c(rep(FALSE, 7), TRUE), nthreads = n, block = 128L
    )
    return(res[[8]])
  }
  .Call(egk_cpu_bvn, as.double(h), as.double(k), as.double(r), as.integer(method),
        as.double(p1), as.double(p2))
}

.k_qnorm <- function(p, method = 1L) .Call(egk_cpu_qnorm, as.double(p), as.integer(method))

# exp (fn = 0) or log (fn = 1) as the kernels evaluate them on `device`
# ("cpu": libm; "cuda": the module's EGK_EXP/EGK_LOG), for validation.
.k_libm <- function(x, fn = 0L, device = "cpu") {
  n <- length(x)
  if (device == "cuda") {
    res <- .egpu_launch(2L, "k_libm", list(n, as.double(x), as.integer(fn), n),
                        c("int_scalar", "dbl", "int_scalar", "dbl_scratch"),
                        c(FALSE, FALSE, FALSE, TRUE), nthreads = n, block = 128L)
    return(res[[4]])
  }
  if (fn == 0L) exp(as.double(x)) else log(as.double(x))
}
