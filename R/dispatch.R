# Device "auto": per-stage choice between the CPU and a CPU + GPU split ------
#
# device = "auto" runs everything that is not a batched kernel on the CPU
# (torch, eigen, Louvain, walktrap) and lets the two kernels that are pure
# functions of their task -- the polychoric correlation of an item pair and the
# EBICglasso path of a replicate -- be shared between the CPU threads and the
# GPU through one dynamic work queue (src/egk_cpu.c, egk_het_*). The GPU
# kernels evaluate exp/log with the glibc port (egk_libm.h), so on a system
# whose libm passes .libm_matches() a task gives the same bits on either
# device: the output of device = "auto" is identical to device = "cpu".
# The cost model below only decides whether to bring the GPU in (and the
# initial share of the work); it can change speed, never results.
#
# Options:
#   EGA.optimization.split = "auto" (default: cost model), "never" (CPU only),
#     "always" (use the GPU whenever it is usable);
#   EGA.optimization.dispatch_file: calibration file (default in the user cache dir).

.split_option <- function() match.arg(getOption("EGA.optimization.split", "auto"), c("auto", "never", "always"))

# Set the "auto" flag for the duration of the calling function
.enter_auto <- function(envir) {
  prev <- .egpu_state$auto
  .egpu_state$auto <- TRUE
  do.call("on.exit", list(substitute(.egpu_state$auto <- PREV, list(PREV = prev)), add = TRUE), envir = envir)
  invisible(TRUE)
}

# Is the GPU usable for a split? Initialises CUDA once; a failure is
# remembered for the session and makes "auto" use the CPU.
.gpu_usable <- function() {
  if (!is.null(.egpu_state$usable)) return(.egpu_state$usable)
  ok <- .libm_matches() && isTRUE(tryCatch({ .egpu_init(); TRUE }, error = function(e) {
    .egpu_state$usable_error <- conditionMessage(e)
    FALSE
  }))
  .egpu_state$usable <- ok
  ok
}

.cpu_isa_name <- function() c("scalar", "avx2", "avx512")[.Call(egk_simd_set, NA_integer_)[1] + 1L]

# Hardware summary used as the key of the calibration file
.hw_key <- function() {
  gi <- if (isTRUE(.egpu_state$usable)) .Call(egpu_device_info) else NULL
  list(host = Sys.info()[["nodename"]], threads = .omp_threads(), isa = .cpu_isa_name(),
       gpu = if (is.null(gi)) NA_character_ else gi$name,
       cc = if (is.null(gi)) NA_character_ else paste(gi$cc, collapse = "."),
       fp64_ratio = if (is.null(gi)) NA_integer_ else gi$fp32_fp64_ratio,
       pkg = as.character(utils::packageVersion("EGA.optimization")))
}

.dispatch_file <- function() {
  f <- getOption("EGA.optimization.dispatch_file", NULL)
  if (!is.null(f)) return(f)
  file.path(tools::R_user_dir("EGA.optimization", "cache"), paste0("dispatch-", Sys.info()[["nodename"]], ".rds"))
}

# Calibration data: per-task throughputs (tasks / s) of each device, at two
# sizes per stage, measured on synthetic data with all CPU threads.
# poly: tasks = item pairs x replicates (N = 500, 5 categories; rate ~ 1 / N);
# glasso: tasks = replicates (p = 16 and 48; rate ~ p^-a, a fitted).
.dispatch_measure <- function() {
  ns_time <- function(f) { t0 <- proc.time()[["elapsed"]]; f(); proc.time()[["elapsed"]] - t0 }
  old <- .egpu_state$auto; on.exit(.egpu_state$auto <- old)
  .egpu_state$auto <- NULL
  st <- if (exists(".Random.seed", globalenv(), inherits = FALSE)) get(".Random.seed", globalenv()) else NULL
  on.exit(if (is.null(st)) { if (exists(".Random.seed", globalenv())) rm(".Random.seed", envir = globalenv()) }
          else assign(".Random.seed", st, envir = globalenv()), add = TRUE)
  set.seed(20261119)
  out <- list()
  for (p in c(16L, 48L)) {
    N <- 500L; B <- if (p == 16L) 512L else 128L
    Bg <- if (p == 16L) 8L else 2L # GPU glasso replicates (slow on low-FP64 cards)
    Z <- matrix(stats::rnorm(N * p), N) %*% chol(matrix(0.3, p, p) + diag(0.7, p))
    X0 <- matrix(as.integer(findInterval(Z, c(-1.5, -0.5, 0.5, 1.5))), N)
    idx <- matrix(sample.int(N, N * B, TRUE), N)
    pr <- which(upper.tri(diag(p)), arr.ind = TRUE)
    np <- nrow(pr)
    run_poly <- function(mode) .k_poly_het(X0, idx, seq_len(B), pr, mode = mode, tasks = B * np)
    run_poly(1L) # compile / warm the module
    tc <- min(replicate(3, ns_time(function() run_poly(0L))))
    tg <- min(replicate(3, ns_time(function() run_poly(1L))))
    R <- run_poly(0L)$R[, , 1:64, drop = FALSE]
    lam <- .lambda_matrix(R, 100, 0.1)
    run_gl <- function(mode, b) .k_gl_het(R[, , seq_len(b), drop = FALSE], N, lam[, seq_len(b), drop = FALSE],
                                          mode = mode)
    run_gl(1L, 1L)
    gc_ <- min(replicate(2, ns_time(function() run_gl(0L, 64L))))
    gg <- ns_time(function() run_gl(1L, Bg))
    out[[paste0("p", p)]] <- c(p = p, poly_cpu = B * np / max(tc, 1e-3), poly_gpu = B * np / max(tg, 1e-3),
                               gl_cpu = 64 / max(gc_, 1e-3), gl_gpu = Bg / max(gg, 1e-3))
  }
  do.call(rbind, out)
}

# Calibration table for this machine (measured once, cached on disk; the
# cache is keyed by host, threads, CPU ISA, GPU and package version).
.dispatch_table <- function(force = FALSE) {
  if (!force && !is.null(.egpu_state$dispatch)) return(.egpu_state$dispatch)
  if (!.gpu_usable()) return(NULL)
  key <- .hw_key()
  f <- .dispatch_file()
  tab <- if (!force && file.exists(f)) tryCatch(readRDS(f), error = function(e) NULL) else NULL
  if (is.null(tab) || !identical(tab$key, key)) {
    rates <- .dispatch_measure()
    tab <- list(key = key, rates = rates, date = format(Sys.time()))
    try({
      dir.create(dirname(f), recursive = TRUE, showWarnings = FALSE)
      tmp <- paste0(f, ".", Sys.getpid(), ".tmp")
      saveRDS(tab, tmp)
      file.rename(tmp, f)
    }, silent = TRUE)
  }
  .egpu_state$dispatch <- tab
  tab
}

# Calibration file of this machine read without starting the GPU (NULL when
# absent or made with other CPU-side settings); used to avoid starting CUDA for
# a stage the GPU would not speed up
.dispatch_cached <- function() {
  if (!is.null(.egpu_state$dispatch)) return(.egpu_state$dispatch)
  if (!is.null(.egpu_state$dispatch_cached)) return(.egpu_state$dispatch_cached)
  f <- .dispatch_file()
  tab <- if (file.exists(f)) tryCatch(readRDS(f), error = function(e) NULL) else NULL
  k <- c("host", "threads", "isa", "pkg")
  now <- list(host = Sys.info()[["nodename"]], threads = .omp_threads(), isa = .cpu_isa_name(),
              pkg = as.character(utils::packageVersion("EGA.optimization")))
  if (is.null(tab) || !identical(tab$key[k], now[k])) return(NULL)
  .egpu_state$dispatch_cached <- tab
  tab
}

# Rate of `what` ("poly_cpu", ...) at size s (p for glasso, N for poly) by
# power-law interpolation between the two calibration points
.rate_at <- function(tab, what, s, stage) {
  r <- tab$rates
  if (stage == "poly") return(r[1, what] * 500 / max(s, 1))
  x <- log(r[, "p"]); y <- log(r[, what])
  a <- (y[2] - y[1]) / (x[2] - x[1])
  exp(y[1] + a * (log(max(s, 2)) - x[1]))
}

# Prior CPU throughput (before any calibration exists) used only to decide
# whether a batch is big enough to justify starting the GPU at all
.cpu_prior <- function(stage, s) {
  thr <- .omp_threads()
  if (stage == "poly") 60000 * thr * 500 / max(s, 1) else 60 * thr * (16 / max(s, 2))^2.6
}

# Mode for a kernel call: 0 = CPU only, 2 = CPU + GPU split.
# stage "poly": work = tasks, size = N; stage "glasso": work = replicates, size = p.
# Returns list(mode, tune = c(gmax, gmin, cchunk, gshare0)).
.het_plan <- function(stage, work, size) {
  cpu_only <- list(mode = 0L, tune = NULL)
  if (!isTRUE(.egpu_state$auto) || work < 1) return(cpu_only)
  sp <- .split_option()
  if (sp == "never") return(cpu_only)
  min_s <- getOption("EGA.optimization.split_min_seconds", 0.25)
  st <- if (stage == "poly") "poly" else "gl"
  worth <- function(tab) {
    rc <- .rate_at(tab, paste0(st, "_cpu"), size, stage)
    rg <- .rate_at(tab, paste0(st, "_gpu"), size, stage)
    t_cpu <- work / rc
    t_split <- work / (rc + rg) + 0.002
    list(ok = t_cpu >= min_s * 0.2 && t_split <= 0.9 * t_cpu, rc = rc, rg = rg, t_cpu = t_cpu)
  }
  if (sp == "auto" && is.null(.egpu_state$init)) {
    # GPU not started yet in this session: worth it only for long batches ...
    cached <- .dispatch_cached()
    est <- if (is.null(cached)) work / .cpu_prior(stage, size) else worth(cached)$t_cpu
    if (est < getOption("EGA.optimization.split_cold_seconds", 3)) return(cpu_only)
    # ... and not when this machine's calibration says the GPU does not help
    if (!is.null(cached) && !worth(cached)$ok) return(cpu_only)
  }
  if (!.gpu_usable()) return(cpu_only)
  tab <- .dispatch_table()
  if (is.null(tab)) return(cpu_only)
  w <- worth(tab); rc <- w$rc; rg <- w$rg
  if (sp == "auto" && !w$ok) return(cpu_only)
  share <- rg / (rg + rc)
  thr <- .omp_threads()
  tune <- if (stage == "poly") {
    # GPU launches of ~10 ms; CPU ranges of a few ms per thread team
    c(gmax = max(1024, min(work, ceiling(rg * 0.01))), gmin = if (sp == "always") 1 else 2048,
      cchunk = max(256 * thr, ceiling(rc * 0.004)), gshare0 = share)
  } else {
    # one GPU range takes at most ~50 ms (a straggler costs at most that)
    c(gmax = max(1, min(work, ceiling(rg * 0.05))), gmin = 1, cchunk = max(thr, ceiling(rc * 0.01)), gshare0 = share)
  }
  list(mode = 2L, tune = tune)
}

# Kernel calls through the work queue ------------------------------------------

.het_module <- function(p, mode) if (mode == 0L) NULL else .egpu_module(p)

# Polychorics of resampled replicates X0[idx[, ids[r]], ]; pr: pair matrix
# (1-based rows/cols); mode 0/1/2 (CPU / GPU / split)
.k_poly_het <- function(X0, idx, ids, pr, mode, tasks, empty.method = 0L, empty.value = 0, precise = FALSE,
                        tol = 1e-5, max_iter = 100L, threads = .omp_threads(), tune = NULL) {
  p <- ncol(X0)
  if (is.null(tune)) tune <- c(gmax = max(4096, min(tasks, 262144)), gmin = 1, cchunk = 256 * threads, gshare0 = 0.5)
  storage.mode(X0) <- "integer"; storage.mode(idx) <- "integer"
  r <- .Call(egk_het_polychoric, .het_module(p, mode), as.integer(mode), 0L, X0, nrow(X0), as.integer(p), idx,
             nrow(idx), as.integer(ids), as.integer(pr[, 1] - 1L), as.integer(pr[, 2] - 1L),
             as.integer(empty.method), as.double(empty.value), as.integer(precise), as.double(tol),
             as.integer(max_iter), as.integer(threads), as.double(tune))
  .egpu_state$last_split <- c(stage = 1, r[[2]])
  list(R = r[[1]], stats = r[[2]])
}

# Dense version: X is an N x p x B integer array (missing = 99)
.k_poly_het_dense <- function(X, pr, mode, empty.method = 0L, empty.value = 0, precise = FALSE, tol = 1e-5,
                              max_iter = 100L, threads = .omp_threads(), tune = NULL) {
  d <- dim(X)
  if (is.null(tune)) tune <- c(gmax = 262144, gmin = 1, cchunk = 256 * threads, gshare0 = 0.5)
  storage.mode(X) <- "integer"
  r <- .Call(egk_het_polychoric, .het_module(d[2], mode), as.integer(mode), 1L, X, d[1], as.integer(d[2]), NULL,
             d[1], NULL, as.integer(pr[, 1] - 1L), as.integer(pr[, 2] - 1L), as.integer(empty.method),
             as.double(empty.value), as.integer(precise), as.double(tol), as.integer(max_iter),
             as.integer(threads), as.double(tune))
  .egpu_state$last_split <- c(stage = 1, r[[2]])
  list(R = r[[1]], stats = r[[2]])
}

.k_gl_het <- function(S, n, lambda, mode, thr = 1e-4, maxit = 1e4, penalize.diagonal = FALSE,
                      countDiagonal = FALSE, gammas = c(0.5, 0.25, 0), threads = .omp_threads(), tune = NULL,
                      precision = "egnet", thr_given = FALSE) {
  d <- dim(S); p <- d[1]; B <- d[3]; nl <- nrow(lambda)
  tr <- .glasso_rule(precision, thr, thr_given)
  if (is.null(tune)) tune <- c(gmax = max(8, min(B, 4096)), gmin = 1, cchunk = threads, gshare0 = 0.5)
  r <- .Call(egk_het_ebicglasso, .het_module(p, mode), as.integer(mode), as.integer(B), as.integer(p), .dbl(S),
             as.double(n), .dbl(lambda), as.integer(nl), tr[["tol"]], as.integer(tr[["rule"]]),
             as.integer(maxit), as.integer(penalize.diagonal), as.integer(countDiagonal), as.double(gammas),
             as.integer(threads), as.double(tune))
  .egpu_state$last_split <- c(stage = 2, r[[5]])
  info <- r[[4]]
  dimnames(info) <- list(c("opt", "lambda", "gamma", "criterion"), NULL)
  list(net = r[[3]], info = info, lik = r[[1]], E = r[[2]], stats = r[[5]])
}

#' Device dispatch of \code{device = "auto"}
#'
#' Reports the hardware seen by the package (CPU instruction set and threads,
#' GPU name, compute capability and FP32:FP64 throughput ratio) and the
#' calibrated throughputs that \code{device = "auto"} uses to decide, per
#' kernel call, whether the polychoric and EBICglasso tasks are shared between
#' the CPU and the GPU. The split never changes results: each task is computed
#' by the same operations on either device (the GPU evaluates exp/log with a
#' port of the C library's functions), so \code{device = "auto"} returns
#' exactly what \code{device = "cpu"} returns. When the C library is not the
#' variant the port reproduces, or no GPU is usable, "auto" runs on the CPU.
#'
#' @param calibrate Re-measure the throughputs (a few seconds, including the start of CUDA) and
#'   rewrite the calibration file.
#' @return A list with \code{key} (hardware), \code{rates} (tasks per second
#'   of each device at two problem sizes), \code{libm_matches}, \code{gpu_usable}
#'   and, when it failed, \code{gpu_error}.
#' @examples
#' \dontrun{
#' gpu_dispatch()
#' }
#' @export
gpu_dispatch <- function(calibrate = FALSE) {
  ok <- .gpu_usable()
  tab <- if (ok) .dispatch_table(force = calibrate) else NULL
  list(key = if (is.null(tab)) .hw_key() else tab$key, rates = tab$rates, date = tab$date,
       libm_matches = .libm_matches(), gpu_usable = ok, gpu_error = .egpu_state$usable_error)
}
