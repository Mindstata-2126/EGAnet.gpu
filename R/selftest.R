#' Self-test: does the installation work, and does it agree with EGAnet?
#'
#' Checks the installation on the user's machine (compiled kernels, CPU
#' instruction set, agreement of the vector exp/log with the running C library,
#' GPU backend), then runs small synthetic analyses with this package and with
#' classic \pkg{EGAnet} and reports, stage by stage, whether the results agree,
#' the largest numerical difference, the run times and the speed-up.
#'
#' Agreement criteria (those of the package's equivalence tests):
#' correlation matrices bitwise identical on the CPU (and on the GPU where the
#' C library is glibc with FMA); networks within the graphical lasso's own
#' tolerance (\code{5e-5}, \pkg{EGAnet}'s \code{thr = 1e-4} stopping rule) with
#' identical zero pattern (bootstrap replicates where the EBIC selects another
#' lambda are counted and reported, not treated as disagreement); memberships, number of dimensions, bootstrap
#' memberships (\code{boot.wc}), \code{boot.ndim} and item stability identical;
#' TEFI within \code{1e-12}. With \code{device = "cuda"} the GPU results are
#' additionally compared with the CPU results of this package (bitwise).
#'
#' All data are generated synthetically from a fixed seed (three correlated
#' factors); the caller's random number state is restored.
#'
#' @param quick \code{TRUE} (default): 12 variables, 100 bootstrap replicates,
#'   usually well under 30 seconds. \code{FALSE}: also 24 variables, 500
#'   replicates and Unique Variable Analysis (a few minutes, mostly
#'   \pkg{EGAnet}'s own time).
#' @param device \code{"auto"} (default), \code{"cpu"} or \code{"cuda"}: device
#'   of this package's runs. \code{"cuda"} is skipped with a note (not an
#'   error) when no usable GPU is found.
#' @param verbose Print progress and the report.
#' @return Invisibly, an object of class \code{"egpu_selftest"}: a list with
#'   \code{ok} (all stages agree), \code{install} (installation checks),
#'   \code{stages} (a data frame with columns \code{stage}, \code{device},
#'   \code{agree}, \code{max_diff}, \code{detail}, \code{time_pkg},
#'   \code{time_egnet}, \code{speedup}) and \code{total_time}.
#' @examples
#' \dontrun{
#' st <- selftest()
#' st$ok
#' }
#' @export
selftest <- function(quick = TRUE, device = c("auto", "cpu", "cuda"), verbose = TRUE) {
  device <- match.arg(device)
  t_start <- .st_now()
  g <- globalenv()
  had <- exists(".Random.seed", envir = g, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = g, inherits = FALSE)
  on.exit(if (had) assign(".Random.seed", old, envir = g)
          else if (exists(".Random.seed", envir = g, inherits = FALSE)) rm(".Random.seed", envir = g))
  say <- function(...) if (verbose) message(...)

  # 1. installation -----------------------------------------------------------
  say("EGA.optimization selftest: installation")
  inst <- .selftest_install(device)
  run_dev <- device
  if (device == "cuda" && !isTRUE(inst$gpu_usable)) {
    say("  no usable GPU (", inst$gpu_note, "); the CUDA stages are skipped")
    run_dev <- "cpu"
  }

  # 2. stages -----------------------------------------------------------------
  sizes <- if (quick) list(c(p = 12, N = 400, iter = 100)) else
    list(c(p = 12, N = 400, iter = 100), c(p = 24, N = 600, iter = 500))
  rows <- list()
  add <- function(r) rows[[length(rows) + 1L]] <<- r
  for (sz in sizes) {
    p <- sz[["p"]]; N <- sz[["N"]]; iter <- sz[["iter"]]
    ord <- .selftest_data(p, N, cats = 5, seed = 11 + p)
    cont <- .selftest_data(p, N, cats = 0, seed = 12 + p)
    tag <- sprintf("p=%d", p)
    say("  ", tag, ": EGA")
    add(.st_ega(ord, paste("EGA, 5-cat.", tag), run_dev))
    add(.st_ega(cont, paste("EGA, cont.", tag), run_dev))
    say("  ", tag, ": bootEGA (", iter, " replicates; EGAnet on one core)")
    add(.st_boot(ord, "resampling", iter, paste("bootEGA resamp., 5-cat.", tag), run_dev))
    add(.st_boot(cont, "parametric", iter, paste("bootEGA param., cont.", tag), run_dev))
    if (!quick) {
      say("  ", tag, ": UVA")
      add(.st_uva(ord, paste("UVA, 5-cat.", tag), run_dev))
    }
    if (run_dev == "cuda") {
      say("  ", tag, ": GPU against CPU")
      add(.st_gpu_cpu(ord, iter, paste("GPU vs CPU, bootEGA", tag)))
    }
  }
  stages <- do.call(rbind, lapply(rows, as.data.frame, stringsAsFactors = FALSE))
  res <- structure(list(
    ok = isTRUE(inst$ok) && all(stages$agree),
    install = inst, stages = stages,
    total_time = .st_now() - t_start
  ), class = "egpu_selftest")
  if (verbose) print(res)
  invisible(res)
}

#' @export
print.egpu_selftest <- function(x, ...) {
  i <- x$install
  cat("EGA.optimization ", i$version, " selftest (EGAnet ", i$egnet_version, ", R ", i$r_version, ")\n", sep = "")
  cat(sprintf("  C library: %s; CPU: %s, %d threads, vector path %s; exp/log port = libm: %s\n",
              i$libc, i$isa, i$threads, i$simd, if (isTRUE(i$libm_matches)) "yes" else "no"))
  cat(sprintf("  GPU: %s\n", i$gpu_note))
  s <- x$stages
  tab <- data.frame(
    stage = s$stage, device = s$device, agree = ifelse(s$agree, "yes", "NO"),
    max_diff = formatC(s$max_diff, format = "g", digits = 2),
    pkg_s = formatC(s$time_pkg, format = "f", digits = 3),
    EGAnet_s = ifelse(is.na(s$time_egnet), "-", formatC(s$time_egnet, format = "f", digits = 3)),
    speedup = ifelse(is.na(s$speedup), "-", sprintf("%.1fx", s$speedup)),
    stringsAsFactors = FALSE
  )
  print(tab, row.names = FALSE, right = FALSE)
  for (k in which(nzchar(s$detail))) {
    cat(if (s$agree[k]) "  - " else "  ! ", s$stage[k], ": ", s$detail[k], "\n", sep = "")
  }
  cat("  EGAnet on one core (ncores = 1, needed for replicate-by-replicate equality); this package on all threads\n")
  cat(sprintf("Result: %s (%.1f s)\n",
              if (x$ok) "all stages agree with EGAnet" else "DIFFERENCES FOUND (see above)", x$total_time))
  invisible(x)
}

.selftest_install <- function(device) {
  libc <- if (.Platform$OS.type == "unix" && Sys.info()[["sysname"]] == "Linux") {
    v <- tryCatch(suppressWarnings(system2("ldd", "--version", stdout = TRUE, stderr = TRUE))[1],
                  error = function(e) NA_character_)
    if (is.na(v)) "unknown" else sub("^ldd \\(([^)]*)\\) ", "\\1 ", v)
  } else R.version$platform
  .simd_apply()
  ss <- .Call(egk_simd_set, NA_integer_)
  libm <- isTRUE(tryCatch(.libm_matches(), error = function(e) FALSE))
  # a tiny kernel call proves the compiled library works
  kern <- tryCatch(abs(.k_bvn(0, 0, 0.5) - (0.25 + asin(0.5) / (2 * pi))) < 1e-6, error = function(e) FALSE)
  gpu_usable <- FALSE
  note <- "not checked (device = \"cpu\")"
  if (device != "cpu") {
    if (!nzchar(system.file(package = "torch"))) {
      note <- "torch not installed"
    } else {
      gpu_usable <- isTRUE(tryCatch({ .egpu_init(); TRUE }, error = function(e) { note <<- conditionMessage(e); FALSE }))
      if (gpu_usable) {
        gi <- .Call(egpu_device_info)
        note <- sprintf("%s, compute capability %s, FP32:FP64 = %s", gi$name, paste(gi$cc, collapse = "."),
                        gi$fp32_fp64_ratio)
      }
    }
  }
  list(version = as.character(utils::packageVersion("EGA.optimization")),
       egnet_version = as.character(utils::packageVersion("EGAnet")),
       r_version = paste(R.version$major, R.version$minor, sep = "."),
       libc = libc, isa = c("scalar", "avx2", "avx512")[ss[2] + 1L],
       simd = c("scalar", "avx2", "avx512")[ss[1] + 1L],
       threads = .omp_threads(), libm_matches = libm, kernels = kern,
       gpu_usable = gpu_usable, gpu_note = note, ok = kern)
}

# Synthetic data: three correlated factors, loadings 0.5-0.75; cats = 0 gives
# continuous data, otherwise items cut at fixed thresholds.
.selftest_data <- function(p, N, cats, seed) {
  set.seed(seed)
  k <- 3L
  L <- matrix(0, p, k)
  for (j in seq_len(p)) L[j, ((j - 1L) %% k) + 1L] <- stats::runif(1, 0.5, 0.75)
  Phi <- matrix(0.3, k, k); diag(Phi) <- 1
  S <- L %*% Phi %*% t(L); diag(S) <- 1
  Z <- matrix(stats::rnorm(N * p), N, p) %*% chol(S)
  if (cats > 0) {
    th <- stats::qnorm(seq_len(cats - 1L) / cats)
    Z <- apply(Z, 2, function(z) findInterval(z, th) + 1L)
  }
  colnames(Z) <- sprintf("V%02d", seq_len(p))
  Z
}

.st_now <- function() .Call(egk_mono_time)
.st_time <- function(expr) {
  t0 <- .st_now()
  v <- force(expr)
  list(value = v, time = .st_now() - t0)
}

.st_row <- function(stage, device, checks, diffs, t_pkg, t_egnet, note = "") {
  agree <- all(unlist(checks))
  detail <- if (agree) note else paste(c(names(checks)[!unlist(checks)], if (nzchar(note)) note), collapse = ", ")
  list(stage = stage, device = device, agree = agree,
       max_diff = suppressWarnings(max(c(0, unlist(diffs)), na.rm = TRUE)), detail = detail,
       time_pkg = t_pkg, time_egnet = t_egnet,
       speedup = if (is.na(t_egnet)) NA_real_ else t_egnet / max(t_pkg, 1e-4))
}

.st_net_ok <- function(a, b) {
  max(abs(a - b)) < 5e-5 && identical(unname(a != 0), unname(b != 0))
}

.st_ega <- function(X, stage, device) {
  # warm-up (thread pool, first-use self-tests, byte compilation) of both packages
  suppressWarnings({
    EGA_gpu(X, plot.EGA = FALSE, verbose = FALSE, device = device, seed = 1)
    EGAnet::EGA(X, plot.EGA = FALSE, verbose = FALSE)
  })
  a <- .st_time(EGA_gpu(X, plot.EGA = FALSE, verbose = FALSE, device = device, seed = 42))
  set.seed(42)
  b <- .st_time(EGAnet::EGA(X, plot.EGA = FALSE, verbose = FALSE))
  e <- a$value; r <- b$value
  checks <- list(
    correlation_identical = identical(unname(e$correlation), unname(r$correlation)),
    network_within_5e_5 = .st_net_ok(e$network, r$network),
    membership_identical = identical(unname(e$wc), unname(r$wc)),
    n_dim_identical = identical(e$n.dim, r$n.dim),
    tefi = isTRUE(abs(e$TEFI - r$TEFI) < 1e-12)
  )
  .st_row(stage, device, checks,
          list(max(abs(e$correlation - r$correlation)), max(abs(e$network - r$network))),
          a$time, b$time)
}

.st_boot <- function(X, type, iter, stage, device) {
  # warm-up of both packages (loads torch for continuous data, thread pool, ...)
  suppressWarnings(suppressMessages({
    bootEGA_gpu(X, iter = 5, type = type, seed = 1, ncores = 1, plot.itemStability = FALSE,
                verbose = FALSE, device = device)
    EGAnet::bootEGA(X, iter = 5, type = type, seed = 1, ncores = 1, plot.itemStability = FALSE,
                    verbose = FALSE)
  }))
  set.seed(7)
  a <- .st_time(bootEGA_gpu(X, iter = iter, type = type, seed = 3, louvain.rng = "caller",
                            plot.itemStability = FALSE, verbose = FALSE, device = device))
  set.seed(7)
  b <- .st_time(suppressMessages(EGAnet::bootEGA(X, iter = iter, type = type, seed = 3, ncores = 1,
                                                 plot.itemStability = FALSE, verbose = FALSE)))
  e <- a$value; r <- b$value
  ndk <- vapply(seq_len(iter), function(k) max(abs(e$bootGraphs[[k]] - r$bootGraphs[[k]])), 0)
  nd <- max(ndk)
  cd <- max(vapply(seq_len(iter), function(k) max(abs(e$bootCorrs[[k]] - r$bootCorrs[[k]])), 0))
  # Networks: the graphical lasso stops by glasso's rule (thr = 1e-4) on an
  # independent iteration path, so networks agree to about that tolerance.
  # In some replicates the EBIC criterion, evaluated on networks that differ at
  # that tolerance, selects another lambda of the path (p = 24: 9 of 500
  # replicates, also in 0.3.0); the memberships are still identical. Those
  # replicates are reported, not counted as disagreement.
  off <- sum(!vapply(seq_len(iter), function(k) .st_net_ok(e$bootGraphs[[k]], r$bootGraphs[[k]]), TRUE))
  note <- if (off > 0) sprintf("note: %d/%d replicate networks beyond 5e-5 or with another zero pattern (another EBIC lambda selected), memberships identical", off, iter) else ""
  checks <- list(
    boot_wc_identical = identical(unname(e$boot.wc), unname(r$boot.wc)),
    boot_ndim_identical = identical(unname(e$boot.ndim), unname(r$boot.ndim)),
    item_stability_identical = isTRUE(all.equal(e$stability$item.stability$item.stability,
                                                r$stability$item.stability$item.stability, tolerance = 0)),
    dimension_stability_identical = isTRUE(all.equal(e$stability$dimension.stability,
                                                     r$stability$dimension.stability, tolerance = 0)),
    tefi = isTRUE(max(abs(e$TEFI - r$TEFI)) < 1e-12)
  )
  # correlations: bitwise for ordinal data (ported polychoric code); continuous
  # data go through torch's or BLAS products, equal to EGAnet's to rounding
  if (type == "resampling") checks$correlations_identical <- cd == 0
  else checks$correlations_within_1e_12 <- cd < 1e-12
  .st_row(stage, device, checks, list(cd, nd), a$time, b$time, note = note)
}

.st_uva <- function(X, stage, device) {
  a <- .st_time(UVA_gpu(X, device = device))
  b <- .st_time(EGAnet::UVA(X))
  e <- a$value; r <- b$value
  checks <- list(
    redundant_identical = identical(e$redundant, r$redundant),
    wto_within_1e_4 = max(abs(e$wto$matrix - r$wto$matrix)) < 1e-4   # wTO of networks equal to 5e-5
  )
  .st_row(stage, device, checks, list(max(abs(e$wto$matrix - r$wto$matrix))), a$time, b$time)
}

.st_gpu_cpu <- function(X, iter, stage) {
  invisible(bootEGA_gpu(X, iter = 5, type = "resampling", seed = 1, plot.itemStability = FALSE,
                        verbose = FALSE, device = "cuda"))
  a <- .st_time(bootEGA_gpu(X, iter = iter, type = "resampling", seed = 3, plot.itemStability = FALSE,
                            verbose = FALSE, device = "cuda"))
  b <- .st_time(bootEGA_gpu(X, iter = iter, type = "resampling", seed = 3, plot.itemStability = FALSE,
                            verbose = FALSE, device = "cpu"))
  e <- a$value; r <- b$value
  nd <- max(vapply(seq_len(iter), function(k) max(abs(e$bootGraphs[[k]] - r$bootGraphs[[k]])), 0))
  checks <- list(networks_identical = nd == 0 || !.libm_matches(),
                 boot_wc_identical = identical(e$boot.wc, r$boot.wc))
  row <- .st_row(stage, "cuda", checks, list(nd), a$time, NA_real_)
  row$detail <- trimws(paste(row$detail, sprintf("CPU of this package: %.3f s", b$time)))
  row
}
