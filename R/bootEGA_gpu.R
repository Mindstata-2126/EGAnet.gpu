#' Bootstrap EGA on the GPU (drop-in for \code{EGAnet::bootEGA})
#'
#' Same arguments, defaults and return value (class \code{"bootEGA"}) as
#' \code{\link[EGAnet]{bootEGA}} in \pkg{EGAnet} 2.4. All replicates are
#' processed as one batch: data generation, correlations, the EBICglasso
#' path and Walktrap run on the device; the result is fed to
#' \pkg{EGAnet}'s own \code{dimensionStability}/\code{itemStability}, so
#' stability statistics (including EGAnet's label homogenisation) are
#' computed by the reference code.
#'
#' @section Random numbers:
#' With \code{rng = "EGAnet"} (default) the bootstrap samples are generated
#' with \pkg{EGAnet}'s own seeded generators (xoshiro256++ seeds, ziggurat
#' normals, \code{MASS::mvrnorm}-style eigen factor) exactly as
#' \code{EGAnet::bootEGA(seed = )} does, so every replicate equals the
#' corresponding EGAnet replicate and the results can be compared one to one.
#' With \code{rng = "torch"} the samples are drawn on the device with
#' \pkg{torch}'s generator (statistically equivalent, not identical).
#'
#' \code{rng = "bartlett"} (parametric bootstrap only, Pearson correlations,
#' i.e. \code{corr = "auto"} or \code{"pearson"}; never the default) does not
#' generate the \eqn{N \times p} samples at all. The scatter matrix of
#' \eqn{N} multivariate normal observations about their mean is Wishart with
#' \eqn{N - 1} degrees of freedom and scale \eqn{\Sigma}; by Bartlett's
#' decomposition it equals \eqn{F A A^\top F^\top} with \eqn{F F^\top =
#' \Sigma} (EGAnet's eigen factor) and \eqn{A} lower triangular,
#' \eqn{A_{ii}^2 \sim \chi^2_{N-i}}, \eqn{A_{ij} \sim N(0, 1)} for
#' \eqn{i > j}. Each replicate's correlation matrix is computed from it in
#' \eqn{O(p^3)} instead of \eqn{O(N p^2)} operations. Its distribution is
#' exactly that of the Pearson correlation matrix of a parametric bootstrap
#' sample, but the replicates are not those of \pkg{EGAnet} (no replicate by
#' replicate comparison); results are reproducible from \code{seed} (R's
#' Mersenne-Twister seeded per replicate with EGAnet's replicate seeds; R's
#' RNG state, and thus the Louvain stream, is not affected).
#'
#' The Louvain unidimensionality check (\code{uni.method = "louvain"}, the
#' default) is randomised and uses R's generator, which \pkg{EGAnet} does not
#' seed. Replicates in which this check decides the number of dimensions can
#' therefore differ between two identical \code{EGAnet::bootEGA(seed = )}
#' calls when \code{ncores > 1} (its parallel workers start from unrelated RNG
#' states). \code{louvain.rng} controls this step:
#' \describe{
#'   \item{\code{"seed"} (default)}{R's generator is set with
#'     \code{set.seed(seed)} before the empirical EGA, so \code{bootEGA_gpu}
#'     is reproducible across sessions and machines.}
#'   \item{\code{"caller"}}{the caller's current RNG stream is used, in the
#'     same order as \code{EGAnet::bootEGA(..., ncores = 1)}; after the same
#'     \code{set.seed()} both give the same replicates, one to one.}
#' }
#' In both cases the caller's RNG state is restored afterwards, as in
#' \pkg{EGAnet}.
#'
#' @param data,n,corr,na.data,model,algorithm,uni.method,iter,type,ncores,EGA.type,plot.itemStability,typicalStructure,plot.typicalStructure,seed,verbose,...
#'   As in \code{\link[EGAnet]{bootEGA}}. \code{ncores} is used for the CPU
#'   parts (CPU kernels, Louvain consensus).
#' @param device \code{"cuda"} (default), \code{"cpu"} or \code{"auto"} (CPU, with the polychoric and EBICglasso tasks shared with the GPU when that pays off; identical results to \code{"cpu"}, see \code{\link{gpu_dispatch}}).
#' @param rng \code{"EGAnet"}, \code{"torch"} or \code{"bartlett"}, see
#'   section Random numbers.
#' @param louvain.rng \code{"seed"} or \code{"caller"}, see section Random
#'   numbers.
#' @param chunk Number of replicates processed per device batch. The default
#'   (\code{NULL}) uses 1000, reduced for many variables so that one batch
#'   needs at most \code{getOption("EGA.optimization.memory", 2e9)} bytes of device
#'   memory. Results do not depend on \code{chunk} with \code{rng = "EGAnet"}.
#' @param precision \code{"egnet"} (default, \pkg{EGAnet}'s glasso stopping
#'   rule with \code{thr = 1e-4}) or \code{"converged"}, see
#'   \code{\link{EGA_gpu}}.
#' @return An object of class \code{"bootEGA"} with the same elements as
#'   \code{EGAnet::bootEGA}.
#' @examples
#' \dontrun{
#' library(EGAnet)
#' boot <- bootEGA_gpu(wmt2[, 7:24], iter = 1000, seed = 1, device = "cuda")
#' summary(boot)
#' boot$stability$item.stability$item.stability$empirical.dimensions
#' }
#' @export
bootEGA_gpu <- function(
    data, n = NULL,
    corr = c("auto", "cor_auto", "cosine", "pearson", "spearman"),
    na.data = c("pairwise", "listwise"),
    model = c("BGGM", "glasso", "TMFG"),
    algorithm = c("leiden", "louvain", "walktrap"),
    uni.method = c("expand", "LE", "louvain"),
    iter = 500, type = c("parametric", "resampling"),
    ncores, EGA.type = c("EGA", "EGA.fit", "hierEGA", "riEGA"),
    plot.itemStability = TRUE, typicalStructure = FALSE,
    plot.typicalStructure = FALSE,
    seed = NULL, verbose = TRUE,
    ...,
    device = getOption("EGA.optimization.device", "cuda"),
    rng = c("EGAnet", "torch", "bartlett"), louvain.rng = c("seed", "caller"), chunk = NULL,
    precision = c("egnet", "converged")
) {
  precision <- match.arg(precision)
  set_default <- .ega_int("set_default")
  ellipse <- list(needs_usable = FALSE, ...)
  corr <- set_default(corr, "auto", EGAnet::bootEGA)
  na.data <- set_default(na.data, "pairwise", EGAnet::auto.correlate)
  model <- set_default(model, "glasso", EGAnet::network.estimation)
  if (is.character(algorithm)) algorithm <- set_default(algorithm, "walktrap", EGAnet::community.detection)
  uni.method <- set_default(uni.method, "louvain", EGAnet::community.unidimensional)
  type <- set_default(type, "parametric", EGAnet::bootEGA)
  EGA.type <- set_default(EGA.type, "ega", EGAnet::bootEGA)
  rng <- match.arg(rng)
  louvain.rng <- match.arg(louvain.rng)
  ncores_given <- !missing(ncores)
  if (missing(ncores)) ncores <- ceiling(parallel::detectCores() / 2)
  ga <- .glasso_args(ellipse)
  ga$precision <- precision
  why <- if (model != "glasso") paste0("model = \"", model, "\"")
         else if (EGA.type != "ega") paste0("EGA.type = \"", EGA.type, "\"")
         else .glasso_unsupported(ga)
  if (!is.null(why)) {
    message("bootEGA_gpu: ", why, " is not accelerated; calling EGAnet::bootEGA().")
    return(EGAnet::bootEGA(data = data, n = n, corr = corr, na.data = na.data, model = model,
                           algorithm = algorithm, uni.method = uni.method, iter = iter,
                           type = type, ncores = ncores, EGA.type = EGA.type,
                           plot.itemStability = plot.itemStability,
                           typicalStructure = typicalStructure,
                           plot.typicalStructure = plot.typicalStructure, seed = seed,
                           verbose = verbose, ...))
  }
  if (rng == "bartlett") {
    if (type != "parametric") stop("rng = \"bartlett\" requires type = \"parametric\"", call. = FALSE)
    if (!corr %in% c("auto", "pearson")) {
      stop("rng = \"bartlett\" gives Pearson correlations; use corr = \"auto\" or \"pearson\"", call. = FALSE)
    }
  }
  device <- .resolve_device(device)
  # kernel threads: all logical CPUs by default; `ncores` keeps EGAnet's
  # meaning (default half the cores) for the R-level parallel parts
  threads <- .cpu_threads(if (ncores_given) ncores else NULL)
  rthreads <- .cpu_threads(ncores)
  data <- .ega_int("bootEGA_errors")(data, n, iter, ncores, typicalStructure,
                                     plot.typicalStructure, seed, verbose, ...)
  data <- as.matrix(data)
  data <- .ega_int("ensure_dimension_names")(data)
  variable_names <- dimnames(data)[[2]]
  p <- length(variable_names)

  # R RNG (Louvain) handling: seed it from `seed`, restore the caller's state
  old_seed <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
  on.exit({
    if (is.null(old_seed)) {
      if (exists(".Random.seed", envir = globalenv())) rm(".Random.seed", envir = globalenv())
    } else assign(".Random.seed", old_seed, envir = globalenv())
  }, add = TRUE)
  if (!is.null(seed) && louvain.rng == "seed") set.seed(seed)

  # Empirical EGA
  empirical_EGA <- do.call(EGA_gpu, c(
    list(data = data, n = n, corr = corr, na.data = na.data, model = model,
         algorithm = algorithm, uni.method = uni.method, plot.EGA = FALSE,
         verbose = FALSE, device = device, precision = precision),
    ellipse[setdiff(names(ellipse), "needs_usable")]
  ))
  n_cases <- empirical_EGA$n
  if (!is.null(seed)) {
    seeds <- .ega_int("reproducible_seeds")(iter, seed)
  } else {
    seeds <- rep(0, iter)
    if (!"suppress" %in% names(ellipse) || !ellipse$suppress) {
      message("Argument 'seed' is set to `NULL`. Results will not be reproducible. Set 'seed' for reproducible results")
    }
  }
  if (rng == "bartlett") {
    ord <- if (!is.null(ellipse$ordinal.categories)) ellipse$ordinal.categories else 7
    if (n_cases <= max(p, ord)) {
      stop("rng = \"bartlett\" needs more cases than variables (and than ordinal.categories)", call. = FALSE)
    }
    if (all(seeds == 0)) seeds <- sample.int(.Machine$integer.max, iter)  # seed = NULL: not reproducible
  }
  if (type == "parametric") {
    mv <- .ega_int("mvrnorm_precompute")(cases = n_cases, Sigma = empirical_EGA$correlation)
    boot_names <- dimnames(.ega_int("ensure_dimension_names")(matrix(0, 1, p)))[[2]]
  } else {
    if (.ega_int("is_symmetric")(data)) {
      stop("type = \"resampling\" requires raw data", call. = FALSE)
    }
    boot_names <- variable_names
  }
  # continuous data on the CPU: torch (default, as previous versions) or
  # EGAnet's own R code (option EGA.optimization.continuous = "egnet", see .egnet_dense)
  dense_egnet <- .egnet_dense(device, rng)
  if (rng == "torch" || (type == "parametric" && !dense_egnet && rng != "bartlett")) .load_torch()
  if (!is.null(seed) && rng == "torch") torch::torch_manual_seed(as.integer(seed %% .Machine$integer.max))

  chunk <- if (is.null(chunk)) .auto_chunk(p, n_cases, device) else max(1L, as.integer(chunk))
  starts <- seq(1L, iter, by = chunk)
  parts <- vector("list", length(starts))
  for (ci in seq_along(starts)) {
    ids <- starts[ci]:min(iter, starts[ci] + chunk - 1L)
    if (rng == "bartlett") {
      R <- .bartlett_batch(ids, seeds, mv, n_cases, p, device, forcePD = is.null(ellipse$forcePD) || isTRUE(ellipse$forcePD))
    } else {
      X <- .generate_bootstrap(data, type, ids, seeds, mv, n_cases, p, rng, device, dense_egnet)
      R <- .correlate_batch(X, corr, device, na.data, threads, ellipse)
    }
    core <- .ega_batch(R, n_cases, algorithm, uni.method, ga, device, threads, ellipse, ncores = rthreads)
    parts[[ci]] <- list(R = R, core = core, fallback = attr(R, "cpu_fallback"))
    if (verbose) message(sprintf("bootEGA_gpu: %d / %d replicates", max(ids), iter))
  }
  # Result lists are built per chunk straight from the kernel arrays (one
  # matrix per replicate, shared dimnames); no p x p x iter copies.
  info <- do.call(cbind, lapply(parts, function(x) x$core$info))
  wc_all <- do.call(cbind, lapply(parts, function(x) x$core$wc))
  ndim <- unlist(lapply(parts, function(x) x$core$ndim))
  tefi <- unlist(lapply(parts, function(x) x$core$tefi))
  dn <- list(boot_names, boot_names)
  meth <- lapply(seq_len(iter), function(b) .network_methods(info[, b], ga, na.data))
  bootGraphs <- vector("list", iter); bootCorrs <- vector("list", iter)
  off <- 0L
  for (ci in seq_along(parts)) {
    nb <- dim(parts[[ci]]$core$net)[3]
    ids <- off + seq_len(nb)
    bootGraphs[ids] <- .Call(egk_split_slices, parts[[ci]]$core$net, dn, meth[ids])
    bootCorrs[ids] <- .Call(egk_split_slices, parts[[ci]]$R, dn, NULL)
    parts[[ci]]$core$net <- NULL; parts[[ci]]$R <- NULL
    off <- off + nb
  }
  # summary table, frequencies, boot.wc, boot.ndim and TEFI by EGAnet's own
  # code, from light per-replicate records
  light <- lapply(seq_len(iter), function(b) {
    wc <- wc_all[, b]
    names(wc) <- boot_names
    list(network = NULL, wc = wc, n.dim = ndim[b], correlation = NULL, TEFI = tefi[b])
  })
  results <- .ega_int("prepare_bootEGA_results")(light, iter)
  results["bootGraphs"] <- list(bootGraphs)
  results["bootCorrs"] <- list(bootCorrs)
  results[c("type", "iter", "EGA", "EGA.type")] <- list(type, iter, empirical_EGA, EGA.type)
  class(results) <- "bootEGA"
  results$stability <- do.call(
    what = EGAnet::dimensionStability,
    args = .ega_int("obtain_arguments")(
      EGAnet::dimensionStability,
      FUN.args = c(list(bootega.obj = results, IS.plot = FALSE), ellipse)
    )
  )
  results <- results[c(
    "summary.table", "frequency", "stability",
    "bootGraphs", "bootCorrs", "boot.wc", "boot.ndim", "TEFI",
    "EGA", "EGA.type", "type", "iter"
  )]
  class(results) <- "bootEGA"
  attr(results, "gpu") <- list(device = device, rng = rng,
                               cpu_fallback_correlations = sum(vapply(parts, function(x) {
                                 v <- x$fallback; if (is.null(v)) 0 else v
                               }, numeric(1))))
  if (typicalStructure) {
    results$typicalGraph <- do.call(
      what = .ega_int("estimate_typicalStructure"),
      args = c(list(data = data, results = results, verbose = verbose), ellipse)
    )
    if (plot.typicalStructure) {
      results$plot.typical.ega <- plot(results, ...)
      .ega_int("silent_plot")(results$plot.typical.ega)
    }
  }
  if (plot.itemStability) {
    .ega_int("silent_plot")(plot(results, ...))
  }
  results
}

# Default batch size: 1000 replicates, fewer when one batch would need more
# than getOption("EGA.optimization.memory") bytes of device memory. Per replicate:
# generated data and its products (~3 N p doubles), correlations (~4 p^2),
# the glasso scratch ((4 + 3 gammas) p^2 + 2 p doubles) and, for
# p > 64, the walktrap workspace.
.auto_chunk <- function(p, n_cases, device) {
  if (device != "cuda") return(1000L)
  per <- 8 * (3 * n_cases * p + 15 * p^2 + 4 * p) + 16 * p +
    if (p > .GPU_LOCAL_MAXP) .walktrap_ws_bytes(p) else 0
  budget <- getOption("EGA.optimization.memory", 2e9)
  as.integer(max(1, min(1000, floor(budget / per))))
}

# Bootstrap samples for replicates `ids`: a B x N x p device tensor (parametric)
# or an N x p x B array (resampling)
.generate_bootstrap <- function(data, type, ids, seeds, mv, n_cases, p, rng, device, dense_egnet = FALSE) {
  B <- length(ids)
  if (type == "parametric" && dense_egnet) {
    # EGAnet's own generator, replicate by replicate (N x p x B array)
    mvq <- .ega_int("MASS_mvrnorm_quick")
    X <- array(0, c(n_cases, p, B))
    for (b in seq_len(B)) X[, , b] <- mvq(seed = seeds[ids[b]], p = mv$p, np = mv$np, coV = mv$coV)
    attr(X, "egnet_dense") <- TRUE
    return(X)
  }
  if (type == "parametric") {
    N <- n_cases
    if (rng == "EGAnet") {
      zig <- .ega_int("rnorm_ziggurat")
      # column i: the N*p normals of replicate i, i.e. an N x p matrix filled by column
      Z <- vapply(ids, function(i) zig(mv$np, seeds[i]), numeric(mv$np))
      z <- torch::torch_tensor(Z, dtype = torch::torch_float64(), device = device)
      z <- z$t()$reshape(c(B, p, N))$transpose(2, 3)
    } else {
      z <- torch::torch_randn(c(B, N, p), dtype = torch::torch_float64(), device = device)
    }
    coV <- torch::torch_tensor(mv$coV, dtype = torch::torch_float64(), device = device)
    # MASS_mvrnorm_quick: t(tcrossprod(coV, Z)) = Z %*% t(coV); B x N x p tensor
    return(torch::torch_matmul(z, coV$t()))
  }
  X <- as.matrix(data)
  if (rng == "EGAnet") {
    sh <- .ega_int("shuffle_replace")
    idx <- vapply(ids, function(i) sh(x = seq_len(n_cases), seed = seeds[i]), integer(n_cases))
  } else {
    idx <- as.array(torch::torch_randint(1, n_cases + 1, size = c(n_cases, B), dtype = torch::torch_int64())$cpu())
    storage.mode(idx) <- "integer"
  }
  # replicate b is X[idx[, b], ] (materialised lazily, see .rs_sub)
  iv <- .int010(X)
  structure(list(X0 = X, idx = idx, int010 = iv$ok, Xi = iv$Xi, egnet_dense = dense_egnet),
            class = "egpu_resample")
}

# Are all non-missing values integers in 0..10? Then also the integer copy
# with missing values coded 99 (the polychoric kernels' input).
.int010 <- function(X) {
  ok <- is.numeric(X) && all(X[!is.na(X)] %in% 0:10)
  Xi <- NULL
  if (ok) { Xi <- X; Xi[is.na(Xi)] <- 99; storage.mode(Xi) <- "integer"; dimnames(Xi) <- NULL }
  list(ok = ok, Xi = Xi)
}

# rng = "bartlett": Pearson correlation matrices of parametric bootstrap
# samples drawn through the Wishart distribution of their scatter matrix
# (Bartlett decomposition), without generating the N x p samples. Replicate i
# uses R's Mersenne-Twister/Inversion generator seeded with seeds[i] (EGAnet's
# 64-bit replicate seed reduced modulo 2^31 - 1); R's RNG
# state is saved and restored (the Louvain stream is not touched).
# Returns a p x p x B array.
.bartlett_batch <- function(ids, seeds, mv, n_cases, p, device, forcePD = TRUE) {
  g <- globalenv()
  had <- exists(".Random.seed", envir = g, inherits = FALSE)
  old <- if (had) get(".Random.seed", envir = g, inherits = FALSE)
  on.exit(if (had) assign(".Random.seed", old, envir = g)
          else if (exists(".Random.seed", envir = g, inherits = FALSE)) rm(".Random.seed", envir = g))
  B <- length(ids)
  Fm <- mv$coV                                     # F %*% t(F) = Sigma (EGAnet's eigen factor)
  df <- (n_cases - 1) - (seq_len(p) - 1)           # chi-square degrees of freedom of A[i, i]
  low <- which(lower.tri(diag(p)))
  dg <- seq(1L, p * p, by = p + 1L)
  R <- array(0, c(p, p, B))
  A <- matrix(0, p, p)
  for (b in seq_len(B)) {
    set.seed(as.integer(seeds[ids[b]] %% 2147483647), kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
    A[low] <- stats::rnorm(length(low))
    A[dg] <- sqrt(stats::rchisq(p, df))
    M <- Fm %*% A
    S <- tcrossprod(M)
    d <- 1 / sqrt(S[dg])
    r <- S * tcrossprod(d)
    r[dg] <- 1
    R[, , b] <- r
  }
  if (forcePD) {
    pd <- .is_pd_batch(R, device)
    for (b in which(!pd)) {
      R[, , b] <- as.matrix(Matrix::nearPD(R[, , b], corr = TRUE, ensureSymmetry = TRUE, keepDiag = TRUE)$mat)
    }
  }
  attr(R, "cpu_fallback") <- 0L
  R
}
