#' Exploratory Graph Analysis on the GPU (drop-in for \code{EGAnet::EGA})
#'
#' Same arguments, defaults and return value (class \code{"EGA"}) as
#' \code{\link[EGAnet]{EGA}} in \pkg{EGAnet} 2.4, so that \code{print},
#' \code{summary} and \code{plot} methods of \pkg{EGAnet} work unchanged.
#' Polychoric correlations, the EBIC-selected graphical lasso path and
#' Walktrap run on the selected device; other community algorithms
#' (Louvain consensus, Leiden, ...) and the Louvain unidimensionality check
#' run on the CPU through \pkg{igraph}/\pkg{EGAnet}.
#'
#' Configurations outside the accelerated chain (\code{model = "TMFG"},
#' \code{fast = TRUE}, \code{penalizeMatrix}, \code{refit = TRUE},
#' \code{model.selection = "JSD"}) are delegated to \code{EGAnet::EGA} with a
#' message.
#'
#' @param data,n,corr,na.data,model,algorithm,uni.method,plot.EGA,verbose,...
#'   As in \code{\link[EGAnet]{EGA}}. Additional arguments in \code{...} are
#'   passed on as in \pkg{EGAnet} (e.g. \code{gamma}, \code{lambda.min.ratio},
#'   \code{nlambda}, \code{steps}, \code{thr}, \code{maxit}); \code{thr}
#'   and \code{maxit} control the graphical lasso as described under
#'   \code{precision}.
#'   \code{polychoric.precise = TRUE} switches the polychoric correlations
#'   from EGAnet's approximations to a high-precision variant (angular quadrature,
#'   AS241 quantiles, \code{polychoric.tol}).
#' @param device \code{"cuda"} (default), \code{"cpu"} or \code{"auto"} (CPU, with the polychoric and EBICglasso tasks shared with the GPU when that pays off; identical results to \code{"cpu"}, see \code{\link{gpu_dispatch}}). No silent fallback:
#'   if CUDA is requested but unavailable an error is raised.
#' @param precision Stopping rule of the graphical lasso.
#'   \describe{
#'     \item{\code{"egnet"} (default)}{the published \pkg{glasso} rule that
#'       \pkg{EGAnet} uses (Friedman, Hastie and Tibshirani, 2008; argument
#'       \code{thr} of \code{glasso::glassopath}): sweeps of the block
#'       coordinate descent stop when the average absolute change of the
#'       covariance estimate is below \code{thr} times the average absolute
#'       off-diagonal element of the correlation matrix, \code{thr = 1e-4}
#'       unless given. Same stopping rule as \pkg{EGAnet}'s defaults, so
#'       networks agree with \pkg{EGAnet} to the size of that tolerance
#'       (not bitwise).}
#'     \item{\code{"converged"}}{the iteration is driven to the numerical
#'       solution of the graphical-lasso problem: stop when the largest
#'       absolute change of the covariance estimate over a sweep is below
#'       \code{thr} if given, otherwise
#'       \code{getOption("EGA.optimization.glasso.tol", 1e-13)}. Independent of the
#'       iteration path; typically 2--4 times slower.}
#'   }
#'   A user-supplied \code{thr} is used as given in both modes (looser or
#'   tighter than the default).
#' @param seed Optional seed for the R random number generator used by
#'   \pkg{igraph}'s Louvain algorithm; the user's RNG state is restored.
#' @return An object of class \code{"EGA"} identical in structure to the one
#'   returned by \code{EGAnet::EGA}.
#' @examples
#' \dontrun{
#' library(EGAnet)
#' ega <- EGA_gpu(wmt2[, 7:24], device = "cuda")
#' summary(ega)
#' }
#' @export
EGA_gpu <- function(
    data, n = NULL,
    corr = c("auto", "cor_auto", "cosine", "pearson", "spearman"),
    na.data = c("pairwise", "listwise"),
    model = c("BGGM", "glasso", "TMFG"),
    algorithm = c("leiden", "louvain", "walktrap"),
    uni.method = c("expand", "LE", "louvain"),
    plot.EGA = TRUE, verbose = FALSE, ...,
    device = getOption("EGA.optimization.device", "cuda"), seed = NULL,
    precision = c("egnet", "converged")
) {
  precision <- match.arg(precision)
  set_default <- .ega_int("set_default")
  corr <- set_default(corr, "auto", EGAnet::EGA)
  na.data <- set_default(na.data, "pairwise", EGAnet::auto.correlate)
  model <- set_default(model, "glasso", EGAnet::network.estimation)
  if (is.character(algorithm)) algorithm <- set_default(algorithm, "walktrap", EGAnet::community.detection)
  uni.method <- set_default(uni.method, "louvain", EGAnet::EGA)
  ellipse <- list(...)
  ga <- .glasso_args(ellipse)
  ga$precision <- precision
  why <- if (model != "glasso") paste0("model = \"", model, "\"") else .glasso_unsupported(ga)
  if (!is.null(why)) {
    message("EGA_gpu: ", why, " is not accelerated; calling EGAnet::EGA().")
    return(EGAnet::EGA(data = data, n = n, corr = corr, na.data = na.data, model = model,
                       algorithm = algorithm, uni.method = uni.method, plot.EGA = plot.EGA,
                       verbose = verbose, ...))
  }
  device <- .resolve_device(device)
  threads <- .cpu_threads(ellipse$ncores)
  if (!is.null(seed)) {
    old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
    on.exit(if (is.null(old)) rm(".Random.seed", envir = globalenv()) else assign(".Random.seed", old, envir = globalenv()), add = TRUE)
    set.seed(seed)
  }
  validate <- .ega_int("EGA_errors")
  data <- if ("seed" %in% names(formals(validate))) {
    validate(data, n, plot.EGA, verbose, seed = seed, ...)
  } else {
    validate(data, n, plot.EGA, verbose, ...)
  }
  data <- .ega_int("ensure_dimension_names")(data)
  prep <- .prepare_correlation(data, n, corr, na.data, device, threads, ellipse)
  R <- prep$R; n <- prep$n
  core <- .ega_batch(array(R, c(dim(R), 1)), n, algorithm, uni.method, ga, device, threads,
                     ellipse, ncores = 1L)
  .assemble_EGA(core, 1L, R, n, ga, na.data, uni.method, algorithm, ellipse,
                plot.EGA = plot.EGA, verbose = TRUE, ...)
}

# Correlation matrix and n for a data matrix or a correlation matrix input
.prepare_correlation <- function(data, n, corr, na.data, device, threads, ellipse) {
  if (.ega_int("is_symmetric")(data)) {
    if (is.null(n)) {
      stop("A symmetric matrix was provided in the 'data' argument but the sample size argument, 'n', was not set. Please input the sample size into the 'n' argument.", call. = FALSE)
    }
    return(list(R = as.matrix(data), n = n))
  }
  # A single correlation matrix is computed by EGAnet's own code: it costs
  # milliseconds and keeps the empirical matrix bit-identical to EGAnet, which
  # matters downstream (the parametric bootstrap factorises it with eigen(),
  # whose eigenvector signs react to last-digit differences).
  osc <- .ega_int("obtain_sample_correlations")
  out <- do.call(osc, c(list(data = data, n = n, corr = corr, na.data = na.data,
                             verbose = FALSE, needs_usable = FALSE),
                        ellipse[setdiff(names(ellipse), c("needs_usable", "polychoric.precise", "polychoric.tol"))]))
  R <- out$correlation_matrix
  if (isTRUE(ellipse$polychoric.precise) && corr == "auto") {
    X <- as.matrix(data)
    if (all(.categories(array(X, c(dim(X), 1))) <= 7)) {
      R <- .correlate_batch(array(X, c(dim(X), 1)), corr, device, na.data, threads, ellipse)[, , 1]
      dimnames(R) <- list(colnames(data), colnames(data))
    }
  }
  list(R = R, n = out$n)
}

# Build one EGAnet "EGA" object from replicate b of a batch result
.assemble_EGA <- function(core, b, R, n, ga, na.data, uni.method, algorithm, ellipse,
                          plot.EGA = FALSE, verbose = FALSE, ...) {
  nm <- colnames(R)
  p <- length(nm)
  net <- core$net[, , b]
  dimnames(net) <- list(nm, nm)
  attr(net, "methods") <- .network_methods(core$info[, b], ga, na.data)
  strength <- colSums(abs(net))
  if (verbose && all(strength == 0)) {
    warning("The network input is empty. All community memberships are missing.", call. = FALSE)
  } else if (verbose && any(strength == 0)) {
    warning("The network input contains unconnected nodes:\n",
            paste(nm[strength == 0], collapse = ", "), call. = FALSE)
  }
  wc <- core$wc[, b]
  names(wc) <- nm
  if (core$uni[b] && uni.method == "expand") {
    # EGAnet subsets the expanded membership, which drops class and attributes
    wc <- as.numeric(wc); names(wc) <- nm
  }
  alg_name <- .ega_int("obtain_algorithm_name")(algorithm)
  if (core$uni[b] && uni.method == "expand") {
    # no attributes
  } else if (core$uni[b]) {
    attr(wc, "methods") <- list(
      algorithm = if (uni.method == "le") "Leading Eigenvector" else "Louvain",
      objective_function = NULL
    )
  } else if (is.character(algorithm) && tolower(algorithm) == "louvain") {
    attr(wc, "methods") <- list(algorithm = "Louvain", order = "higher",
                                consensus.method = if (is.null(ellipse$consensus.method)) "most_common" else ellipse$consensus.method,
                                consensus.iter = if (is.null(ellipse$consensus.iter)) 1000 else ellipse$consensus.iter)
  } else {
    attr(wc, "methods") <- list(algorithm = alg_name, objective_function = NULL)
  }
  if (!(core$uni[b] && uni.method == "expand"))
    class(wc) <- if (!core$uni[b] && is.character(algorithm) && tolower(algorithm) == "louvain") "EGA.consensus" else "EGA.community"
  res <- list(network = net, wc = wc, n.dim = as.integer(core$ndim[b]), correlation = R, n = n)
  fdf <- .ega_int("fast.data.frame")
  dv <- fdf(c(names(wc), as.vector(wc)), nrow = length(wc), ncol = 2, colnames = c("items", "dimension"))
  res$dim.variables <- dv[order(dv$dimension), ]
  attr(res, "unidimensional") <- list(uni.method = uni.method, unidimensional = core$uni[b])
  if (uni.method == "louvain") {
    attr(res, "unidimensional")$consensus <- list(algorithm = "Louvain", objective_function = NULL)
  }
  class(res) <- "EGA"
  res$TEFI <- if (verbose) EGAnet::tefi(res)$VN.Entropy.Fit else core$tefi[b]
  if (plot.EGA && sum(res$network != 0)) {
    res$plot.EGA <- plot(res, ...)
    .ega_int("silent_plot")(res$plot.EGA)
  }
  res
}
