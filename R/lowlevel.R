#' Batched polychoric correlations
#'
#' Equivalent of \code{EGAnet::polychoric.matrix} for one data matrix or a
#' batch of data matrices (N x p x B array), computed on the selected device.
#' The default algorithm is a faithful port of EGAnet's C code (identical
#' results up to floating-point rounding); \code{precise = TRUE} uses the
#' angular-quadrature bivariate normal CDF and exact normal quantiles instead of
#' EGAnet's approximations.
#'
#' @param data Integer-valued matrix (categories 0..10) or N x p x B array.
#' @param na.data \code{"pairwise"} or \code{"listwise"} (single matrix only).
#' @param empty.method,empty.value As in \code{\link[EGAnet]{polychoric.matrix}}.
#' @param precise Use the high-precision variant.
#' @param tol Relative tolerance of Brent's method (EGAnet: \code{1e-5}).
#' @param device \code{"cuda"}, \code{"cpu"} or \code{"auto"} (CPU, with the polychoric and EBICglasso tasks shared with the GPU when that pays off; identical results to \code{"cpu"}, see \code{\link{gpu_dispatch}}).
#' @param ncores CPU threads for \code{device = "cpu"}.
#' @return p x p matrix, or p x p x B array.
#' @export
polychoric_gpu <- function(data, na.data = c("pairwise", "listwise"),
                           empty.method = c("none", "zero", "all"),
                           empty.value = c("none", "point_five", "one_over"),
                           precise = FALSE, tol = 1e-5,
                           device = getOption("EGA.optimization.device", "cuda"), ncores = 1L) {
  na.data <- match.arg(na.data)
  empty.method <- match.arg(empty.method)
  if (is.character(empty.value)) empty.value <- match.arg(empty.value)
  device <- .resolve_device(device)
  single <- length(dim(data)) == 2
  nm <- if (single) colnames(data) else dimnames(data)[[2]]
  X <- if (single) {
    m <- as.matrix(data)
    if (na.data == "listwise") m <- stats::na.omit(m)
    array(m, c(dim(m), 1))
  } else data
  em <- switch(empty.method, none = 0L, zero = 1L, all = 2L)
  ev <- if (empty.method == "none") 0 else if (is.character(empty.value)) {
    switch(empty.value, none = 0, point_five = 0.5, one_over = 2)
  } else empty.value
  X[is.na(X)] <- 99
  if (any(X != round(X)) || any(X < 0 | (X > 10 & X != 99))) {
    stop("polychoric_gpu() expects integer categories in 0..10", call. = FALSE)
  }
  R <- .k_polychoric(X, device = device, empty.method = em, empty.value = ev,
                     precise = precise, tol = tol, threads = ncores)
  if (single) {
    R <- R[, , 1]
    dimnames(R) <- list(nm, nm)
  } else if (!is.null(nm)) {
    dimnames(R) <- list(nm, nm, NULL)
  }
  R
}

#' Batched EBICglasso
#'
#' Equivalent of \code{EGAnet::EBICglasso.qgraph} (\code{fast = FALSE}) for one
#' correlation matrix or a p x p x B array of correlation matrices. The
#' graphical lasso path (Friedman, Hastie and Tibshirani, 2008) is computed by
#' the package's own block coordinate descent, with \pkg{glasso}'s stopping
#' rule by default (\code{precision}); the EBIC selection is EGAnet's.
#'
#' @param data Correlation matrix or p x p x B array.
#' @param n Sample size.
#' @param gamma,penalize.diagonal,nlambda,lambda.min.ratio,countDiagonal As in
#'   \code{\link[EGAnet]{EBICglasso.qgraph}}.
#' @param thr,maxit Convergence threshold and limit on full sweeps of the
#'   block coordinate descent; how \code{thr} is used depends on
#'   \code{precision}.
#' @param precision \code{"egnet"} (default): \pkg{glasso}'s published
#'   stopping rule as run by \pkg{EGAnet} -- stop when the average absolute
#'   change of the covariance estimate over a sweep is below \code{thr}
#'   times the average absolute off-diagonal element of \code{data}.
#'   \code{"converged"}: stop when the largest absolute change is below
#'   \code{thr} if it is supplied, otherwise
#'   \code{getOption("EGA.optimization.glasso.tol", 1e-13)}. See
#'   \code{\link{EGA_gpu}}.
#' @param backoff Apply EGAnet's gamma back-off (0.5, 0.25, 0) when a node is
#'   left unconnected, as \code{EGAnet::EGA} does.
#' @param device \code{"cuda"}, \code{"cpu"} or \code{"auto"} (CPU, with the polychoric and EBICglasso tasks shared with the GPU when that pays off; identical results to \code{"cpu"}, see \code{\link{gpu_dispatch}}).
#' @param ncores CPU threads for \code{device = "cpu"}.
#' @return For a matrix input, the network with EGAnet's \code{"methods"}
#'   attribute; for an array input, a list with \code{network} (array) and
#'   \code{info} (selected index, lambda, gamma and EBIC per replicate).
#' @export
EBICglasso_gpu <- function(data, n, gamma = 0.5, penalize.diagonal = FALSE, nlambda = 100,
                           lambda.min.ratio = 0.1, countDiagonal = FALSE, thr = 1e-4,
                           maxit = 1e4, backoff = FALSE,
                           device = getOption("EGA.optimization.device", "cuda"), ncores = 1L,
                           precision = c("egnet", "converged")) {
  precision <- match.arg(precision)
  thr_given <- !missing(thr)
  device <- .resolve_device(device)
  single <- length(dim(data)) == 2
  S <- if (single) array(as.matrix(data), c(dim(data), 1)) else data
  ga <- .glasso_args(list(gamma = gamma, penalize.diagonal = penalize.diagonal, nlambda = nlambda,
                          lambda.min.ratio = lambda.min.ratio, countDiagonal = countDiagonal,
                          thr = thr, maxit = maxit))
  ga$gamma_given <- !backoff
  ga$precision <- precision
  ga$thr_given <- thr_given
  res <- .ebicglasso_batch(S, n, ga, device, ncores, backoff = backoff)
  if (single) {
    net <- res$net[, , 1]
    dimnames(net) <- dimnames(data)
    attr(net, "methods") <- .network_methods(res$info[, 1], ga, "pairwise")[1:7]
    return(net)
  }
  list(network = res$net, info = res$info)
}

#' Batched Walktrap community detection
#'
#' Equivalent of \code{EGAnet::community.detection(network, algorithm =
#' "walktrap")}: \pkg{igraph}'s walktrap (weights = absolute edge weights),
#' maximum-modularity cut, unconnected and singleton nodes set to \code{NA},
#' labels in order of first appearance. The kernel is a line-by-line port of
#' igraph's implementation (neighbour lists, heap, summation order), so ties
#' between exactly equal weights are broken as in igraph.
#'
#' @param network p x p matrix or p x p x B array.
#' @param steps Random-walk length (igraph default 4).
#' @param device \code{"cuda"}, \code{"cpu"} or \code{"auto"} (CPU, with the polychoric and EBICglasso tasks shared with the GPU when that pays off; identical results to \code{"cpu"}, see \code{\link{gpu_dispatch}}).
#' @param ncores CPU threads for \code{device = "cpu"}.
#' @return Named membership vector, or p x B matrix.
#' @export
walktrap_gpu <- function(network, steps = 4, device = getOption("EGA.optimization.device", "cuda"),
                         ncores = 1L) {
  device <- .resolve_device(device)
  single <- length(dim(network)) == 2
  A <- if (single) array(as.matrix(network), c(dim(network), 1)) else network
  m <- .k_walktrap(A, steps = as.integer(steps), device = device, threads = ncores)$membership
  storage.mode(m) <- "double"
  m[m == 0] <- NA
  if (single) {
    m <- m[, 1]
    names(m) <- colnames(network)
  }
  m
}

#' @importFrom EGAnet itemStability
#' @export
EGAnet::itemStability

#' @importFrom EGAnet dimensionStability
#' @export
EGAnet::dimensionStability
