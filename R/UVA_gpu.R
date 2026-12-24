#' Weighted topological overlap on the device
#'
#' Batched version of \code{EGAnet::wto} (signed, zero diagonal) computed with
#' \pkg{torch}.
#'
#' @param network A p x p matrix or a p x p x B array of networks.
#' @param signed,diagonal.zero As in \code{\link[EGAnet]{wto}}.
#' @param device \code{"cuda"} or \code{"cpu"} (torch device).
#' @return Matrix or array of the same shape with wTO values.
#' @export
wto_gpu <- function(network, signed = TRUE, diagonal.zero = TRUE,
                    device = getOption("EGA.optimization.device", "cuda")) {
  device <- match.arg(device, c("cuda", "cpu"))
  .load_torch()
  if (device == "cuda" && !isTRUE(torch::cuda_is_available())) {
    stop("device = \"cuda\" requested but torch does not see a CUDA device", call. = FALSE)
  }
  single <- length(dim(network)) == 2
  dn <- dimnames(network)
  A <- if (single) array(as.matrix(network), c(dim(network), 1)) else network
  t <- torch::torch_tensor(aperm(A, c(3, 1, 2)), dtype = torch::torch_float64(), device = device)
  a <- torch::torch_abs(t)
  if (!signed) t <- a
  s <- a$sum(dim = 2)                       # column strengths, B x p
  mn <- torch::torch_minimum(s$unsqueeze(3), s$unsqueeze(2))
  omega <- (torch::torch_matmul(t$transpose(2, 3), t) + t) / (mn + 1 - a)
  out <- aperm(as.array(omega$cpu()), c(2, 3, 1))
  if (diagonal.zero) for (i in seq_len(dim(out)[1])) out[i, i, ] <- 0
  if (single) {
    out <- out[, , 1]
    dimnames(out) <- dn
  }
  out
}

#' Unique Variable Analysis on the GPU (drop-in for \code{EGAnet::UVA})
#'
#' Same arguments, defaults and return value (class \code{"UVA"}) as
#' \code{\link[EGAnet]{UVA}} (method \code{"MBR"}). The network is estimated
#' with \code{\link{EGA_gpu}} and the weighted topological overlap with
#' \code{\link{wto_gpu}}; redundancy grouping and reduction use
#' \pkg{EGAnet}'s own routines. Legacy UVA (\code{uva.method = "EJP"},
#' \code{auto = FALSE}, \code{type} in \code{...}) is delegated to
#' \code{EGAnet::UVA}.
#'
#' @param data,network,n,key,uva.method,cut.off,reduce,reduce.method,auto,verbose,...
#'   As in \code{\link[EGAnet]{UVA}}.
#' @param device \code{"cuda"} (default), \code{"cpu"} or \code{"auto"} (CPU, with the polychoric and EBICglasso tasks shared with the GPU when that pays off; identical results to \code{"cpu"}, see \code{\link{gpu_dispatch}}).
#' @param precision \code{"egnet"} (default) or \code{"converged"}: stopping
#'   rule of the graphical lasso, see \code{\link{EGA_gpu}}.
#' @return An object of class \code{"UVA"}.
#' @export
UVA_gpu <- function(
    data = NULL, network = NULL, n = NULL, key = NULL,
    uva.method = c("MBR", "EJP"),
    cut.off = 0.25, reduce = TRUE,
    reduce.method = c("latent", "mean", "remove", "sum"),
    auto = TRUE, verbose = FALSE, ...,
    device = getOption("EGA.optimization.device", "cuda"),
    precision = c("egnet", "converged")
) {
  precision <- match.arg(precision)
  set_default <- .ega_int("set_default")
  data <- .ega_int("UVA_errors")(data, network, n, cut.off, reduce, auto, verbose)
  uva.method <- set_default(uva.method, "MBR", EGAnet::UVA)
  ellipse <- list(...)
  if (uva.method == "ejp" || !auto ||
      "type" %in% names(ellipse) && ellipse$type %in% c("adapt", "alpha", "threshold")) {
    message("UVA_gpu: legacy UVA is not accelerated; calling EGAnet::UVA().")
    return(EGAnet::UVA(data = data, network = network, n = n, key = key, uva.method = uva.method,
                       cut.off = cut.off, reduce = reduce, reduce.method = reduce.method,
                       auto = auto, verbose = verbose, ...))
  }
  reduce.method <- set_default(reduce.method, "remove", EGAnet::UVA)
  device <- .resolve_device(device)
  ega_output <- EGA_gpu(data, n = n, plot.EGA = FALSE, verbose = verbose, ..., device = device,
                        precision = precision)
  if (!is.null(data) && is.null(network)) network <- ega_output$network
  key <- if (is.null(key)) dimnames(network)[[2]] else key
  # option EGA.optimization.continuous = "egnet": EGAnet's own wto() (no torch)
  wto_output <- abs(if (.egnet_dense(device)) EGAnet::wto(network) else wto_gpu(as.matrix(network), device = device))
  descriptives <- .ega_int("wto_descriptives")(wto_output)
  wto_indices <- descriptives$pairwise[descriptives$pairwise$wto >= cut.off, , drop = FALSE]
  descriptives$pairwise$node_i <- key[descriptives$pairwise$node_i]
  descriptives$pairwise$node_j <- key[descriptives$pairwise$node_j]
  wto_list <- list(matrix = wto_output, pairwise = descriptives$pairwise,
                   descriptives = descriptives$basic, cut_off = cut.off)
  if (dim(wto_indices)[1] == 0) {
    results <- list(redundant = NULL, network = network, wto = wto_list)
  } else {
    redundant_variables <- .ega_int("get_redundancy_list")(wto_output, as.matrix(wto_indices))
    cvapply <- .ega_int("cvapply")
    if (!reduce) {
      redundant_variables <- lapply(redundant_variables, function(x) key[x])
      names(redundant_variables) <- cvapply(names(redundant_variables), function(x) key[as.numeric(x)])
      results <- list(redundant = redundant_variables, network = network, wto = wto_list)
    } else {
      if (reduce.method != "remove" && is.null(data)) {
        stop(paste0("Raw data are necessary to perform reduction using reduce.method = \"",
                    reduce.method, "\""), call. = FALSE)
      }
      reduce_FUN <- .ega_int(paste0("reduce_", reduce.method))
      reduced_results <- reduce_FUN(
        data = data, wto_output = wto_output, redundant_variables = redundant_variables,
        correlation_matrix = ega_output$correlation, ellipse = ellipse
      )
      if (reduce.method == "remove") {
        remove <- reduced_results$remove
        if (!is.null(data)) {
          data <- if (.ega_int("is_symmetric")(data)) data[-remove, -remove] else data[, -remove]
        } else if (!is.null(network)) {
          data <- network[-remove, -remove]
        }
      } else {
        data <- reduced_results
      }
      redundant_variables <- lapply(redundant_variables, function(x) key[x])
      names(redundant_variables) <- cvapply(names(redundant_variables), function(x) key[as.numeric(x)])
      results <- list(reduced_data = data, redundant = redundant_variables,
                      network = network, wto = wto_list)
      if (reduce.method == "remove") {
        results$keep_remove <- list(keep = key[reduced_results$keep], remove = key[reduced_results$remove])
      }
    }
  }
  attr(results, "methods") <- list(uva.method = uva.method, cut.off = cut.off, reduce = reduce)
  class(results) <- "UVA"
  results
}
