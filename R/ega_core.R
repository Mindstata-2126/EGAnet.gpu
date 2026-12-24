# Batched EGA core: correlations -> EBICglasso -> communities -> uni check -> TEFI

# EBICglasso.qgraph arguments recognised by the GPU path, with EGAnet defaults
.glasso_defaults <- list(
  gamma = 0.5, penalize.diagonal = FALSE, nlambda = 100, lambda.min.ratio = 0.1,
  fast = FALSE, penalizeMatrix = NULL, countDiagonal = FALSE, refit = FALSE,
  model.selection = "EBIC", thr = 1e-4, maxit = 1e4
)

.glasso_args <- function(ellipse) {
  a <- .glasso_defaults
  for (nm in names(a)) if (!is.null(ellipse[[nm]])) a[[nm]] <- ellipse[[nm]]
  a$gamma_given <- !is.null(ellipse$gamma)
  a$thr_given <- !is.null(ellipse$thr)
  a$precision <- "egnet"
  a
}

# Reasons why a configuration cannot use the GPU glasso path (NULL if it can)
.glasso_unsupported <- function(ga) {
  if (isTRUE(ga$fast)) return("fast = TRUE (glassoFast)")
  if (!is.null(ga$penalizeMatrix)) return("penalizeMatrix")
  if (isTRUE(ga$refit)) return("refit = TRUE")
  if (!identical(tolower(ga$model.selection[1]), "ebic")) return("model.selection = \"JSD\"")
  NULL
}

# EGAnet's lambda sequence, one column per replicate
.lambda_matrix <- function(S, nlambda, lambda.min.ratio) {
  B <- dim(S)[3]; p <- dim(S)[1]
  # max(abs(S[, , b] - diag(p))) computed in C (exact: one subtraction, abs, max)
  lmax <- .Call(egk_cpu_lambda_max, .dbl(S), as.integer(p), as.integer(B))
  vapply(seq_len(B), function(b) {
    lambda.max <- lmax[b]
    if (is.na(lambda.max)) lambda.max <- max(abs(S[, , b] - diag(p)))
    lambda.min <- lambda.min.ratio * lambda.max
    exp(seq.int(log(lambda.min), log(lambda.max), length.out = nlambda))
  }, numeric(nlambda))
}

# EBICglasso for a batch; returns list(net = p x p x B, info = 4 x B)
.ebicglasso_batch <- function(S, n, ga, device, threads, backoff = TRUE) {
  nl <- ga$nlambda
  lam <- .lambda_matrix(S, nl, ga$lambda.min.ratio)
  if (!is.matrix(lam)) lam <- matrix(lam, nrow = nl)
  gammas <- if (backoff && !ga$gamma_given) {
    g <- 0.5; out <- g
    while (g > 0) { g <- g - 0.25; out <- c(out, g) }
    out
  } else ga$gamma
  .k_ebicglasso(S, n, lam, thr = ga$thr, maxit = ga$maxit,
                penalize.diagonal = ga$penalize.diagonal, countDiagonal = ga$countDiagonal,
                gammas = gammas, device = device, threads = threads,
                precision = ga$precision, thr_given = isTRUE(ga$thr_given))
}

# Network "methods" attribute exactly as EGAnet sets it
.network_methods <- function(info_b, ga, na.data) {
  info_b <- unname(info_b)
  list(
    corr = "auto", model.selection = "ebic", lambda = info_b[2], gamma = info_b[3],
    lambda.min.ratio = ga$lambda.min.ratio, nlambda = ga$nlambda, criterion = info_b[4],
    model = "glasso", na.data = na.data
  )
}

# Fast single-shot Louvain on |R| (EGAnet::community.detection(R, "louvain")),
# reusing one complete graph and swapping its edge weights. The edge weights
# of all replicates are gathered at once, and igraph's multilevel routine is
# called through its internal wrapper (what cluster_louvain() calls, without
# the per-call argument processing) when that wrapper exists: same C routine,
# same weights, same RNG draws, identical memberships.
.louvain_uni <- function(R, resolution = 1) {
  p <- dim(R)[1]; B <- dim(R)[3]
  g <- EGAnet::convert2igraph(matrix(1, p, p))
  el <- igraph::as_edgelist(g, names = FALSE)
  lin <- el[, 1] + (el[, 2] - 1) * p
  Wm <- matrix(abs(R)[as.vector(outer(lin, (seq_len(B) - 1) * p * p, "+"))], ncol = B)
  impl <- get0("community_multilevel_impl", envir = asNamespace("igraph"), inherits = FALSE)
  if (!is.function(impl) || !identical(names(formals(impl)), c("graph", "weights", "resolution"))) impl <- NULL
  resolution <- as.numeric(resolution)
  out <- matrix(NA_real_, p, B)
  for (b in seq_len(B)) {
    w <- Wm[, b]
    if (any(w == 0) || anyNA(w)) {
      m <- suppressWarnings(as.numeric(EGAnet::community.detection(R[, , b], algorithm = "louvain")))
    } else {
      m <- if (is.null(impl)) igraph::cluster_louvain(g, weights = w, resolution = resolution)$membership
           else impl(graph = g, weights = w, resolution = resolution)$membership + 1
      tb <- tabulate(m)
      m[m %in% which(tb == 1)] <- NA
      # = as.numeric(factor(m, unique(m))): labels by first appearance, NA kept
      m <- as.numeric(match(m, unique(m[!is.na(m)])))
    }
    out[, b] <- m
  }
  out
}

.unique_length <- function(x) length(unique(x)) - anyNA(x)

# Community detection for a batch of networks
.communities_batch <- function(net, R, algorithm, device, threads, ellipse, ncores) {
  p <- dim(net)[1]; B <- dim(net)[3]
  if (is.character(algorithm) && tolower(algorithm) == "walktrap") {
    steps <- if (!is.null(ellipse$steps)) ellipse$steps else 4L
    wt <- .k_walktrap(net, steps = steps, device = device, threads = threads)
    m <- wt$membership
    storage.mode(m) <- "double"
    m[m == 0] <- NA
    return(m)
  }
  one <- function(b) {
    if (is.character(algorithm) && tolower(algorithm) == "louvain") {
      e <- ellipse
      if (is.null(e$consensus.method)) e$consensus.method <- "most_common"
      if (is.null(e$consensus.iter)) e$consensus.iter <- 1000
      as.numeric(suppressWarnings(do.call(EGAnet::community.consensus, c(
        list(network = net[, , b], correlation.matrix = R[, , b], membership.only = TRUE),
        e[intersect(names(e), setdiff(names(formals(EGAnet::community.consensus)),
                                       c("network", "correlation.matrix", "membership.only")))]
      ))))
    } else {
      as.numeric(suppressWarnings(do.call(EGAnet::community.detection, c(
        list(network = net[, , b], algorithm = algorithm, membership.only = TRUE),
        ellipse[setdiff(names(ellipse), c("network", "algorithm", "membership.only", "needs_usable"))]
      ))))
    }
  }
  res <- if (ncores > 1 && .Platform$OS.type != "windows") {
    parallel::mclapply(seq_len(B), one, mc.cores = ncores)
  } else lapply(seq_len(B), one)
  matrix(unlist(res), nrow = p)
}

# Unidimensionality check (EGAnet::community.unidimensional) for a batch.
# Returns a p x B membership matrix (rows of NA where not computed).
.unidimensional_batch <- function(R, n, uni.method, ga, net_info, device, threads, ellipse) {
  p <- dim(R)[1]; B <- dim(R)[3]
  if (uni.method == "louvain") {
    if (any(c("order", "consensus.method", "consensus.iter") %in% names(ellipse))) {
      out <- matrix(NA_real_, p, B)
      for (b in seq_len(B)) {
        e <- ellipse[intersect(names(ellipse), names(formals(EGAnet::community.consensus)))]
        e[c("network", "consensus.method", "membership.only")] <- list(R[, , b], "most_common", TRUE)
        out[, b] <- as.numeric(suppressWarnings(do.call(EGAnet::community.consensus, e)))
      }
      return(out)
    }
    return(.louvain_uni(R, resolution = if (!is.null(ellipse$resolution)) ellipse$resolution else 1))
  }
  if (uni.method == "le") {
    out <- matrix(NA_real_, p, B)
    for (b in seq_len(B)) {
      out[, b] <- as.numeric(suppressWarnings(EGAnet::community.detection(R[, , b], algorithm = "leading_eigen")))
    }
    return(out)
  }
  # "expand": add four orthogonal variables (r = .50 among them), estimate the
  # network with EBICglasso.qgraph (gamma of the multidimensional solution, no
  # back-off) and run walktrap; keep the original variables.
  q <- p + 4
  E <- array(0, c(q, q, B))
  orth <- matrix(0.5, 4, 4); diag(orth) <- 1
  E[seq_len(p), seq_len(p), ] <- R
  E[(p + 1):q, (p + 1):q, ] <- orth
  out <- matrix(NA_real_, p, B)
  for (g in unique(net_info["gamma", ])) {
    sel <- which(net_info["gamma", ] == g)
    gg <- ga; gg$gamma <- g; gg$gamma_given <- TRUE
    eg <- .ebicglasso_batch(E[, , sel, drop = FALSE], n, gg, device, threads, backoff = FALSE)
    m <- .communities_batch(eg$net, E[, , sel, drop = FALSE], "walktrap", device, threads, ellipse, 1L)
    out[, sel] <- m[seq_len(p), , drop = FALSE]
  }
  out
}

# EBICglasso (+ walktrap) of a batch started in a background C thread
# (CPU device): returns a function that waits and gives list(gl, wc).
.glwt_async <- function(S, n, ga, threads, walk, steps) {
  nl <- ga$nlambda
  lam <- .lambda_matrix(S, nl, ga$lambda.min.ratio)
  if (!is.matrix(lam)) lam <- matrix(lam, nrow = nl)
  gammas <- if (!ga$gamma_given) {
    g <- 0.5; out <- g
    while (g > 0) { g <- g - 0.25; out <- c(out, g) }
    out
  } else ga$gamma
  if (length(gammas) > 8L) stop("at most 8 gamma values are supported", call. = FALSE)
  tr <- .glasso_rule(ga$precision, ga$thr, isTRUE(ga$thr_given))
  d <- dim(S)
  job <- .Call(egk_cpu_glwt_start, d[3], d[1], .dbl(S), as.double(n), .dbl(lam), nl, tr[["tol"]],
               as.integer(tr[["rule"]]), as.integer(ga$maxit), as.integer(ga$penalize.diagonal),
               as.integer(ga$countDiagonal), as.double(gammas), as.integer(threads),
               if (walk) as.integer(steps) else NA_integer_)
  function() {
    r <- .Call(egk_cpu_glwt_wait, job)
    info <- r[[4]]
    dimnames(info) <- list(c("opt", "lambda", "gamma", "criterion"), NULL)
    gl <- list(net = r[[3]], info = info, lik = r[[1]], E = r[[2]])
    wc <- NULL
    if (walk) {
      wc <- matrix(r[[5]], nrow = d[1])
      storage.mode(wc) <- "double"
      wc[wc == 0] <- NA
    }
    list(gl = gl, wc = wc)
  }
}

# Full EGA for a batch of correlation matrices.
# On the CPU with the Louvain unidimensionality check, the graphical lasso and
# walktrap of the batch run in a background thread while the R main thread
# runs Louvain (igraph, R's RNG, same order of draws): identical results.
.ega_batch <- function(R, n, algorithm, uni.method, ga, device, threads, ellipse, ncores = 1L) {
  p <- dim(R)[1]; B <- dim(R)[3]
  # (only with walktrap: other community algorithms draw from R's RNG before
  # the unidimensionality check and must keep that order)
  walk <- is.character(algorithm) && tolower(algorithm) == "walktrap"
  # (a background thread pays off only for batches; a single EGA runs inline)
  # (with device = "auto" and a CPU + GPU glasso split the batch runs in the
  # main thread instead: the split already uses every CPU thread)
  if (device == "cpu" && walk && uni.method == "louvain" && B >= 16L &&
      isTRUE(getOption("EGA.optimization.overlap", TRUE)) && .het_plan("glasso", B, p)$mode == 0L) {
    wait <- .glwt_async(R, n, ga, threads, TRUE, if (!is.null(ellipse$steps)) ellipse$steps else 4L)
    uni <- .unidimensional_batch(R, n, uni.method, ga, NULL, device, threads, ellipse)
    res <- wait()
    gl <- res$gl
    wc <- res$wc
  } else {
    gl <- .ebicglasso_batch(R, n, ga, device, threads, backoff = TRUE)
    wc <- .communities_batch(gl$net, R, algorithm, device, threads, ellipse, ncores)
    uni <- .unidimensional_batch(R, n, uni.method, ga, gl$info, device, threads, ellipse)
  }
  is_uni <- apply(uni, 2, .unique_length) == 1
  wc[, is_uni] <- uni[, is_uni]
  ndim <- apply(wc, 2, .unique_length)
  ndim[is_uni] <- 1
  tefi <- .k_tefi(R, wc)
  list(net = gl$net, info = gl$info, wc = wc, ndim = ndim, uni = is_uni, uni_wc = uni, tefi = tefi)
}
