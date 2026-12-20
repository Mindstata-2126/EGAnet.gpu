# Generates the reference fixtures used by tests/testthat from the reference
# implementations (EGAnet 2.4.1, glasso, igraph, mvtnorm, psych).
# Run from the package root:  Rscript tools/make_fixtures.R
# Test populations are synthetic (no data from any study): 12 five-point
# items generated from three factor models, stored as population
# correlation matrices + item thresholds.
suppressPackageStartupMessages({library(EGAnet); library(igraph); library(mvtnorm); library(glasso)})
stopifnot(packageVersion("EGAnet") >= "2.4.0")
out <- "tests/testthat/fixtures"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
NM <- paste0("Q", 1:12)
# population correlation of a factor model: loadings L (12 x k), factor correlation Phi
popR <- function(L, Phi, extra = NULL) {
  S <- L %*% Phi %*% t(L)
  if (!is.null(extra)) S <- S + extra
  diag(S) <- 1
  dimnames(S) <- list(NM, NM)
  S
}
simple <- function(k, load) { L <- matrix(0, 12, k); for (j in 1:12) L[j, (j - 1) %% k + 1] <- load[j]; L }
set.seed(20261120)
pops <- list(
  # four well separated factors, moderate loadings
  four = popR(simple(4, runif(12, .55, .75)), matrix(.3, 4, 4) + diag(.7, 4)),
  # two highly correlated factors: the Louvain unidimensionality check is
  # sometimes decisive here
  weak = popR(simple(2, runif(12, .45, .65)), matrix(c(1, .75, .75, 1), 2)),
  # three factors, two cross-loadings and one near-redundant item pair (UVA)
  cross = {
    L <- simple(3, runif(12, .5, .7)); L[2, 2] <- .3; L[6, 1] <- .25
    E <- matrix(0, 12, 12); E[1, 4] <- E[4, 1] <- .35
    popR(L, matrix(.35, 3, 3) + diag(.65, 3), E)
  }
)
stopifnot(all(vapply(pops, function(S) min(eigen(S, only.values = TRUE)$values) > 0, logical(1))))
# asymmetric thresholds, different per item
TH <- t(vapply(1:12, function(j) sort(qnorm(cumsum(prop.table(runif(5, .4, 1.6)))[1:4])), numeric(4)))
gen <- function(n, S) {
  repeat {
    Z <- MASS::mvrnorm(n, rep(0, 12), S)
    X <- sapply(1:12, function(j) findInterval(Z[, j], TH[j, ]) + 1L)
    colnames(X) <- NM
    if (all(apply(X, 2, function(v) length(unique(v))) == 5)) return(X)
  }
}
set.seed(20261119)
data <- lapply(pops, function(S) gen(300, S))
# variants: missing values, sparse categories (empty cells), 1-factor data
Xna <- data$four; Xna[sample(length(Xna), 60)] <- NA
Xsparse <- data$weak[1:80, ]
L <- rep(.7, 12); S1 <- tcrossprod(L); diag(S1) <- 1; dimnames(S1) <- list(NM, NM)
Xuni <- gen(300, S1)
data$na <- Xna; data$sparse <- Xsparse; data$uni <- Xuni
saveRDS(list(data = data, pops = pops, thresholds = TH), file.path(out, "data.rds"))

# 1. polychoric (EGAnet) incl. empty-cell options
poly <- lapply(data, polychoric.matrix)
poly$sparse_zero_half <- polychoric.matrix(Xsparse, empty.method = "zero", empty.value = "point_five")
poly$sparse_all_oneover <- polychoric.matrix(Xsparse, empty.method = "all", empty.value = "one_over")

# 2. high-precision polychoric reference: same likelihood, exact BVN (mvtnorm),
#    exact quantiles, tight optimiser
exact_poly <- function(x, y) {
  tab <- table(x, y); px <- cumsum(rowSums(tab)) / sum(tab); py <- cumsum(colSums(tab)) / sum(tab)
  tx <- c(-Inf, qnorm(px)); ty <- c(-Inf, qnorm(py)); tx[length(tx)] <- Inf; ty[length(ty)] <- Inf
  nll <- function(r) {
    C <- matrix(c(1, r, r, 1), 2); ll <- 0
    for (i in seq_len(nrow(tab))) for (j in seq_len(ncol(tab))) {
      pr <- pmvnorm(lower = c(tx[i], ty[j]), upper = c(tx[i + 1], ty[j + 1]), corr = C,
                    algorithm = Miwa(steps = 128))
      ll <- ll + tab[i, j] * log(max(pr, .Machine$double.xmin))
    }
    -ll
  }
  optimize(nll, c(-0.999, 0.999), tol = 1e-10)$minimum
}
pairs <- rbind(c(1, 2), c(1, 5), c(3, 4), c(5, 8), c(10, 11))
poly_exact <- t(apply(pairs, 1, function(ij) c(ij, exact_poly(data$four[, ij[1]], data$four[, ij[2]]))))

# 3. bivariate normal CDF grid (mvtnorm/Genz, exact to ~1e-15)
set.seed(7)
grid <- data.frame(h = c(runif(300, -4, 4), -Inf, 3, Inf, 1.2), k = c(runif(300, -4, 4), 0.3, -Inf, 0.5, Inf),
                   r = c(runif(300, -0.999, 0.999), 0.4, -0.3, 0.95, -0.95))
grid$p <- apply(grid, 1, function(v) pmvnorm(upper = v[1:2], corr = matrix(c(1, v[3], v[3], 1), 2),
                                            algorithm = TVPACK(abseps = 1e-16))[1])
grid$p1 <- pnorm(grid$h); grid$p2 <- pnorm(grid$k)

# 4. EBICglasso (glasso path), full results
gl <- lapply(poly[c("four", "weak", "cross", "uni")], function(S) {
  r <- EBICglasso.qgraph(S, n = 300, returnAllResults = TRUE)
  list(optnet = r$optnet, lambda = r$lambda, ebic = r$ebic, loglik = r$loglik,
       wi = r$results$wi)
})
gl_tight <- EBICglasso.qgraph(poly$four, n = 300, thr = 1e-10)
gl_pd <- EBICglasso.qgraph(poly$four, n = 300, penalize.diagonal = TRUE)

# 5. walktrap on random weighted networks (EGAnet::community.detection semantics)
set.seed(11)
nets <- lapply(1:300, function(i) {
  p <- sample(c(6, 12, 20), 1)
  A <- matrix(0, p, p)
  up <- upper.tri(A)
  A[up] <- runif(sum(up), 0.01, 0.6) * (runif(sum(up)) < runif(1, 0.15, 0.7))
  A <- A + t(A)
  A
})
wt <- lapply(nets, function(A) suppressWarnings(as.numeric(community.detection(A, algorithm = "walktrap"))))
wt_steps <- lapply(nets[1:50], function(A) suppressWarnings(as.numeric(community.detection(A, algorithm = "walktrap", steps = 7))))

# 6. EGA objects
# EGA's default unidimensionality check is a single Louvain run on the
# correlation matrix and depends on R's RNG state, so every call is seeded.
strip <- function(e) { e$plot.EGA <- NULL; e }
sEGA <- function(...) { set.seed(42); strip(EGA(...)) }
ega <- lapply(data[c("four", "weak", "cross", "na", "uni")], function(X) sEGA(X, plot.EGA = FALSE))
ega_uni <- list(
  LE = sEGA(Xuni, uni.method = "LE", plot.EGA = FALSE),
  expand = sEGA(Xuni, uni.method = "expand", plot.EGA = FALSE)
)
ega_corr <- sEGA(poly$weak, n = 300, plot.EGA = FALSE)

# 7. bootEGA (seeded; ncores = 1)
bslim <- function(b) list(boot.wc = b$boot.wc, boot.ndim = b$boot.ndim, TEFI = b$TEFI,
                          bootCorrs = b$bootCorrs[1:5], bootGraphs = b$bootGraphs[1:5],
                          summary.table = b$summary.table, frequency = b$frequency,
                          dimension.stability = b$stability$dimension.stability,
                          item.stability = b$stability$item.stability$item.stability,
                          bootstrap = b$stability$item.stability$membership$bootstrap)
boot <- list(
  parametric = bslim(bootEGA(data$four, iter = 100, type = "parametric", ncores = 1, seed = 1,
                             plot.itemStability = FALSE, verbose = FALSE)),
  resampling = bslim(bootEGA(data$four, iter = 100, type = "resampling", ncores = 1, seed = 2,
                             plot.itemStability = FALSE, verbose = FALSE)),
  struct = bslim(bootEGA(data$cross, iter = 60, ncores = 1, seed = 3, plot.itemStability = FALSE,
                         verbose = FALSE, structure = c(1, 1, 2, 2, 3, 2, 1, 3, 1, 4, 4, 4)))
)

# 8. UVA, TEFI, wTO
set.seed(42); uva <- UVA(data$cross, cut.off = 0.25)
uva_slim <- list(redundant = uva$redundant, keep_remove = uva$keep_remove,
                 wto = uva$wto$matrix, pairwise = uva$wto$pairwise)
wto_ref <- lapply(gl[1:3], function(g) wto(g$optnet))
tefi_ref <- lapply(ega[1:3], function(e) tefi(e)$VN.Entropy.Fit)

saveRDS(list(poly = poly, poly_exact = poly_exact, grid = grid), file.path(out, "poly.rds"))
saveRDS(list(gl = gl, gl_tight = gl_tight, gl_pd = gl_pd), file.path(out, "glasso.rds"))
saveRDS(list(nets = nets, wt = wt, wt_steps = wt_steps), file.path(out, "walktrap.rds"))
saveRDS(list(ega = ega, ega_uni = ega_uni, ega_corr = ega_corr), file.path(out, "ega.rds"))
saveRDS(boot, file.path(out, "boot.rds"))
saveRDS(list(uva = uva_slim, wto = wto_ref, tefi = tefi_ref), file.path(out, "uva.rds"))
writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt"))
cat("fixtures written\n")
