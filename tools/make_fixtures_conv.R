# Converged references for the tests: the same EGAnet 2.4.1 calls as in
# tools/make_fixtures.R, with glasso run to convergence (thr = 1e-14).
# The package's graphical lasso converges to the solution of the optimisation
# problem, while glasso's default threshold (1e-4) stops about 1e-5 away from
# it; numerical results are compared with these references, partitions and
# selections with both. Run from the package root after make_fixtures.R:
#   Rscript tools/make_fixtures_conv.R
suppressPackageStartupMessages({library(EGAnet); library(glasso)})
out <- "tests/testthat/fixtures"
D <- readRDS(file.path(out, "data.rds"))$data
poly <- readRDS(file.path(out, "poly.rds"))$poly
TT <- 1e-14
# EGA(), bootEGA(), UVA() and network.estimation() do not pass a 'thr'
# argument on to glasso, so the default of glasso's own functions is changed.
for (fn in c("glassopath", "glasso")) {
  f <- getExportedValue("glasso", fn); formals(f)$thr <- TT
  utils::assignInNamespace(fn, f, "glasso")
}
gl <- lapply(poly[c("four", "weak", "cross", "uni")], function(S) {
  r <- EBICglasso.qgraph(S, n = 300, returnAllResults = TRUE)
  list(optnet = r$optnet, lambda = r$lambda, ebic = r$ebic, loglik = r$loglik, wi = r$results$wi)
})
gl_pd <- EBICglasso.qgraph(poly$four, n = 300, penalize.diagonal = TRUE)
strip <- function(e) { e$plot.EGA <- NULL; e }
sEGA <- function(...) { set.seed(42); strip(EGA(...)) }
ega <- lapply(D[c("four", "weak", "cross", "na", "uni")], function(X) sEGA(X, plot.EGA = FALSE))
ega_uni <- list(
  LE = sEGA(D$uni, uni.method = "LE", plot.EGA = FALSE),
  expand = sEGA(D$uni, uni.method = "expand", plot.EGA = FALSE)
)
ega_corr <- sEGA(poly$weak, n = 300, plot.EGA = FALSE)
bslim <- function(b) list(boot.wc = b$boot.wc, boot.ndim = b$boot.ndim, TEFI = b$TEFI,
                          bootGraphs = b$bootGraphs[1:5])
boot <- list(
  parametric = bslim(bootEGA(D$four, iter = 100, type = "parametric", ncores = 1, seed = 1,
                             plot.itemStability = FALSE, verbose = FALSE)),
  resampling = bslim(bootEGA(D$four, iter = 100, type = "resampling", ncores = 1, seed = 2,
                             plot.itemStability = FALSE, verbose = FALSE)),
  struct = bslim(bootEGA(D$cross, iter = 60, ncores = 1, seed = 3, plot.itemStability = FALSE,
                         verbose = FALSE, structure = c(1, 1, 2, 2, 3, 2, 1, 3, 1, 4, 4, 4)))
)
set.seed(42); uva <- UVA(D$cross, cut.off = 0.25)
uva_slim <- list(redundant = uva$redundant, keep_remove = uva$keep_remove,
                 wto = uva$wto$matrix, pairwise = uva$wto$pairwise)
saveRDS(list(gl = gl, gl_pd = gl_pd, ega = ega, ega_uni = ega_uni, ega_corr = ega_corr,
             boot = boot, uva = uva_slim), file.path(out, "conv.rds"))
cat("converged fixtures written\n")
