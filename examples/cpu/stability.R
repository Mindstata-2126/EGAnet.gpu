# Run from the repository root. No CUDA runtime is needed for this example.
suppressPackageStartupMessages(library(EGA.optimization))
X <- readRDS("tests/testthat/fixtures/data.rds")$data$four
B <- as.integer(Sys.getenv("EGA_REPS", "1000"))
stopifnot(B >= 20L)
set.seed(1)
reference <- EGAnet::bootEGA(X, iter=B, type="resampling", seed=1, ncores=1L,
                             plot.itemStability=FALSE, verbose=FALSE)
set.seed(1)
fit <- bootEGA_gpu(X, iter=B, type="resampling", seed=1, device="cpu",
                   ncores=16L, louvain.rng="caller", plot.itemStability=FALSE, verbose=FALSE)
canonical <- function(x) t(apply(x,1,function(r)match(r,unique(r))))
same <- rowSums(canonical(fit$boot.wc)!=canonical(reference$boot.wc))==0
print(table(fit$boot.ndim))
cat("Partitions matching EGAnet:",sum(same),"/",B,"\n")
cat("Matching dimension counts:",sum(fit$boot.ndim==reference$boot.ndim),"/",B,"\n")
if (!all(same)) message("Inspect mismatches before using the accelerated fit.")
