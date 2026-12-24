# Run from the repository root with EGA.optimization installed.
suppressPackageStartupMessages({library(EGAnet);library(EGA.optimization)})
stopifnot(isTRUE(gpu_info()$kernels))
X <- readRDS("tests/testthat/fixtures/data.rds")$data$four
stopifnot(identical(dim(X),c(300L,12L)))
out <- commandArgs(trailingOnly=TRUE)[1]
if (is.na(out)) out <- tempfile("ega-bench-")
dir.create(out,recursive=TRUE,showWarnings=FALSE)
cat("Output:",out,"\n")
file <- file.path(out,"timings.csv")
stopifnot(!file.exists(file))
methods <- c("EGAnet-1","EGAnet-16","CUDA","CPU-16")
measure <- function(engine,method,n) {
  args <- list(data=X, iter=n, type=method, seed=1, verbose=FALSE,plot.itemStability=FALSE)
  set.seed(1)
  if (startsWith(engine,"EGAnet")) {
    args$ncores <- if (engine=="EGAnet-1") 1L else 16L
    do.call(EGAnet::bootEGA,args)
  } else {
    args$device <- if (engine=="CUDA") "cuda" else "cpu"
    args$ncores <- 16L
    args$louvain.rng <- "caller"
    do.call(EGA.optimization::bootEGA_gpu,args)
  }
}
canonical <- function(m) t(apply(m,1,function(row) match(row,unique(row))))
elapsed <- function(expr) {
  invisible(gc())
  start <- EGA.optimization:::.st_now()
  force(expr)
  delta <- EGA.optimization:::.st_now()-start
  stopifnot(delta>0)
  delta
}
for (method in c("parametric","resampling")) {
  ref <- NULL
  for (round in 1:3) {
    for (engine in if (round==2L) rev(methods) else methods) {
      warm <- if (round==1L) elapsed(invisible(measure(engine,method,20L))) else NA_real_
      sec <- elapsed(b <- measure(engine,method,1000L))
      if(is.null(ref)) ref <- b
      stopifnot(nrow(b$boot.wc)==1000,ncol(b$boot.wc)==12)
      same <- sum(rowSums(canonical(ref$boot.wc)!=canonical(b$boot.wc))==0)
      nmatch <- sum(rowSums(is.na(b$boot.wc)!=is.na(ref$boot.wc))==0)
      delta <- max(abs(ref$stability$item.stability$item.stability$empirical.dimensions - b$stability$item.stability$item.stability$empirical.dimensions))
      stopifnot(is.finite(delta))
      r <- data.frame(reference=as.character(packageVersion("EGAnet")),type=method,engine,round,seconds=sec,warmup=warm,partitions_equal=same,missing_masks_equal=nmatch,max_stability_delta=delta)
      print(r)
      write.table(r,file,sep=",",row.names=FALSE,col.names=!file.exists(file),append=file.exists(file))
    }
  }
}
tm <- read.csv(file)
summary <- aggregate(seconds ~ type+engine,tm,median)
print(summary)
write.csv(summary,file.path(out,"medians.csv"),row.names=FALSE)
