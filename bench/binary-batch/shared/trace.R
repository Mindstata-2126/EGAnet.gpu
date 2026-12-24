# Run from the repository root with EGA.optimization installed.
suppressPackageStartupMessages({library(EGAnet);library(EGA.optimization)})
stopifnot(isTRUE(gpu_info()$kernels))
source("adapter.R")
sim_data <- function(p, N, seed = 1000L * p + N, cats = 5L) {
  set.seed(seed)
  k <- 3L
  L <- matrix(0, p, k)
  for (j in seq_len(p)) L[j, ((j - 1L) %% k) + 1L] <- stats::runif(1, 0.5, 0.75)
  Phi <- matrix(0.3, k, k); diag(Phi) <- 1
  S <- L %*% Phi %*% t(L); diag(S) <- 1
  Z <- matrix(stats::rnorm(N * p), N, p) %*% chol(S)
  th <- stats::qnorm(seq_len(cats - 1L) / cats)
  Z <- apply(Z, 2, function(z) findInterval(z, th) + 1L)
  colnames(Z) <- sprintf("V%03d", seq_len(p))
  Z
}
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
args=commandArgs(TRUE)
n=as.integer(args[1]);p=as.integer(args[2]);B=as.integer(args[3]);method=args[4]
X=sim_data(p,n,cats=2L)
eng=c("EGAnet-1","CPU-16","CUDA","C16")
runs=setNames(lapply(eng,function(e){
  select_engine(e)
  b=measure(e,"resampling",1000L)
  if(e=="C16")stopifnot(tracker$count==1000)
  b
}),eng)
ref=runs[[1]]
for(e in eng){
 b=runs[[e]]
 bad=which(rowSums(canonical(ref$boot.wc)!=canonical(b$boot.wc))>0)
 cat(e,"different partitions",bad,"dimension differences",sum(ref$boot.ndim!=b$boot.ndim),"\n")
 if(length(bad)){
  print(canonical(ref$boot.wc)[bad,]);print(canonical(b$boot.wc)[bad,])
 }
}
cat("accelerated CPU vs C16",identical(canonical(runs[[2]]$boot.wc),canonical(runs[[4]]$boot.wc)),"\n")
print(names(ref))
for(e in eng){
 b=runs[[e]]
 for(field in c("bootCorrs","bootGraphs")){
  x=ref[[field]];y=b[[field]]
  if(is.list(x))x=simplify2array(x)
  if(is.list(y))y=simplify2array(y)
  cat(e,field,dim(x),dim(y),"max",max(abs(x-y),na.rm=TRUE),"\n")
 }
}
