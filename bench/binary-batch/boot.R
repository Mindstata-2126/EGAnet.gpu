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
X=if(p==12)readRDS("data.rds")$data$four else sim_data(p,n)
eng=c("EGAnet-1","EGAnet-16","CPU-16","CUDA","C16")
ref=NULL
for(e in eng){select_engine(e);invisible(measure(e,method,20L))}
for(i in 1:3){
 for(e in if(i==2)rev(eng) else eng){
  select_engine(e)
  sec=elapsed(b<-measure(e,method,B))
  if(e=="C16")stopifnot(tracker$count==B)
  if(e=="CUDA")stopifnot(attr(b,"gpu")$device=="cuda",length(attr(b,"gpu")$device)==1)
  if(is.null(ref))ref=b
  stab=function(z)z$stability$item.stability$item.stability$empirical.dimensions
  same=sum(rowSums(canonical(ref$boot.wc)!=canonical(b$boot.wc))==0)
  cat(n,p,B,method,i,e,sec,same,identical(is.na(b$boot.wc),is.na(ref$boot.wc)),max(abs(stab(b)-stab(ref))),"\n",file=paste0("times-",n,"-",p,"-",B,"-",method),append=TRUE)
 }
}
