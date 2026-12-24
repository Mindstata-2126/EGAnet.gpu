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
set.seed(307)
n=100L;p=100L;B=160L
Z=matrix(rnorm(n*p),n)%*%chol(matrix(.35,p,p)+diag(.65,p))
X=matrix(as.integer(Z>=0)+1L,n);colnames(X)=sprintf("I%03d",1:p)
eng=c("EGAnet-1","EGAnet-16","CPU-16","C16","CUDA")
cat("versions",as.character(packageVersion("EGAnet")),as.character(packageVersion("EGA.optimization")),"\n")
ref=NULL
for(e in eng){
 select_engine(e)
 cat("warmup",e,format(Sys.time()),"\n")
 tryCatch(invisible(measure(e,"resampling",20L)),error=function(err)print(err))
}
mat=function(x) if(is.list(x))simplify2array(x) else x
stab=function(z)z$stability$item.stability$item.stability$empirical.dimensions
for(i in 1:3)for(e in if(i==2)rev(eng) else eng){
 select_engine(e)
 cat("start",i,e,format(Sys.time()),"\n")
 tryCatch({
 sec=elapsed(b<-measure(e,"resampling",B))
 if(e=="CUDA") stopifnot(identical(attr(b,"gpu")$device,"cuda"))
 if(e=="C16") stopifnot(tracker$count==B)
 if(is.null(ref)){stopifnot(e=="EGAnet-1");ref=b}
 stopifnot(nrow(b$boot.wc)==B,ncol(b$boot.wc)==p)
 eq=rowSums(canonical(ref$boot.wc)!=canonical(b$boot.wc))==0
 delta=function(x,y)max(abs(mat(x)-mat(y)),na.rm=TRUE)
 z=data.frame(round=i,engine=e,seconds=sec,matches=sum(eq),dimensions=sum(ref$boot.ndim==b$boot.ndim),max_stability=delta(stab(ref),stab(b)),correlation=delta(ref$bootCorrs,b$bootCorrs),network=delta(ref$bootGraphs,b$bootGraphs),missing=identical(is.na(b$boot.wc),is.na(ref$boot.wc)))
 print(z);write.table(z,"results.csv",sep=",",row.names=FALSE,append=file.exists("results.csv"),col.names=!file.exists("results.csv"))
 },error=function(err){print(err);if(is.null(ref))stop(err)})
}
