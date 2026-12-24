library(EGA.optimization)
source("api.R")

print(packageVersion("EGAnet"))
print(packageVersion("EGA.optimization"))
args=as.integer(commandArgs(TRUE)); N=args[1];p=args[2];B=args[3];K=args[4]; reps=args[5]
set.seed(307)
Z=matrix(rnorm(N*p),N)%*%chol(matrix(.35,p,p)+diag(.65,p))
X=matrix(as.integer(findInterval(Z,qnorm(seq_len(K-1)/K)))+1L,N)
A=array(X[sample.int(N,N*B,TRUE),],c(N,B,p));A=aperm(A,c(1,3,2))
cl=parallel::makeForkCluster(16)
stopifnot(isTRUE(gpu_info()$kernels))
run=function(m,a) {
 if(m=="C1") return(batch(a,1))
 if(m=="C16") return(batch(a,16))
 if(m=="EGAnet16") return(simplify2array(parallel::parLapply(cl,asplit(a,3),EGAnet::polychoric.matrix)))
 if(m=="EGAnet") return(vapply(seq_len(dim(a)[3]),function(i) EGAnet::polychoric.matrix(a[,,i]),matrix(0,p,p)))
 polychoric_gpu(a,device=m,ncores=16)
}
methods=c("EGAnet","EGAnet16","cpu","cuda","C1","C16")
for(m in methods)invisible(run(m,A[,,1:2,drop=FALSE]))
ref=NULL
for(i in seq_len(reps))for(m in methods[((seq_along(methods)+i-2)%%6)+1]){
 invisible(gc());start=EGA.optimization:::.st_now()
 z=run(m,A)
 elapsed=EGA.optimization:::.st_now()-start
 if(is.null(ref)) ref=as.numeric(z)
 stopifnot(length(z)==length(ref),all(is.finite(z)))
 cat(N,p,B,K,i,m,elapsed,max(abs(as.numeric(z)-ref)),"\n")
}
parallel::stopCluster(cl)
