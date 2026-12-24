# Paired host-to-host timings. Baseline C uses a different estimator.
library(EGA.optimization)
source("api.R")
stopifnot(isTRUE(gpu_info()$kernels))
clock=EGA.optimization:::.st_now
for(spec in list(c(100,100,160),c(300,100,160),c(1000,100,80))){
 n=spec[1];p=spec[2];B=spec[3]
 for(seed in c(307,441)){
 set.seed(seed)
 Z=matrix(rnorm(n*p),n)%*%chol(matrix(.35,p,p)+diag(.65,p))
 X=matrix(as.integer(findInterval(Z,qnorm((1:4)/5)))+1L,n)
 a=aperm(array(X[sample.int(n,n*B,TRUE),],c(n,B,p)),c(1,3,2))
 method=c("upstreamC","cpu","cuda","cpu_precise","cuda_precise")
 run=function(m){
 if(m=="upstreamC")return(batch(a,16L))
 precise=grepl("precise",m)
 z=polychoric_gpu(a,device=sub("_precise","",m),ncores=16L,precise=precise,tol=if(precise)1e-10 else 1e-5)
 unname(z)
 }
 baseline=lapply(setNames(method,method),run)
 for(i in 1:5)for(m in method[((seq_along(method)+i-2)%%5)+1]){
 invisible(gc());s=clock();r=run(m);t=clock()-s
 other=if(grepl("precise",m))"cpu_precise" else "cpu"
 stopifnot(identical(r,baseline[[m]]),all(is.finite(r)))
 cat(n,p,B,seed,i,m,t,max(abs(r-baseline[[other]])),max(abs(r-baseline$upstreamC)),"\n")
 }
 }
}
