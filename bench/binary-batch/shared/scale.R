source("api.R")
single=getNativeSymbolInfo("r_single",dll)
args=commandArgs(TRUE)
source_data <- function(seed,n,p,b) {
 set.seed(seed)
 Z=matrix(rnorm(n*p),n)%*%chol(matrix(.35,p,p)+diag(.65,p))
 x=matrix(as.integer(Z>=0)+1L,n)
 aperm(array(x[sample.int(n,n*b,TRUE),],c(n,b,p)),c(1,3,2))
}
for(seed in c(307L,902L,1306L)){
 n=100L;p=100L;a=source_data(seed,n,p,160L)
 ref=vapply(1:160,function(i).Call(single,as.raw(a[,,i]),0L,0,n,p),numeric(p*p))
 for(t in c(1,2,4,8,16))stopifnot(identical(as.numeric(batch(a,t)),as.numeric(ref)))
 for(i in 1:10)for(t in sample(c(1,2,4,8,16))){
  invisible(gc());a0=EGA.optimization:::.st_now();r=batch(a,t);sec=EGA.optimization:::.st_now()-a0
  stopifnot(identical(as.numeric(r),as.numeric(ref)))
  cat(seed,i,t,sec,"\n")
 }
}
