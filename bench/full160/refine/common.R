source("strict.R")
source("input.R")
library(EGAnet)
canon <- function(a)t(apply(a,1,function(x)match(x,unique(x))))
calc <- function(x,b,method,n){
 set.seed(1)
 if(method=="upstream")return(bootEGA(data=x,iter=b,type="resampling",ncores=n,seed=1,verbose=FALSE,plot.itemStability=FALSE))
 strict_boot(x,b,n,schedule=method)
}
check <- function(a,b){
 dif <- function(a,b)max(abs(unlist(a)-unlist(b)),na.rm=TRUE)
 s <- function(r)r$stability$item.stability$item.stability$empirical.dimensions
 same <- function(a,b)identical(as.numeric(unlist(a)),as.numeric(unlist(b)))
 data.frame(partitions=sum(rowSums(canon(a$boot.wc)!=canon(b$boot.wc))==0),dimensions=sum(a$boot.ndim==b$boot.ndim),
 masks=identical(is.na(a$boot.wc),is.na(b$boot.wc)),corr=dif(a$bootCorrs,b$bootCorrs),
 network=dif(a$bootGraphs,b$bootGraphs),stability=dif(s(a),s(b)),tefi=dif(a$TEFI,b$TEFI),
 exact=same(a$bootGraphs,b$bootGraphs)&&same(a$bootCorrs,b$bootCorrs)&&same(a$boot.ndim,b$boot.ndim)&&same(s(a),s(b))&&same(a$TEFI,b$TEFI)&&identical(canon(a$boot.wc),canon(b$boot.wc)))
}
