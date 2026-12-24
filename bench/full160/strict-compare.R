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
if("test"%in%commandArgs(TRUE)){
 for(x in list(X[,1:12],X[,1:20])){
  a=calc(x,20L,"upstream",1L)
  for(m in c("static","balanced")){z=check(a,calc(x,20L,m,2L));print(z);stopifnot(z$exact)}
 }
 quit()
}
methods=c("upstream","static","balanced")
ref=NULL
for(i in 1:3)for(m in methods[((seq_along(methods)+i-2)%%3)+1]){
 invisible(gc());cat("start",i,m,format(Sys.time()),"\n");start=proc.time()[["elapsed"]]
 b=calc(X,B,m,16L)
 sec=proc.time()[["elapsed"]]-start
 if(is.null(ref)) ref=b
 z=cbind(data.frame(round=i,method=m,seconds=sec),check(ref,b))
 print(z)
 write.table(z,"strict.csv",sep=",",row.names=FALSE,col.names=!file.exists("strict.csv"),append=file.exists("strict.csv"))
 stopifnot(z$exact)
}
