# Run from fast/ against EGAnet bce5f9a and the released companion.
library(EGA.optimization)
source("api.R")
set.seed(307)
N=100L;p=100L;B=160L
Z=matrix(rnorm(N*p),N)%*%chol(matrix(.35,p,p)+diag(.65,p))
X=matrix(as.integer(Z>=0)+1L,N)
A=aperm(array(X[sample.int(N,N*B,TRUE),],c(N,B,p)),c(1,3,2))
tri=upper.tri(diag(p)); pairs=which(tri,arr.ind=TRUE)
flat=function(a) vapply(seq_len(B),function(i)a[,,i][tri],numeric(sum(tri)))
M=flat(batch(A,16L))
G=flat(polychoric_gpu(A,device="cuda",ncores=16))
orig=vapply(1:B,function(i)EGAnet::polychoric.matrix(A[,,i])[tri],numeric(sum(tri)))
stopifnot(identical(as.numeric(M),as.numeric(orig)))
codes=vapply(1:B,function(i){
 a=1*(A[,,i]==1L);n=colSums(a)
 n[pairs[,1]]*1e6+n[pairs[,2]]*1000+crossprod(a)[tri]
},numeric(sum(tri)))
roots=read.csv("roots.csv")
truth=matrix(roots$reference[match(codes,roots$code)],nrow(M))
stopifnot(!anyNA(truth))
sdPair=apply(truth,1,sd)
sym=floor(codes/1e6)==50 & floor(codes/1000)%%1000==50
exact=sin(2*pi*((codes[sym]%%1000)/100-0.25))
cat("symmetric",sum(sym),"unique",length(unique(codes[sym])),"\n")
times=data.frame()
for(m in c("cpu","cuda")){
 f=function() polychoric_gpu(A,device=m,ncores=16,precise=TRUE,tol=1e-10)
 invisible(f());tt=numeric(8)
 for(i in seq_along(tt)){
 invisible(gc());start=EGA.optimization:::.st_now();x=f();tt[i]=EGA.optimization:::.st_now()-start
 }
 y=flat(x);stopifnot(all(is.finite(y)))
 cat(m,"precise median",median(tt),"mean error",mean(abs(y-truth)),"max",max(abs(y-truth)),"ratio",max(abs(y-truth)/sdPair),"\n")
 cat("symmetric max abs error",max(abs(y[sym]-exact)),"\n")
 times=rbind(times,data.frame(engine=m,round=1:8,seconds=tt,max_error=max(abs(y-truth))))
}
cat("sym max errors master gpu",max(abs(M[sym]-exact)),max(abs(G[sym]-exact)),"\n")
cat("min pair SD / abs difference",1/max(abs(M-G)/sdPair),"\n")
write.csv(times,"precise.csv",row.names=FALSE)
