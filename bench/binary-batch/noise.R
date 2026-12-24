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
# Solve the tetrachoric equation using Plackett's identity with rho = sin(theta).
root=function(k){
 a=floor(k/1e6);b=floor(k/1000)%%1000;ab=k%%1000
 if(ab==min(a,b))return(1)
 if(ab==max(0,a+b-N))return(-1)
 u=qnorm(a/N);v=qnorm(b/N)
 if(a==N/2 && b==N/2)return(sin(2*pi*(ab/N-0.25)))
 fun=function(t)exp(-((u-v)^2/(1-sin(t))+(u+v)^2/(1+sin(t)))/4)/(2*pi)
 f=function(t) a*b/N^2-ab/N+integrate(fun,0,t,abs.tol=2e-14,rel.tol=2e-13)$value
 sin(uniroot(f,c(-pi/2,pi/2),f.lower=(max(0,a+b-N)-ab)/N,f.upper=(min(a,b)-ab)/N,tol=1e-13)$root)
}
keys=unique(as.vector(codes));cat("unique tables",length(keys),"\n")
val=vapply(keys,root,0)
truth=matrix(val[match(codes,keys)],nrow(M))
# Cross-check using the conditional normal integral, including extreme errors.
ix=unique(c(sample(seq_along(keys),200),match(codes[which.max(abs(M-truth))],keys),match(codes[which.max(abs(G-truth))],keys)))
resid=vapply(ix,function(i){
 k=keys[i];r=val[i];a=floor(k/1e6);b=floor(k/1000)%%1000;ab=k%%1000
 if(abs(r)==1)return(0)
 abs(integrate(function(z)dnorm(z)*pnorm((qnorm(b/N)-r*z)/sqrt(1-r*r)),-Inf,qnorm(a/N),abs.tol=1e-13,rel.tol=1e-12)$value-ab/N)
},0)
stopifnot(max(resid)<1e-10)
cat("conditional checks",length(ix),"max probability residual",max(resid),"\n")
sdPair=apply(truth,1,sd)
stopifnot(all(sdPair>0))
info=function(v){
 err=abs(v-truth)
 c(MAE=mean(err),RMSE=sqrt(mean(err^2)),max_error=max(err),max_error_over_SD=max(err/sdPair),pairs_below_SD=sum(apply(err,1,max)<sdPair))
}
print(rbind(master=info(M),cuda=info(G)),digits=10)
print(quantile(sdPair,c(0,.025,.5,.975,1)),digits=9)
cat("max CPU vs CUDA",max(abs(M-G)),"boundaries",sum(abs(truth)==1),"\n")
write.csv(data.frame(i=pairs[,1],j=pairs[,2],boot_sd=sdPair,master_max=apply(abs(M-truth),1,max),gpu_max=apply(abs(G-truth),1,max)), "noise.csv",row.names=FALSE)
write.csv(data.frame(code=keys,reference=val),"roots.csv",row.names=FALSE)
