args=commandArgs(TRUE)
stopifnot(length(args)>0)
load_one=function(path){
 d=dyn.load(normalizePath(file.path(path,"batch.so")),local=TRUE)
 s=getNativeSymbolInfo("r_polychoric_batch",d)
 function(x,threads) .Call(s,x,as.integer(threads))
}
impl=setNames(lapply(args,load_one),args)
generate=function(n,p,b,k,seed){
 set.seed(seed)
 Z=matrix(rnorm(n*p),n)%*%chol(matrix(.35,p,p)+diag(.65,p))
 x=matrix(as.integer(findInterval(Z,qnorm(seq_len(k-1)/k)))+1L,n)
 aperm(array(x[sample.int(n,n*b,TRUE),],c(n,b,p)),c(1,3,2))
}
for(seed in c(307,441))for(s in list(c(100,100,160,2),c(300,12,1000,5),c(300,40,200,2))){
 x=generate(s[1],s[2],s[3],s[4],seed)
 ref=impl[[1]](x,16)
 for(f in impl) stopifnot(identical(f(x,16),ref))
 for(i in seq_len(10))for(j in ((seq_along(args)+i-2)%%length(args)+1)){
  invisible(gc());a=EGA.optimization:::.st_now();r=impl[[j]](x,16);t=EGA.optimization:::.st_now()-a
  stopifnot(identical(r,ref))
  cat(seed,s,i,args[j],t,"\n")
 }
}
