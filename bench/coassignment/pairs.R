dll=dyn.load("pairs.so")
cpu=getNativeSymbolInfo("pairs_cpu",dll)
kernel=local({
 mod=NULL
 function(){
  if(is.null(mod)){
   ns=asNamespace("EGA.optimization"); arch=get(".egpu_init",ns)()
   src=paste(readLines("pairs.cu"),collapse="\n")
   image=.Call(get("egpu_compile",ns),src,c(paste0("--gpu-architecture=sm_",arch[1],arch[2]),"--std=c++14"))
   mod<<-.Call(get("egpu_load",ns),image)
  }
  mod
 }
})
counts=function(x,device=c("cpu","cuda"),threads=16L){
 device=match.arg(device)
 stopifnot(is.matrix(x),is.integer(x),ncol(x)>0L,ncol(x)<=4096L,nrow(x)>0L)
 b=nrow(x);p=ncol(x)
 z=if(device=="cpu").Call(cpu,x,as.integer(threads)) else
  .Call(EGA.optimization:::egpu_launch,kernel(),"pairs",list(x,b,p,2L*p*p),c(1L,3L,3L,5L),c(FALSE,FALSE,FALSE,TRUE),32L*p*p,128L,NULL)[[4]]
 list(same=matrix(z[1:(p*p)],p),valid=matrix(z[p*p+1:(p*p)],p))
}
coassignment=function(x,device="cpu",threads=16L){
 r=counts(x,device,threads);a=r$same/r$valid;a[r$valid==0]=NA_real_
 dimnames(a)=list(colnames(x),colnames(x));a
}
