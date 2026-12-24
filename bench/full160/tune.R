source("eq.R")
# Compare the same CUDA code at different launch widths in a fresh Rscript.
library(EGA.optimization)
source("input.R")
ns=asNamespace("EGA.optimization")
clock=get(".st_now",ns)
stopifnot(isTRUE(gpu_info()$kernels))
launch=get(".egpu_launch",ns)
tuned=function(p,kernel,args,kinds,out,nthreads,block=64L,ws=NULL){
 if(kernel=="k_ebicglasso")block=width
 if(kernel=="k_walktrap")block=walk
 start=clock()
 z=launch(p,kernel,args,kinds,out,nthreads,block,ws)
 if(kernel=="k_ebicglasso") gt<<-gt+clock()-start
 if(kernel=="k_walktrap") wt<<-wt+clock()-start
 z
}
assignInNamespace(".egpu_launch",tuned,ns="EGA.optimization")
run=function(B){
 set.seed(1)
 bootEGA_gpu(X,iter=B,type="resampling",seed=1,plot.itemStability=FALSE,verbose=FALSE,device="cuda",ncores=16L,louvain.rng="caller")
}
width=128L;walk=64L;gt=wt=0
invisible(run(20L))
ref=NULL
for(i in 1:2)for(mode in if(i==1) c(128L,32L) else c(32L,128L)){
 width=mode
 walk=if(mode==128L)64L else 1L
 invisible(gc());gt=wt=0
 start=clock();b=run(B);wall=clock()-start
 if(is.null(ref))ref=b
 eq=all(vapply(c("bootCorrs","bootGraphs","boot.wc","boot.ndim","TEFI","stability"),function(k)identical(pick(b,k),pick(ref,k)),TRUE))
 print(data.frame(i,width,walk,wall,gt,wt,eq))
 stopifnot(eq)
}
