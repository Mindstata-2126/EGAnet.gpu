source("eq.R")
# Experiment only. All namespace changes are local to this Rscript process.
library(EGA.optimization)
source("input.R")
ns <- asNamespace("EGA.optimization")
clock <- get(".st_now",ns)
stopifnot(isTRUE(gpu_info()$kernels))
base_cor <- get(".auto_correlate_batch",ns)
base_core <- get(".ega_batch",ns)
base_launch <- get(".egpu_launch",ns)
launch <- function(p,kernel,args,kinds,out,nthreads,block=64L,ws=NULL){
 if(grepl("poly",kernel)) launches<<-launches+1L
 base_launch(p,kernel,args,kinds,out,nthreads,block,ws)
}
assignInNamespace(".egpu_launch",launch,ns="EGA.optimization")
poly0=get(".k_poly_het",ns)
poly1=function(...,mode){if(mode==1L) launches<<-launches+1L; poly0(...,mode=mode)}
assignInNamespace(".k_poly_het",poly1,ns="EGA.optimization")
start=clock()
pool=parallel::makePSOCKcluster(12)
invisible(parallel::clusterEvalQ(pool,{loadNamespace("Matrix");NULL}))
cat("pool_start",clock()-start,"\n")
fix_pd <- function(r,ids){
 count <<- count+length(ids)
 if(!length(ids))return(r)
 start=clock()
 ans=parallel::parLapply(pool,lapply(ids,function(i)r[,,i]),function(z){
   as.matrix(Matrix::nearPD(z,corr=TRUE,ensureSymmetry=TRUE,keepDiag=TRUE)$mat)
 })
 r[,,ids] <- unlist(ans,use.names=FALSE)
 pdtime <<- pdtime+clock()-start
 r
}
edit <- function(expr){
 if(!is.call(expr))return(expr)
 if(identical(expr[[1]],as.name("for"))&&identical(expr[[3]],quote(batched[!pd])))return(quote(R <- repair(R,batched[!pd])))
 as.call(lapply(as.list(expr),edit))
}
parallel_cor <- base_cor
body(parallel_cor) <- edit(body(base_cor))
environment(parallel_cor) <- list2env(list(repair=fix_pd),parent=environment(base_cor))
cpu_core=function(R,n,algorithm,uni.method,ga,device,threads,ellipse,ncores=1L){
 base_core(R,n,algorithm,uni.method,ga,"cpu",threads,ellipse,ncores)
}
run=function(mode,it){
 set.seed(1)
 bootEGA_gpu(X,iter=it,type="resampling",seed=1,plot.itemStability=FALSE,verbose=FALSE,device=if(mode=="mixed")"cuda" else "cpu",ncores=16L,louvain.rng="caller")
}
count=launches=pdtime=0
invisible(run("cpu",20L));invisible(run("mixed",20L))
ref=run("cpu",160L)
assignInNamespace(".auto_correlate_batch",parallel_cor,ns="EGA.optimization")
assignInNamespace(".ega_batch",cpu_core,ns="EGA.optimization")
for(i in 1:3)for(mode in if(i==2)c("cpu","mixed") else c("mixed","cpu")){
 count=launches=pdtime=0
 invisible(gc());start=clock();b=run(mode,160L);wall=clock()-start
 eq=vapply(c("bootCorrs","bootGraphs","boot.wc","boot.ndim","TEFI","stability"),function(k)identical(pick(b,k),pick(ref,k)),TRUE)
 print(eq)
 cat(mode,i,wall,count,pdtime,launches,all(eq),"\n")
 stopifnot(count>0,if(mode=="mixed")launches>0 else launches==0)
}
parallel::stopCluster(pool)
