source("eq.R")
source("strict.R")
source("gpu-counts.R")
source("input.R")
library(EGAnet)
t0=proc.time()[["elapsed"]]
pool=parallel::makePSOCKcluster(1)
invisible(parallel::clusterEvalQ(pool,{library(torch);stopifnot(cuda_is_available());NULL}))
on_gpu=function(a)parallel::clusterCall(pool,cuda_counts,a)[[1]]
test=aperm(array(X[sample.int(n,n*B,TRUE),],c(n,B,p)),c(1,3,2))
storage.mode(test)="integer"
test_c=solve_counts(on_gpu(test),n,batch)
stopifnot(identical(test_c,batch(test,1L)))
cat("initialization including 792000 comparisons",proc.time()[["elapsed"]]-t0,"\n")
count_hook=function(arr,threads){
 start=proc.time()[["elapsed"]]
 g=on_gpu(arr)
 delta=proc.time()[["elapsed"]]-start
 out=solve_counts(g,nrow(arr),batch)
 cat("GPU including IPC",delta,"total correlation",proc.time()[["elapsed"]]-start,"\n")
 out
}
hybrid=strict_boot
environment(hybrid)=list2env(list(batch=count_hook),parent=environment(strict_boot))
set.seed(1)
ref=bootEGA(X,iter=B,type="resampling",ncores=16L,seed=1,verbose=FALSE,plot.itemStability=FALSE)
for(i in 1:3){
 t=proc.time()[["elapsed"]]
 b=hybrid(X,B,16L,1L,"balanced")
 elapsed=proc.time()[["elapsed"]]-t
 eq=vapply(c("bootCorrs","bootGraphs","boot.wc","boot.ndim","TEFI","stability"),function(k)identical(pick(b,k),pick(ref,k)),TRUE)
 print(eq)
 cat("round",i,"seconds",elapsed,"\n")
 stopifnot(all(eq))
}
parallel::stopCluster(pool)
