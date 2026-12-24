# Run in a fresh R process. Inclusive stage timing with no CPU overlap.
library(EGA.optimization)
source("input.R")
stopifnot(isTRUE(gpu_info()$kernels))
options(EGA.optimization.overlap=FALSE)
ns <- asNamespace("EGA.optimization")
clock <- get(".st_now",ns)
stages <- c(".generate_bootstrap",".correlate_batch",".ebicglasso_batch",".communities_batch",".unidimensional_batch")
observe <- function(name,fn){
 force(name);force(fn)
 function(...){
   t=clock()
   on.exit({totals[name]<<-totals[name]+clock()-t})
   fn(...)
 }
}
for(name in stages) assignInNamespace(name,observe(name,get(name,ns)),ns="EGA.optimization")
for(device in c("cpu","cuda")){
 for(size in c(20L,B)){
  totals=setNames(numeric(length(stages)),stages)
  invisible(gc());set.seed(1);t=clock()
  fit=bootEGA_gpu(X,iter=size,type="resampling",seed=1,plot.itemStability=FALSE,verbose=FALSE,device=device,ncores=16L,louvain.rng="caller")
  tt=clock()-t
  stopifnot(identical(attr(fit,"gpu")$device,device))
  print(data.frame(device,size,wall=tt,t(totals)))
  if(size==B)write.table(data.frame(device,size,wall=tt,t(totals)),file="profile.csv",sep=",",row.names=FALSE,append=file.exists("profile.csv"),col.names=!file.exists("profile.csv"))
 }
}
