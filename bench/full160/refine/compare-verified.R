source("common.R")
source("reuse.R")
args=commandArgs(TRUE)
ref=readRDS("reference.rds")
for(method in args){
 n=as.integer(sub(".*-","",method))
 mode=sub("-.*","",method)
 invisible(gc());start=proc.time()[3]
 b=if(mode=="reference")calc(X,160L,"upstream",n) else if(mode=="previous")calc(X,160L,"balanced",n) else with_path_reuse(calc(X,160L,"balanced",n))
 elapsed=as.numeric(proc.time()[3]-start)
 same=function(a,b)identical(unname(unlist(a)),unname(unlist(b)))
 z=cbind(data.frame(build=Sys.getenv("BUILD"),method,elapsed),check(ref,b),
  item=same(ref$stability$item.stability$item.stability,b$stability$item.stability$item.stability),
  dimension=same(ref$stability$dimension.stability,b$stability$dimension.stability),
  models=identical(lapply(ref$bootGraphs,attr,"methods"),lapply(b$bootGraphs,attr,"methods")))
 print(z)
 write.table(z,"paired.csv",sep=",",row.names=FALSE,col.names=!file.exists("paired.csv"),append=file.exists("paired.csv"))
 stopifnot(z$exact,z$masks,z$item,z$dimension,z$models)
}
