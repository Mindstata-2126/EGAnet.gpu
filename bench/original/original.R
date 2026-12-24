library(EGA.optimization)
original=getFromNamespace("create_consensus","EGAnet")
clock=EGA.optimization:::.st_now
for(spec in list(c(100,160),c(300,5000),c(500,10000),c(1000,10000))){
 p=spec[1];b=spec[2];set.seed(307)
 x=matrix(rep((seq_len(p)-1L)%%5L+1L,each=b),b,p)
 x[sample.int(length(x),length(x)%/%10)]=sample.int(5,length(x)%/%10,TRUE)
 x[sample.int(length(x),length(x)%/%50)]=NA_integer_
 run=function(m)if(m=="EGAnet")original(x) else coassignment(x,m,16L,"all")
 methods=c("EGAnet","cpu","cuda");ref=NULL
 invisible(coassignment(x,"cuda",16L,"all"));invisible(original(x[,1:5]));invisible(coassignment(x,"cpu",16L,"all"))
 for(i in 1:3)for(m in methods[((1:3+i-2)%%3)+1]){
 invisible(gc());start=clock();r=run(m);dt=clock()-start
 if(is.null(ref))ref=r
 stopifnot(identical(as.numeric(ref),as.numeric(r)),identical(dim(ref),dim(r)))
 cat(p,b,i,m,dt,"\n")
 }
}
