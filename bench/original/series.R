library(EGA.optimization)
original=getFromNamespace("create_consensus","EGAnet")
clock=EGA.optimization:::.st_now
for(spec in list(c(500,10000),c(1000,10000))){
 p=spec[1];b=spec[2];set.seed(307)
 x=matrix(rep((seq_len(p)-1L)%%5L+1L,each=b),b,p)
 x[sample.int(length(x),length(x)%/%10)]=sample.int(5,length(x)%/%10,TRUE)
 x[sample.int(length(x),length(x)%/%50)]=NA_integer_
 run=function(m)if(m=="EGAnet")original(x) else coassignment(x,m,16L,"all")
 ref=run("EGAnet")
 for(m in c("cpu","cuda","cuda","cpu")){
   for(i in seq_len(12)){
     start=clock();r=run(m);dt=clock()-start
     stopifnot(identical(ref,r))
     cat(p,b,i,m,dt,"\n")
   }
 }
}
