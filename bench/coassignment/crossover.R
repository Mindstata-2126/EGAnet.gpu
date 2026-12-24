source("pairs.R")
clock=EGA.optimization:::.st_now
for(spec in lapply(c(100,200,300,400,500,750,1000),function(p)c(p,10000))){
 p=spec[1];b=spec[2];set.seed(882)
 # Simulate labeled partitions, with 10% reassignments and 2% missing memberships.
 x=matrix(rep((seq_len(p)-1L)%%5L+1L,each=b),b,p)
 x[sample.int(length(x),length(x)%/%10)]=sample.int(5,length(x)%/%10,TRUE)
 x[sample.int(length(x),length(x)%/%50)]=NA_integer_
 ref=coassignment(x,"cpu")
 stopifnot(identical(ref,coassignment(x,"cuda")))
 for(i in 1:8)for(m in if(i%%2)c("cpu","cuda") else c("cuda","cpu")){
  invisible(gc());start=clock()
  r=coassignment(x,m)
  dt=clock()-start
  stopifnot(identical(r,ref))
  cat(p,b,i,m,dt,"\n")
 }
}
