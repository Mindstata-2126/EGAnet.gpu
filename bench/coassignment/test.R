source("pairs.R")
compare=function(x,with_gpu=TRUE){
  r=counts(x,"cpu")
  if(with_gpu)stopifnot(identical(r,counts(x,"cuda")))
  for(i in seq_len(ncol(x)))for(j in seq_len(ncol(x))){
    valid=!is.na(x[,i]) & !is.na(x[,j])
    stopifnot(r$same[i,j]==sum(x[valid,i]==x[valid,j]),r$valid[i,j]==sum(valid))
  }
  invisible(r)
}
use=!("cpu"%in%commandArgs(TRUE))
set.seed(9)
for(b in c(1,31,32,33,255,256,257,4097)){
  x=matrix(sample(c(NA_integer_,1L:5L),b*9,TRUE),b)
  x[,1]=NA_integer_
  r=compare(x,use)
  y=x
  for(i in seq_len(b))y[i,]=sample.int(5)[x[i,]]
  stopifnot(identical(r,compare(y,use)))
}
cat("16 matrices passed; invariant under relabeling\n")
