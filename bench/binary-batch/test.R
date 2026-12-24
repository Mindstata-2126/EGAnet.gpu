source("api.R")
set.seed(7)
for(k in c(2,5)){
 x=array(sample.int(k,100*6*65,TRUE),c(100,6,65))
 ref=vapply(1:65,function(i)EGAnet::polychoric.matrix(x[,,i]),matrix(0,6,6))
 for(t in c(1,16)) stopifnot(identical(as.numeric(batch(x,t)),as.numeric(ref)))
}
for(z in list(x*1,x[,,1],replace(x,1,NA_integer_),replace(x,1,11L),replace(x,1:100,1L)))
 stopifnot(inherits(try(batch(z),silent=TRUE),"try-error"))
stopifnot(inherits(try(batch(x,0),silent=TRUE),"try-error"))
cat("10 tests passed\n")
