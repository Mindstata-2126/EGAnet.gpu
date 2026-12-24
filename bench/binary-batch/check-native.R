source("api.R")
single <- getNativeSymbolInfo("r_single", dll)
set.seed(440)
for(n in c(63L,64L,65L,128L,1024L,1025L)) for(k in c(2,5)) for(p in c(6L,12L)) {
  x <- array(sample.int(k,n*p*17,TRUE),c(n,p,17))
  ref <- vapply(1:17,function(i) .Call(single,as.raw(x[,,i]),0L,0,n,p),numeric(p*p))
  for(t in c(1,2)) stopifnot(identical(as.numeric(batch(x,t)),as.numeric(ref)))
}
for(z in list(x*1,x[,,1],replace(x,1,NA_integer_),replace(x,1,11L),replace(x,1:n,1L)))
  stopifnot(inherits(try(batch(z),silent=TRUE),"try-error"))
stopifnot(inherits(try(batch(x,0),silent=TRUE),"try-error"))
cat("24 input configurations and 6 invalid cases passed\n")
