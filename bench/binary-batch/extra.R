source("api.R")
set.seed(440)
cases=0
for(n in c(63,64,65,128,1024,1025))for(k in c(2,5))for(p in c(6,12)){
 x=array(sample.int(k,n*p*17,TRUE),c(n,p,17))
 ref=vapply(seq_len(17),function(i) EGAnet::polychoric.matrix(x[,,i]),matrix(0,p,p))
 for(t in c(1,16))stopifnot(identical(as.numeric(batch(x,t)),as.numeric(ref)))
 cases=cases+1
}
print(cases)
