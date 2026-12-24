set.seed(307)
n=100L;p=100L;B=160L
Z=matrix(rnorm(n*p),n)%*%chol(matrix(.35,p,p)+diag(.65,p))
X=matrix(as.integer(Z>=0)+1L,n);colnames(X)=sprintf("I%03d",1:p)
