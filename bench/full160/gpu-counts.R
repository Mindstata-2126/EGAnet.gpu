# Exact integer counts via a CUDA batched Gram matrix. No floating-point reductions
# beyond the exact range of the FP64 mantissa. One separate GPU process.
cuda_counts <- function(x){
  stopifnot(is.integer(x),length(dim(x))==3,all(x %in% 1:2), dim(x)[1]<=1024)
  z=torch::torch_tensor(aperm(x-1L,c(3,1,2)),device="cuda",dtype=torch::torch_float64())
  h=torch::torch_bmm(z$transpose(2,3),z)
  stopifnot(h$is_cuda)
  aperm(as.array(h),c(2,3,1))
}
solve_counts <- function(counts,n,solver) {
 p=dim(counts)[1]; B=dim(counts)[3]
 stopifnot(all(is.finite(counts)),all(counts==round(counts)),all(counts>=0),all(counts<=n))
 pair=which(upper.tri(diag(p)),arr.ind=TRUE)
 offset=(0:(B-1))*p^2
 nx=counts[outer(1+(pair[,1]-1)*(p+1),offset,"+")]
 ny=counts[outer(1+(pair[,2]-1)*(p+1),offset,"+")]
 ix=as.vector(outer(pair[,1]+(pair[,2]-1)*p,offset,"+"))
 both=counts[ix]
 stopifnot(all(nx>0 & nx<n & ny>0 & ny<n),all(both<=pmin(nx,ny)),all(nx+ny-both<=n))
 key=(nx*2048+ny)*2048+both
 first=which(!duplicated(key)); id=match(key,key[first])
 # Recreate one representative table per key. Within-row order is immaterial.
 a=nx[first];b=ny[first];c=both[first]
 row=seq_len(n)
 x=outer(row,a,"<=")
 y=outer(row,c,"<=") | (!x & outer(row,a+b-c,"<="))
 tmp=array(0L,c(n,2L,length(first)))
 tmp[,1,]=1L+x;tmp[,2,]=1L+y
 vals=solver(tmp,1L)[1,2,][id]
 out=array(1,c(p,p,B));out[ix]=vals
 out[as.vector(outer(pair[,2]+(pair[,1]-1)*p,offset,"+"))]=vals
 out
}

