// One warp per item pair. Consecutive lanes read consecutive replicates.
extern "C" __global__ void pairs(const int *x, int b, int p, int *out) {
  int id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if(id>=p*p)return;
  int i=id%p,j=id/p;
  if(i>j)return;
  int lane=threadIdx.x%32,same=0,valid=0;
  for(long long k=lane;k<b;k+=32){
    int u=x[(long long)i*b+k],w=x[(long long)j*b+k];
    int ok=(u!=(-2147483647-1))&(w!=(-2147483647-1));
    same+=ok&(u==w);valid+=ok;
  }
  for(int k=16;k;k>>=1){
    same+=__shfl_down_sync(0xffffffff,same,k);
    valid+=__shfl_down_sync(0xffffffff,valid,k);
  }
  if(!lane){
    out[id]=out[i*p+j]=same;
    out[p*p+id]=out[p*p+i*p+j]=valid;
  }
}
