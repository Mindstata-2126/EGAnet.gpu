#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
static SEXP pairs_cpu(SEXP input, SEXP threads) {
  if(TYPEOF(input)!=INTSXP || !isMatrix(input)) error("Expected integer matrix");
  int p=ncols(input), b=nrows(input),nt=asInteger(threads);
  if(nt<1 || nt>64 || p<1 || p>8192 || b<1) error("Invalid dimensions or threads");
  const int *x=INTEGER(input);
  SEXP result=PROTECT(allocVector(INTSXP,2*p*p));
  int *a=INTEGER(result),*v=a+p*p;
  const int missing=NA_INTEGER;
#ifdef _OPENMP
#pragma omp parallel for schedule(static,1) num_threads(nt)
#endif
  for(int j=0;j<p;j++)for(int i=0;i<=j;i++){
    const int *u=x+(R_xlen_t)i*b,*w=x+(R_xlen_t)j*b;
    int same=0,valid=0;
#ifdef _OPENMP
#pragma omp simd reduction(+:same,valid)
#endif
    for(int k=0;k<b;k++){
      int ok=(u[k]!=missing)&(w[k]!=missing);
      same+=ok&(u[k]==w[k]);valid+=ok;
    }
    a[j*p+i]=a[i*p+j]=same;
    v[j*p+i]=v[i*p+j]=valid;
  }
  UNPROTECT(1);
  return result;
}
static const R_CallMethodDef methods[]={{"pairs_cpu",(DL_FUNC)&pairs_cpu,2},{NULL,NULL,0}};
void attribute_visible R_init_pairs(DllInfo *dll){
 R_registerRoutines(dll,NULL,methods,NULL,NULL);
 R_useDynamicSymbols(dll,FALSE);
 R_forceSymbols(dll,TRUE);
}
