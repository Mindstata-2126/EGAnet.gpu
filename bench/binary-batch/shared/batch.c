// Batch interface for the unchanged EGAnet master (bce5f9a) estimator.
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <limits.h>
#include "polychoric_matrix.h"
#include "binary.h"

extern void polychoric_correlation_matrix(const Rbyte *, int, int, int, double, double *);

static SEXP r_polychoric_batch(SEXP r_data, SEXP r_threads)
{
  // Validate on the R thread before entering the parallel region.
  SEXP dim = getAttrib(r_data, R_DimSymbol);
  if (TYPEOF(r_data) != INTSXP || length(dim) != 3 ||
      TYPEOF(r_threads) != INTSXP || length(r_threads) != 1)
    Rf_error("Expected an integer array and a thread count");

  int rows = INTEGER(dim)[0], cols = INTEGER(dim)[1], batch = INTEGER(dim)[2];
  int threads = INTEGER(r_threads)[0];
  if (rows < 2 || cols < 2 || batch < 1 || cols > 4096 ||
      rows > INT_MAX / cols || threads < 1 || threads > 16)
    Rf_error("Unsupported dimensions or thread count");

  int *data = INTEGER(r_data);
  int binary = rows <= 1024, invalid = 0, constant = 0;
  R_xlen_t stride = (R_xlen_t) rows * cols;
  SEXP raw_data = PROTECT(allocVector(RAWSXP, XLENGTH(r_data)));
  Rbyte *values = RAW(raw_data);
  R_xlen_t count = XLENGTH(r_data) / rows;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static) if(count*rows >= 65536) reduction(&:binary) reduction(|:invalid,constant)
#endif
  for (R_xlen_t col = 0; col < count; col++) {
    R_xlen_t j = col * rows;
    int varied = 0, ordinal = 0, bad = 0;
    for (int i = 0; i < rows; i++) {
      int x = data[j+i];
      ordinal |= ((unsigned)x - 1u) > 1u;
      bad |= (unsigned)x >= CUT;
      varied |= x != data[j];
      values[j+i] = (Rbyte)x;
    }
    binary &= !ordinal;
    constant |= !varied;
    invalid |= bad;
  }
  if (invalid || constant) {
    UNPROTECT(1);
    Rf_error("Expected nonconstant complete ordinal items in 0..10");
  }
  SEXP result = PROTECT(alloc3DArray(REALSXP, cols, cols, batch));
  double *out = REAL(result);
  Entry *cache = NULL; uint64_t *bits = NULL; int words=(rows-1)/64+1;
  if(binary){cache=(Entry*)R_alloc(SLOTS,sizeof(Entry)); for (int k=0;k<SLOTS;k++) atomic_init(&cache[k].key,0); bits=(uint64_t*)R_alloc(threads*cols*words,sizeof(uint64_t));}
  for (int start = 0; start < batch; ) {
    R_CheckUserInterrupt();
    int end = batch - start > 64 ? start + 64 : batch;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int b = start; b < end; b++) {
      if(binary){int t=0;
#ifdef _OPENMP
        t=omp_get_thread_num();
#endif
        binary_matrix(values+stride*b,rows,cols,out+(R_xlen_t)b*cols*cols,cache,bits+t*cols*words);continue;}
      polychoric_correlation_matrix(values + stride * b, rows, cols, 0, 0.0,
                                    out + (R_xlen_t) b * cols * cols);
    }
    start = end;
  }
  UNPROTECT(2);
  return result;
}

extern SEXP r_polychoric_correlation_matrix(SEXP, SEXP, SEXP, SEXP, SEXP);
static const R_CallMethodDef methods[] = {
  {"r_single", (DL_FUNC) &r_polychoric_correlation_matrix, 5},
  {"r_polychoric_batch", (DL_FUNC) &r_polychoric_batch, 2},
  {NULL, NULL, 0}
};

void attribute_visible R_init_batch(DllInfo *dll)
{
  R_registerRoutines(dll, NULL, methods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
  R_forceSymbols(dll, TRUE);
}
