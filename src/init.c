#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

SEXP egpu_init(SEXP, SEXP, SEXP, SEXP);
SEXP egpu_compile(SEXP, SEXP);
SEXP egpu_load(SEXP);
SEXP egpu_launch(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egpu_set_stack(SEXP);
SEXP egk_cpu_polychoric(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_ebicglasso(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_walktrap(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_tefi(SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_bvn(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_qnorm(SEXP, SEXP);
SEXP egk_cpu_categories(SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_resample_cats(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_polychoric_idx(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_lambda_max(SEXP, SEXP, SEXP);
SEXP egk_cpu_pd_cert(SEXP, SEXP, SEXP, SEXP);
SEXP egk_split_slices(SEXP, SEXP, SEXP);
SEXP egk_simd_set(SEXP);
SEXP egk_cpu_eig_minmax(SEXP, SEXP, SEXP);
SEXP egk_cpu_glwt_start(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_cpu_glwt_wait(SEXP);
SEXP egk_libm_check(SEXP);
SEXP egk_mono_time(void);
SEXP egk_cpu_libm(SEXP, SEXP);
SEXP egpu_device_info(void);
SEXP egk_het_polychoric(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP egk_het_ebicglasso(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);

SEXP egk_pairs_cpu(SEXP, SEXP);
static const R_CallMethodDef CallEntries[] = {
  {"egk_pairs_cpu", (DL_FUNC) &egk_pairs_cpu, 2},
  {"egpu_init", (DL_FUNC) &egpu_init, 4},
  {"egpu_compile", (DL_FUNC) &egpu_compile, 2},
  {"egpu_load", (DL_FUNC) &egpu_load, 1},
  {"egpu_launch", (DL_FUNC) &egpu_launch, 8},
  {"egpu_set_stack", (DL_FUNC) &egpu_set_stack, 1},
  {"egk_cpu_polychoric", (DL_FUNC) &egk_cpu_polychoric, 12},
  {"egk_cpu_ebicglasso", (DL_FUNC) &egk_cpu_ebicglasso, 13},
  {"egk_cpu_walktrap", (DL_FUNC) &egk_cpu_walktrap, 5},
  {"egk_cpu_tefi", (DL_FUNC) &egk_cpu_tefi, 4},
  {"egk_cpu_bvn", (DL_FUNC) &egk_cpu_bvn, 6},
  {"egk_cpu_qnorm", (DL_FUNC) &egk_cpu_qnorm, 2},
  {"egk_cpu_categories", (DL_FUNC) &egk_cpu_categories, 5},
  {"egk_cpu_resample_cats", (DL_FUNC) &egk_cpu_resample_cats, 6},
  {"egk_cpu_polychoric_idx", (DL_FUNC) &egk_cpu_polychoric_idx, 14},
  {"egk_cpu_lambda_max", (DL_FUNC) &egk_cpu_lambda_max, 3},
  {"egk_cpu_pd_cert", (DL_FUNC) &egk_cpu_pd_cert, 4},
  {"egk_split_slices", (DL_FUNC) &egk_split_slices, 3},
  {"egk_simd_set", (DL_FUNC) &egk_simd_set, 1},
  {"egk_cpu_eig_minmax", (DL_FUNC) &egk_cpu_eig_minmax, 3},
  {"egk_cpu_glwt_start", (DL_FUNC) &egk_cpu_glwt_start, 14},
  {"egk_cpu_glwt_wait", (DL_FUNC) &egk_cpu_glwt_wait, 1},
  {"egk_libm_check", (DL_FUNC) &egk_libm_check, 1},
  {"egk_mono_time", (DL_FUNC) &egk_mono_time, 0},
  {"egk_cpu_libm", (DL_FUNC) &egk_cpu_libm, 2},
  {"egpu_device_info", (DL_FUNC) &egpu_device_info, 0},
  {"egk_het_polychoric", (DL_FUNC) &egk_het_polychoric, 18},
  {"egk_het_ebicglasso", (DL_FUNC) &egk_het_ebicglasso, 16},
  {NULL, NULL, 0}
};

void R_init_EGA_optimization(DllInfo *dll) {
  R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
