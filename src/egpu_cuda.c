/*
 * Minimal runtime bridge to the CUDA driver API and NVRTC.
 *
 * No CUDA toolkit is needed at build time: the few driver/NVRTC types and
 * prototypes used here are declared locally and the libraries are opened at
 * run time with dlopen(). libcuda comes with the NVIDIA driver; libnvrtc is
 * the copy bundled with the libtorch CUDA build installed by
 * torch::install_torch(), so users never need nvcc.
 *
 * Kernels are compiled from source at run time (NVRTC -> CUBIN/PTX) and
 * launched through a single generic entry point (egpu_launch).
 */
#include <R.h>
#include <Rinternals.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE lib_handle;
static lib_handle open_lib(const char *p) { return LoadLibraryA(p); }
static void *lib_sym(lib_handle h, const char *s) { return (void *) GetProcAddress(h, s); }
#else
#include <dlfcn.h>
typedef void *lib_handle;
static lib_handle open_lib(const char *p) { return dlopen(p, RTLD_NOW | RTLD_GLOBAL); }
static void *lib_sym(lib_handle h, const char *s) { return dlsym(h, s); }
#endif

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;
typedef int nvrtcResult;
typedef void *nvrtcProgram;

#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_CLOCK_RATE 13
#define CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO 87

static struct {
  int ready;
  lib_handle cuda, nvrtc;
  CUdevice dev;
  CUcontext ctx;
  int major, minor;
  CUresult (*cuInit)(unsigned int);
  CUresult (*cuDeviceGet)(CUdevice *, int);
  CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
  CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
  CUresult (*cuCtxSetCurrent)(CUcontext);
  CUresult (*cuCtxSynchronize)(void);
  CUresult (*cuModuleLoadData)(CUmodule *, const void *);
  CUresult (*cuModuleUnload)(CUmodule);
  CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
  CUresult (*cuModuleGetGlobal)(CUdeviceptr *, size_t *, CUmodule, const char *);
  CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
  CUresult (*cuMemFree)(CUdeviceptr);
  CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
  CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
  CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
  CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void **, void **);
  CUresult (*cuGetErrorString)(CUresult, const char **);
  CUresult (*cuCtxGetLimit)(size_t *, int);
  CUresult (*cuDeviceGetName)(char *, int, CUdevice);
  CUresult (*cuDeviceTotalMem)(size_t *, CUdevice);
  CUresult (*cuCtxSetLimit)(int, size_t);
  nvrtcResult (*nvrtcVersion)(int *, int *);
  nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int,
                                    const char *const *, const char *const *);
  nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *);
  nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *);
  nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char *);
  nvrtcResult (*nvrtcGetCUBINSize)(nvrtcProgram, size_t *);
  nvrtcResult (*nvrtcGetCUBIN)(nvrtcProgram, char *);
  nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t *);
  nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char *);
  nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram *);
  const char *(*nvrtcGetErrorString)(nvrtcResult);
} G;

static void cu_check(CUresult r, const char *what) {
  if (r != 0) {
    const char *msg = "unknown";
    if (G.cuGetErrorString) G.cuGetErrorString(r, &msg);
    Rf_error("CUDA driver error in %s: %d (%s)", what, r, msg);
  }
}

#define LOAD(lib, name, sym)                                              \
  do {                                                                    \
    *(void **) (&G.name) = lib_sym(lib, sym);                             \
    if (!G.name) Rf_error("symbol %s not found in CUDA/NVRTC library", sym); \
  } while (0)

/* egpu_init(cuda_lib_path, nvrtc_lib_path, builtins_path, device_ordinal)
 *   -> c(major, minor, nvrtc_major, nvrtc_minor)
 * builtins_path: NVRTC's companion library. libtorch ships it without the
 * version suffix NVRTC asks for (libnvrtc-builtins.so.XY.Z); loading it first
 * by full path lets the dynamic loader satisfy NVRTC's request via its SONAME. */
SEXP egpu_init(SEXP cuda_path, SEXP nvrtc_path, SEXP builtins_path, SEXP device) {
  if (!G.ready) {
    const char *bp = CHAR(STRING_ELT(builtins_path, 0));
    if (bp[0] != 0 && !open_lib(bp)) Rf_warning("could not preload NVRTC builtins '%s'", bp);
    G.cuda = open_lib(CHAR(STRING_ELT(cuda_path, 0)));
    if (!G.cuda) Rf_error("cannot open CUDA driver library '%s'", CHAR(STRING_ELT(cuda_path, 0)));
    G.nvrtc = open_lib(CHAR(STRING_ELT(nvrtc_path, 0)));
    if (!G.nvrtc) Rf_error("cannot open NVRTC library '%s'", CHAR(STRING_ELT(nvrtc_path, 0)));
    LOAD(G.cuda, cuInit, "cuInit");
    LOAD(G.cuda, cuDeviceGet, "cuDeviceGet");
    LOAD(G.cuda, cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LOAD(G.cuda, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    LOAD(G.cuda, cuCtxSetCurrent, "cuCtxSetCurrent");
    LOAD(G.cuda, cuCtxSynchronize, "cuCtxSynchronize");
    LOAD(G.cuda, cuModuleLoadData, "cuModuleLoadData");
    LOAD(G.cuda, cuModuleUnload, "cuModuleUnload");
    LOAD(G.cuda, cuModuleGetFunction, "cuModuleGetFunction");
    LOAD(G.cuda, cuModuleGetGlobal, "cuModuleGetGlobal_v2");
    LOAD(G.cuda, cuMemAlloc, "cuMemAlloc_v2");
    LOAD(G.cuda, cuMemFree, "cuMemFree_v2");
    LOAD(G.cuda, cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    LOAD(G.cuda, cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LOAD(G.cuda, cuMemsetD8, "cuMemsetD8_v2");
    LOAD(G.cuda, cuLaunchKernel, "cuLaunchKernel");
    LOAD(G.cuda, cuGetErrorString, "cuGetErrorString");
    LOAD(G.cuda, cuCtxGetLimit, "cuCtxGetLimit");
    LOAD(G.cuda, cuCtxSetLimit, "cuCtxSetLimit");
    LOAD(G.cuda, cuDeviceGetName, "cuDeviceGetName");
    LOAD(G.cuda, cuDeviceTotalMem, "cuDeviceTotalMem_v2");
    LOAD(G.nvrtc, nvrtcVersion, "nvrtcVersion");
    LOAD(G.nvrtc, nvrtcCreateProgram, "nvrtcCreateProgram");
    LOAD(G.nvrtc, nvrtcCompileProgram, "nvrtcCompileProgram");
    LOAD(G.nvrtc, nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize");
    LOAD(G.nvrtc, nvrtcGetProgramLog, "nvrtcGetProgramLog");
    LOAD(G.nvrtc, nvrtcGetCUBINSize, "nvrtcGetCUBINSize");
    LOAD(G.nvrtc, nvrtcGetCUBIN, "nvrtcGetCUBIN");
    LOAD(G.nvrtc, nvrtcGetPTXSize, "nvrtcGetPTXSize");
    LOAD(G.nvrtc, nvrtcGetPTX, "nvrtcGetPTX");
    LOAD(G.nvrtc, nvrtcDestroyProgram, "nvrtcDestroyProgram");
    LOAD(G.nvrtc, nvrtcGetErrorString, "nvrtcGetErrorString");
    cu_check(G.cuInit(0), "cuInit");
    cu_check(G.cuDeviceGet(&G.dev, Rf_asInteger(device)), "cuDeviceGet");
    cu_check(G.cuDevicePrimaryCtxRetain(&G.ctx, G.dev), "cuDevicePrimaryCtxRetain");
    cu_check(G.cuDeviceGetAttribute(&G.major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, G.dev), "attr");
    cu_check(G.cuDeviceGetAttribute(&G.minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, G.dev), "attr");
    G.ready = 1;
  }
  cu_check(G.cuCtxSetCurrent(G.ctx), "cuCtxSetCurrent");
  int vmaj = 0, vmin = 0;
  G.nvrtcVersion(&vmaj, &vmin);
  SEXP out = PROTECT(Rf_allocVector(INTSXP, 4));
  INTEGER(out)[0] = G.major; INTEGER(out)[1] = G.minor;
  INTEGER(out)[2] = vmaj; INTEGER(out)[3] = vmin;
  UNPROTECT(1);
  return out;
}

static void module_finalizer(SEXP ptr) {
  CUmodule m = (CUmodule) R_ExternalPtrAddr(ptr);
  if (m && G.ready) {
    G.cuCtxSetCurrent(G.ctx);
    G.cuModuleUnload(m);
  }
  R_ClearExternalPtr(ptr);
}

/* egpu_compile(source, options) -> raw vector with the compiled image.
 * If an option selects a real architecture (=sm_XY), a CUBIN is produced; otherwise PTX. */
SEXP egpu_compile(SEXP source, SEXP options) {
  if (!G.ready) Rf_error("CUDA bridge not initialised");
  cu_check(G.cuCtxSetCurrent(G.ctx), "cuCtxSetCurrent");
  int nopt = Rf_length(options), cubin = 0;
  const char **opts = (const char **) R_alloc(nopt > 0 ? nopt : 1, sizeof(char *));
  for (int i = 0; i < nopt; i++) {
    opts[i] = CHAR(STRING_ELT(options, i));
    if (strstr(opts[i], "=sm_") != NULL) cubin = 1;
  }
  nvrtcProgram prog;
  nvrtcResult r = G.nvrtcCreateProgram(&prog, CHAR(STRING_ELT(source, 0)), "egagpu.cu", 0, NULL, NULL);
  if (r != 0) Rf_error("nvrtcCreateProgram failed: %s", G.nvrtcGetErrorString(r));
  r = G.nvrtcCompileProgram(prog, nopt, opts);
  if (r != 0) {
    size_t ls = 0;
    G.nvrtcGetProgramLogSize(prog, &ls);
    char *log = (char *) R_alloc(ls + 1, 1);
    G.nvrtcGetProgramLog(prog, log);
    log[ls] = 0;
    G.nvrtcDestroyProgram(&prog);
    Rf_error("NVRTC compilation failed (%s):\n%s", G.nvrtcGetErrorString(r), log);
  }
  size_t sz = 0;
  char *img;
  if (cubin) {
    G.nvrtcGetCUBINSize(prog, &sz);
    img = (char *) R_alloc(sz, 1);
    G.nvrtcGetCUBIN(prog, img);
  } else {
    G.nvrtcGetPTXSize(prog, &sz);
    img = (char *) R_alloc(sz, 1);
    G.nvrtcGetPTX(prog, img);
  }
  G.nvrtcDestroyProgram(&prog);
  SEXP out = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t) sz));
  memcpy(RAW(out), img, sz);
  UNPROTECT(1);
  return out;
}

/* egpu_load(image) -> external pointer to a CUmodule loaded from a CUBIN/PTX image */
SEXP egpu_load(SEXP image) {
  if (!G.ready) Rf_error("CUDA bridge not initialised");
  cu_check(G.cuCtxSetCurrent(G.ctx), "cuCtxSetCurrent");
  CUmodule mod;
  cu_check(G.cuModuleLoadData(&mod, RAW(image)), "cuModuleLoadData");
  SEXP ptr = PROTECT(R_MakeExternalPtr(mod, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(ptr, module_finalizer, TRUE);
  UNPROTECT(1);
  return ptr;
}

/* Argument kinds for egpu_launch */
enum { K_DBL = 0, K_INT = 1, K_DBL_SCALAR = 2, K_INT_SCALAR = 3, K_DBL_SCRATCH = 4, K_INT_SCRATCH = 5 };

/* egpu_launch(module, name, args, kinds, out, nthreads, block, ws)
 * args  : list of numeric/integer vectors (for scratch kinds: a length)
 * kinds : integer codes (see enum)
 * out   : logical; buffers flagged TRUE are copied back and returned
 * ws    : NULL, or c(index, stride): the scratch argument `index` (1-based) is
 *         bound as the per-thread workspace of modules compiled with
 *         EGK_GPU_WORKSPACE (device globals egk_g_ws, egk_g_ws_stride), each
 *         thread owning `stride` bytes of it
 * Returns a list with the copied-back buffers (NULL elsewhere). */
SEXP egpu_launch(SEXP module, SEXP name, SEXP args, SEXP kinds, SEXP out,
                 SEXP nthreads, SEXP block, SEXP ws) {
  if (!G.ready) Rf_error("CUDA bridge not initialised");
  cu_check(G.cuCtxSetCurrent(G.ctx), "cuCtxSetCurrent");
  CUmodule mod = (CUmodule) R_ExternalPtrAddr(module);
  if (!mod) Rf_error("invalid (unloaded) CUDA module");
  CUfunction fn;
  cu_check(G.cuModuleGetFunction(&fn, mod, CHAR(STRING_ELT(name, 0))), "cuModuleGetFunction");
  int na = Rf_length(args);
  CUdeviceptr *dptr = (CUdeviceptr *) R_alloc(na, sizeof(CUdeviceptr));
  size_t *bytes = (size_t *) R_alloc(na, sizeof(size_t));
  int *ival = (int *) R_alloc(na, sizeof(int));
  double *dval = (double *) R_alloc(na, sizeof(double));
  void **params = (void **) R_alloc(na, sizeof(void *));
  int *kind = INTEGER(kinds);
  for (int i = 0; i < na; i++) { dptr[i] = 0; bytes[i] = 0; }
  int failed = 0;
  CUresult err = 0;
  const char *where = "";
  for (int i = 0; i < na && !failed; i++) {
    SEXP a = VECTOR_ELT(args, i);
    switch (kind[i]) {
    case K_DBL:
    case K_INT: {
      size_t len = (size_t) XLENGTH(a);
      size_t el = kind[i] == K_DBL ? sizeof(double) : sizeof(int);
      bytes[i] = len * el;
      if (bytes[i] == 0) bytes[i] = el;
      if ((err = G.cuMemAlloc(&dptr[i], bytes[i])) != 0) { failed = 1; where = "cuMemAlloc"; break; }
      if (len > 0) {
        const void *src = kind[i] == K_DBL ? (const void *) REAL(a) : (const void *) INTEGER(a);
        if ((err = G.cuMemcpyHtoD(dptr[i], src, len * el)) != 0) { failed = 1; where = "cuMemcpyHtoD"; break; }
      }
      params[i] = &dptr[i];
      break;
    }
    case K_DBL_SCRATCH:
    case K_INT_SCRATCH: {
      double len = Rf_asReal(a);
      size_t el = kind[i] == K_DBL_SCRATCH ? sizeof(double) : sizeof(int);
      bytes[i] = (size_t) len * el;
      if (bytes[i] == 0) bytes[i] = el;
      if ((err = G.cuMemAlloc(&dptr[i], bytes[i])) != 0) { failed = 1; where = "cuMemAlloc"; break; }
      if ((err = G.cuMemsetD8(dptr[i], 0, bytes[i])) != 0) { failed = 1; where = "cuMemsetD8"; break; }
      params[i] = &dptr[i];
      break;
    }
    case K_DBL_SCALAR:
      dval[i] = Rf_asReal(a);
      params[i] = &dval[i];
      break;
    case K_INT_SCALAR:
      ival[i] = Rf_asInteger(a);
      params[i] = &ival[i];
      break;
    default:
      failed = 1; where = "argument kind";
    }
  }
  if (!failed && !Rf_isNull(ws)) {
    int wi = (int) REAL(ws)[0] - 1;
    unsigned long long stride = (unsigned long long) REAL(ws)[1];
    CUdeviceptr g;
    size_t gsz;
    if (wi < 0 || wi >= na || !dptr[wi]) { failed = 1; where = "workspace argument"; }
    else if ((err = G.cuModuleGetGlobal(&g, &gsz, mod, "egk_g_ws")) != 0 ||
             (err = G.cuMemcpyHtoD(g, &dptr[wi], sizeof(CUdeviceptr))) != 0 ||
             (err = G.cuModuleGetGlobal(&g, &gsz, mod, "egk_g_ws_stride")) != 0 ||
             (err = G.cuMemcpyHtoD(g, &stride, sizeof(stride))) != 0) {
      failed = 1; where = "binding the kernel workspace";
    }
  }
  SEXP res = PROTECT(Rf_allocVector(VECSXP, na));
  if (!failed) {
    int nt = Rf_asInteger(nthreads), bs = Rf_asInteger(block);
    unsigned int grid = (unsigned int) ((nt + bs - 1) / bs);
    if (grid == 0) grid = 1;
    if ((err = G.cuLaunchKernel(fn, grid, 1, 1, (unsigned) bs, 1, 1, 0, NULL, params, NULL)) != 0) {
      failed = 1; where = "cuLaunchKernel";
    } else if ((err = G.cuCtxSynchronize()) != 0) {
      failed = 1; where = "kernel execution (cuCtxSynchronize)";
    }
  }
  for (int i = 0; i < na && !failed; i++) {
    if (!LOGICAL(out)[i]) continue;
    if (kind[i] == K_DBL || kind[i] == K_DBL_SCRATCH || kind[i] == K_INT || kind[i] == K_INT_SCRATCH) {
      int isd = kind[i] == K_DBL || kind[i] == K_DBL_SCRATCH;
      size_t el = isd ? sizeof(double) : sizeof(int);
      R_xlen_t len = (R_xlen_t) (bytes[i] / el);
      if (kind[i] == K_DBL || kind[i] == K_INT) len = XLENGTH(VECTOR_ELT(args, i));
      SEXP v = Rf_allocVector(isd ? REALSXP : INTSXP, len);
      SET_VECTOR_ELT(res, i, v);
      if (len > 0) {
        void *dst = isd ? (void *) REAL(v) : (void *) INTEGER(v);
        if ((err = G.cuMemcpyDtoH(dst, dptr[i], (size_t) len * el)) != 0) { failed = 1; where = "cuMemcpyDtoH"; }
      }
    }
  }
  for (int i = 0; i < na; i++) if (dptr[i]) G.cuMemFree(dptr[i]);
  UNPROTECT(1);
  if (failed) {
    const char *msg = "unknown";
    if (G.cuGetErrorString && err) G.cuGetErrorString(err, &msg);
    Rf_error("CUDA failure at %s: %d (%s)", where, err, msg);
  }
  return res;
}

/* Thread stack size per GPU thread (bytes); kernels keep small matrices in local memory. */
SEXP egpu_set_stack(SEXP bytes) {
  if (!G.ready) Rf_error("CUDA bridge not initialised");
  cu_check(G.cuCtxSetCurrent(G.ctx), "cuCtxSetCurrent");
  cu_check(G.cuCtxSetLimit(0 /* CU_LIMIT_STACK_SIZE */, (size_t) Rf_asReal(bytes)), "cuCtxSetLimit");
  size_t v = 0;
  G.cuCtxGetLimit(&v, 0);
  return Rf_ScalarReal((double) v);
}

/* egpu_device_info() -> list(name, cc = c(major, minor), sm, clock_khz,
 * fp32_fp64_ratio, memory) of the initialised device, for dispatch: the
 * driver's single-to-double performance ratio is 2 on A100/H100-class parts
 * and 32 or 64 on GeForce cards. */
SEXP egpu_device_info(void) {
  if (!G.ready) Rf_error("CUDA bridge not initialised");
  char name[256] = {0};
  int sm = 0, clk = 0, ratio = 0;
  size_t mem = 0;
  G.cuDeviceGetName(name, 255, G.dev);
  G.cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, G.dev);
  G.cuDeviceGetAttribute(&clk, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, G.dev);
  if (G.cuDeviceGetAttribute(&ratio, CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO, G.dev) != 0) ratio = NA_INTEGER;
  G.cuDeviceTotalMem(&mem, G.dev);
  SEXP out = PROTECT(Rf_allocVector(VECSXP, 6)), nm = PROTECT(Rf_allocVector(STRSXP, 6));
  SET_VECTOR_ELT(out, 0, Rf_mkString(name));
  SEXP cc = Rf_allocVector(INTSXP, 2);
  SET_VECTOR_ELT(out, 1, cc);
  INTEGER(cc)[0] = G.major; INTEGER(cc)[1] = G.minor;
  SET_VECTOR_ELT(out, 2, Rf_ScalarInteger(sm));
  SET_VECTOR_ELT(out, 3, Rf_ScalarInteger(clk));
  SET_VECTOR_ELT(out, 4, Rf_ScalarInteger(ratio));
  SET_VECTOR_ELT(out, 5, Rf_ScalarReal((double) mem));
  const char *n[6] = {"name", "cc", "sm", "clock_khz", "fp32_fp64_ratio", "memory"};
  for (int i = 0; i < 6; i++) SET_STRING_ELT(nm, i, Rf_mkChar(n[i]));
  Rf_setAttrib(out, R_NamesSymbol, nm);
  UNPROTECT(2);
  return out;
}

/* ---- C-level access for worker threads (no R API; return CUDA codes) ----- */
int egpu_c_ready(void) { return G.ready; }
int egpu_c_bind(void) { return G.ready ? G.cuCtxSetCurrent(G.ctx) : -1; }
int egpu_c_alloc(unsigned long long *d, size_t bytes) { return G.cuMemAlloc((CUdeviceptr *) d, bytes ? bytes : 8); }
int egpu_c_free(unsigned long long d) { return d ? G.cuMemFree((CUdeviceptr) d) : 0; }
int egpu_c_htod(unsigned long long d, const void *src, size_t bytes) {
  return bytes ? G.cuMemcpyHtoD((CUdeviceptr) d, src, bytes) : 0;
}
int egpu_c_dtoh(void *dst, unsigned long long d, size_t bytes) {
  return bytes ? G.cuMemcpyDtoH(dst, (CUdeviceptr) d, bytes) : 0;
}
int egpu_c_launch(void *fn, unsigned int grid, unsigned int block, void **params) {
  int r = G.cuLaunchKernel((CUfunction) fn, grid ? grid : 1, 1, 1, block, 1, 1, 0, NULL, params, NULL);
  return r ? r : G.cuCtxSynchronize();
}
const char *egpu_c_errstr(int r) {
  const char *msg = "unknown";
  if (G.cuGetErrorString) G.cuGetErrorString(r, &msg);
  return msg;
}
/* CUfunction of a loaded module (main thread) */
void *egpu_c_function(SEXP module, const char *name) {
  if (!G.ready) Rf_error("CUDA bridge not initialised");
  cu_check(G.cuCtxSetCurrent(G.ctx), "cuCtxSetCurrent");
  CUmodule mod = (CUmodule) R_ExternalPtrAddr(module);
  if (!mod) Rf_error("invalid (unloaded) CUDA module");
  CUfunction fn;
  cu_check(G.cuModuleGetFunction(&fn, mod, name), "cuModuleGetFunction");
  return fn;
}
