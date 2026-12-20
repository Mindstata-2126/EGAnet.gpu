/* Monotonic clock in seconds (selftest timings must not jump with the wall
   clock, which happens e.g. under WSL after a host sleep). */
#if defined(_WIN32)
#include <windows.h>
#else
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#endif
#include <R.h>
#include <Rinternals.h>

SEXP egk_mono_time(void) {
#if defined(_WIN32)
  LARGE_INTEGER f, c;
  QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
  return Rf_ScalarReal((double) c.QuadPart / (double) f.QuadPart);
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return Rf_ScalarReal((double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec);
#endif
}
