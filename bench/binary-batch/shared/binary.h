#include <stdatomic.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef _OPENMP
#include <omp.h>
#endif
extern double polychoric(const Rbyte*, int, int, int, int, double,
                         const double*, const double*, const bool*);
typedef struct { _Atomic uint64_t key; double value; } Entry;
enum { SLOTS = 131072 };

// For complete 1/2 data and fixed n, three counts identify the ordered table.
// Reuse only exact matches within this call. A collision causes recomputation.
static void binary_matrix(const Rbyte *x, int n, int p, double *out,
                          Entry *cache, uint64_t *bits)
{
  int words = (n + 63) / 64;
  double sum[p], sq[p];
  bool missing[p];
  int ones[p];
  for (int i=0; i<p; i++) {
    int count=0;
    for (int w=0; w<words; w++) {
      uint64_t mask=0;
      for (int j=0; j<64 && 64*w+j<n; j++)
        mask |= (uint64_t)(x[i*n+64*w+j]-1) << j;
      bits[i*words+w]=mask;
      count += __builtin_popcountll(mask);
    }
    ones[i]=count;
    sum[i]=n+count;
    sq[i]=n+3*count;
    missing[i]=false;
    out[i*p+i]=1;
  }
  for (int i=0;i<p;i++) for (int j=i+1;j<p;j++) {
    int both=0;
    for (int w=0;w<words;w++)
      both+=__builtin_popcountll(bits[i*words+w]&bits[j*words+w]);
    uint64_t k=((uint64_t)ones[i]<<32)|((uint64_t)ones[j]<<16)|(unsigned)both;
    size_t slot=(k*UINT64_C(11400714819323198485))>>47;
    double value=0;
    for (int probe=0;;probe++) {
      Entry *e=&cache[(slot+probe)&(SLOTS-1)];
      uint64_t key=atomic_load_explicit(&e->key,memory_order_acquire);
      if (key==k) { value=e->value; break; }
      if (!key && atomic_compare_exchange_strong_explicit(&e->key,&key,UINT64_MAX,
                       memory_order_relaxed,memory_order_relaxed)) {
        value=polychoric(x,n,i,j,0,0.0,sum,sq,missing);
        e->value=value;
        atomic_store_explicit(&e->key,k,memory_order_release);
        break;
      }
      if (probe==5 || key==UINT64_MAX) {
        value=polychoric(x,n,i,j,0,0.0,sum,sq,missing);
        break;
      }
    }
    out[i*p+j]=out[j*p+i]=value;
  }
}
