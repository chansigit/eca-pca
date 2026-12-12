/* eca-pca's C entry points, for callers that load the engine directly (eca-olap) instead of importing eca_pca.

   The engine without Python: eca_pca/libeca_pca.so (x86-64-v3), or eca_pca/libeca_pca_v4.so where its ep_init accepts
   the CPU (AVX512-FP16, Sapphire Rapids and later); dlopen one (or link it) and call these. The Python modules
   _core.abi3.so / _core_v4.abi3.so export the same functions but need libpython. Each library has its own copy of
   everything (linked -Bsymbolic), so several may be loaded. numpy's OpenBLAS (libscipy_openblas64_ from numpy's PyPI
   wheel, numpy.libs/) must be loaded in the process before ep_init: the engine calls it (ep_init finds it among the
   loaded libraries). The GPU route loads libeca_pca_gpu.so from the engine library's directory.

   Bits: the same for any thread count on one machine; not across CPU models, or between the CPU and the GPU route.
   Calls in one process must not overlap (OpenBLAS's thread count, set to 1 during a call, is process-wide). */
#ifndef ECA_PCA_CAPI_H
#define ECA_PCA_CAPI_H
#include <stdint.h>

#define ECA_PCA_VERSION "0.1.12"

#ifdef __cplusplus
extern "C" {
#endif

/* ECA_PCA_VERSION of the library (from 0.1.7; a library without the symbol is older). ep_run's signature changed in
   0.1.6 (dev, alloc, actx added); ep_run_rows exists from 0.1.7. */
const char* eca_pca_version(void);

/* NULL when ready, else why not. Call once, after numpy is loaded. */
const char* ep_init(void);

/* modes */
enum { EP_PCA = 0, EP_PCS_SCALE = 1, EP_PCS = 2, EP_PCA_GPU = 3 };
/* return codes; err (errlen bytes) has the message when not EP_OK. EP_NONCANONICAL: some row's indices are not strictly
   increasing (unsorted or duplicates): sort and sum duplicates, then call again. EP_WARN: out is the result, err a
   warning (the solver stopped at its application cap). EP_CPU (dev only): the GPU did not take the call; run it on
   the CPU from a host copy. */
enum { EP_OK = 0, EP_RUNTIME = 1, EP_VALUE = 2, EP_NONCANONICAL = 3, EP_WARN = 4, EP_CPU = 5 };

/* The PCA of the CSR X (n x G: ptr n + 1 entries, int64 if ptr64 else int32; idx and val nnz entries, idx int64 if
   idx64 else int32, val double if val64 else float). keep: G flags, the genes to use (EP_PCA: the HVGs, each scaled to
   unit variance and clipped at 10; EP_PCS*: all). out: n x k float32, row-major. threads >= 1. dev: X and out in CUDA
   device memory (EP_PCA_GPU only), device allocations through alloc(actx, bytes) if alloc is not NULL; host callers
   pass dev = 0, alloc = actx = NULL. */
int ep_run(int64_t n, int64_t G, int64_t nnz, const void* ptr, int ptr64, const void* idx, int idx64, const void* val,
           int val64, const uint8_t* keep, int k, int mode, int threads, float* out, int dev,
           void* (*alloc)(void*, int64_t), void* actx, char* err, int errlen);

/* ep_run on rows[0..n_rows) of X (n rows): strictly increasing row numbers in [0, n); NULL: every row. The bits of
   ep_run on a CSR of those rows, for any thread count; only those rows' entries are read and checked. Host memory
   only (EP_PCA_GPU may still run on the GPU). out: n_rows x k float32. From 0.1.7. */
int ep_run_rows(int64_t n, int64_t G, int64_t nnz, const void* ptr, int ptr64, const void* idx, int idx64,
                const void* val, int val64, const uint8_t* keep, const int64_t* rows, int64_t n_rows, int k, int mode,
                int threads, float* out, char* err, int errlen);

#ifdef __cplusplus
}
#endif
#endif
