/* The GPU engine (DESIGN v2 §5), libeca_pca_gpu.so: a C ABI so that the package can dlopen it only when a call goes
   to the GPU (import eca_pca never loads CUDA). Built by tools/build-gpu.sh. */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* The PCA of Xh centred by mu: out (n x k float32, row-major) = (Xh - 1 mu^T) V, V the top k eigenvectors of
   (Xh - 1 mu^T)^T (Xh - 1 mu^T) / (n - 1), signs by rule A. Xh: n x g CSR as the host K1 leaves it (int64 row
   pointers, int32 gene numbers, float32 values), mu its column means (fp64). Needs 2 (k + 16) <= g. Host arrays may
   be pageable (registered for the call) or from epg_host_alloc (copied as they are). Returns 0, or 1 with a message
   in err (no device, CUDA / cuBLAS / cuSOLVER error, out of memory: the caller raises, it does not fall back). */
int epg_pca(int64_t n, int64_t g, const int64_t* ptr, const int32_t* idx, const float* val, const double* mu, int k,
            float* out, char* err, int errlen);

/* Total memory of device 0 in bytes; 0 when no device is usable (no driver, none visible). */
int64_t epg_device_memory(void);

/* Device bytes epg_pca allocates for this shape (cuSOLVER's workspace by LAPACK's bound): the routing check. */
int64_t epg_bytes(int64_t n, int64_t g, int64_t nnz, int k);

/* Page-locked host memory (cudaHostAlloc) for K1 to write Xh into, so that epg_pca copies it without registering;
   NULL on failure. */
void* epg_host_alloc(int64_t bytes);
void epg_host_free(void* p);

#ifdef __cplusplus
}
#endif
