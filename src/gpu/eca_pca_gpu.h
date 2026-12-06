/* The GPU engine (DESIGN v2 §5), libeca_pca_gpu.so: a C ABI so that the package can dlopen it only when a call goes
   to the GPU (import eca_pca never loads CUDA). Built by tools/build-gpu.sh; src/dispatch.cpp loads it. */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* The shapes the engine takes: EPG_EXTRA more eigenvectors than k from the fp32 eigensolver, so 2 (k + EPG_EXTRA) <=
   g; g <= EPG_G_MAX (DESIGN v2 §3.1 G_GPU_MAX; gene numbers fit u16). */
#define EPG_EXTRA 16
#define EPG_G_MAX 4096

/* The PCA of Xh centred by mu: out (n x k float32, row-major) = (Xh - 1 mu^T) V, V the top k eigenvectors of
   (Xh - 1 mu^T)^T (Xh - 1 mu^T) / (n - 1), signs by rule A. Xh: n x g compact CSR (int64 row pointers, ptr[0] = 0;
   u16 gene numbers; float32 values), mu its column means (fp64), cnt its nonzeros per column. Host arrays may be
   pageable (registered for the call) or from epg_host_alloc (copied as they are). Returns 0; 2 with a message in err
   when a device allocation fails, which happens before any work (all device memory is taken first): the caller may
   run the call on the CPU; or 1 with a message in err (any other CUDA / cuBLAS / cuSOLVER error: the caller raises). */
int epg_pca(int64_t n, int64_t g, const int64_t* ptr, const uint16_t* idx, const float* val, const double* mu,
            const int64_t* cnt, int k, float* out, char* err, int errlen);

/* 0 when the device can take work now and has `bytes` free (creates the context, stream and handles on the first
   call); 1 with the reason when it cannot, e.g. held by another process in exclusive-process mode (Sherlock's GPUs)
   or its memory held elsewhere (a cupy / RMM pool of this process): the caller runs on the CPU instead. Checked
   before every call routed to the GPU. */
int epg_ready(int64_t bytes, char* err, int errlen);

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
