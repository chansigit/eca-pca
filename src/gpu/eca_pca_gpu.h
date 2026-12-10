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

/* The PCA of the selected input, as pca(): out (n x k float32, row-major) = (Xh - 1 mu^T) V, V the top k eigenvectors
   of (Xh - 1 mu^T)^T (Xh - 1 mu^T) / (n - 1), signs by rule A, where Xh = clip((x - m) / sd, +-10) - clip(-m / sd,
   +-10) (scanpy's scale(max_value=10) less the value of a zero; genes in every row centred explicitly) and mu its
   column means: the gene statistics and Xh are computed here, from the entries K1 selected (n x g, int64 row pointers
   ptr of the compact layout, ptr[0] = 0). Those lie in K1's staging area, laid out like the input: nruns runs of
   (staging offset, compact offset, entries) in runs; u16 gene numbers at idx, values (float, double when val64) at
   val. lent: the staging area is page-locked (epg_host_alloc), else it is registered for the copy. S (n x k float32)
   goes to out; bounce: out is page-locked (epg_host_alloc), else it is registered for the copy. Returns 0; 2 with a
   message in err when a device allocation fails, which happens before any work (all device memory is taken first):
   the caller may run the call on the CPU; 3 when the input is invalid (squares beyond float64: the caller raises
   ValueError); or 1 with a message in err (any other CUDA / cuBLAS / cuSOLVER error: the caller raises). */
int epg_pca2(int64_t n, int64_t g, const int64_t* ptr, int64_t nruns, const int64_t* runs, const uint16_t* idx,
             const void* val, int val64, int lent, int k, float* out, int bounce, char* err, int errlen);

/* pca_gpu on a CSR already in device memory (cupy): indptr (n + 1, int32 or int64 by ptr64), indices and data (nnz
   each; int32/int64, float/double), device pointers on the engine's device; keep: G host flags. K1's selection runs
   on the device and yields the entries the host route would, so the same bits as epg_pca2 on that CSR copied to the
   host; out (n x k float32) is device memory. Waits for all work on the device first (the caller's that made X).
   Returns 0; 5 with the reason in err when the GPU does not take the call (fewer than min_nnz selected entries, more
   device memory than max_bytes or than is free, X on another device, no usable device): the caller runs it on the
   CPU; 2 when a device allocation fails (likewise); 4 when some row's indices are not strictly increasing (the
   caller sums duplicates and calls again); 3 with a message for invalid input; 1 for any other error. alloc (may be
   NULL: cudaMalloc, and the free memory checked): the device memory of the call, alloc(actx, bytes) -> a 256-byte
   aligned pointer or NULL, which the caller frees after the call returns. */
int epg_pca_dev(int64_t n, int64_t G, int64_t nnz, const void* ptr, int ptr64, const void* idx, int idx64,
                const void* val, int val64, const uint8_t* keep, int k, int64_t min_nnz, int64_t max_bytes,
                void* (*alloc)(void*, int64_t), void* actx, float* out, char* err, int errlen);

/* numpy's OpenBLAS dsyevd, ssyevd and dpotrf (scipy_<name>_64_), for the small dense problems on the host;
   dispatch.cpp passes them once, after loading the library and before any call. */
void epg_lapack(void* dsyevd, void* ssyevd, void* dpotrf);

/* The same call in steps, so that the entries go to the device while K1 still selects (pca_gpu with every gene kept):
   epg_open takes all device memory, with room for nnz entries, and returns a handle, or NULL with rc 2 (a device
   allocation failed: the caller may run on the CPU) or 1, and a message in err. epg_put copies len entries (u16 gene
   numbers at idx, values at val, both page-locked) to entry offset dst, asynchronously, from any thread; an error is
   kept for epg_run. epg_run is the rest of epg_pca2 (ptr the compact row pointers, at most nnz entries; the runs are
   only what was not put at its compact offset), returning as epg_pca2. epg_close waits for the copies epg_put queued
   and frees the handle, also after epg_run. */
void* epg_open(int64_t n, int64_t g, int64_t nnz, int k, int val64, int* rc, char* err, int errlen);
void epg_put(void* h, int64_t dst, const uint16_t* idx, const void* val, int64_t len);
int epg_run(void* h, const int64_t* ptr, int64_t nruns, const int64_t* runs, const uint16_t* idx, const void* val,
            float* out, int bounce, char* err, int errlen);
void epg_close(void* h);
/* epg_put from page-locked slot number `slot` of the caller's, recording the slot's event after the copy;
   epg_slot_wait(slot) returns once the slot's last copy is done (at once if it had none), so the caller may write it
   again. Errors are kept for epg_run, as epg_put's. */
void epg_put_slot(void* h, int64_t dst, const uint16_t* idx, const void* val, int64_t len, int slot);
void epg_slot_wait(void* h, int slot);
/* For the next epg_run or epg_pca2 on this thread with bounce (out page-locked) and scores past 32 MB: the scores go
   out in row chunks as the projection finishes them, and f(ctx, r0, r1) runs on this thread once rows [r0, r1) are
   in out, while the device projects and copies the rest. f = NULL clears it. */
void epg_on_rows(void (*f)(void* ctx, int64_t r0, int64_t r1), void* ctx);

/* 0 when the device can take work now and has `bytes` free (creates the context, stream and handles on the first
   call); 1 with the reason when it cannot, e.g. held by another process in exclusive-process mode (Sherlock's GPUs)
   or its memory held elsewhere (a cupy / RMM pool of this process): the caller runs on the CPU instead. Checked
   before every call routed to the GPU. */
int epg_ready(int64_t bytes, char* err, int errlen);

/* Total memory of device 0 in bytes; 0 when no device is usable (no driver, none visible). */
int64_t epg_device_memory(void);

/* Device bytes epg_pca2 allocates for this shape, plus a margin: the routing check. */
int64_t epg_bytes(int64_t n, int64_t g, int64_t nnz, int k, int val64);

/* Page-locked host memory (cudaHostAlloc) for K1's staging area and the scores, copied without registering; NULL on
   failure. */
void* epg_host_alloc(int64_t bytes);
void epg_host_free(void* p);

#ifdef __cplusplus
}
#endif
