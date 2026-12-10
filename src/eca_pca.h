// What the engine (engine.cpp, built for x86-64-v3) and dispatch.cpp (baseline x86-64: the CPU check, numpy's
// OpenBLAS, the C ABI the binding calls) share.
#pragma once
#include <cstddef>
#include <cstdint>

#include "gpu/eca_pca_gpu.h"

namespace ep {
using i64 = int64_t;

// numpy's OpenBLAS (scipy-openblas64: ILP64, symbols scipy_<name>64_), looked up at run time by dispatch.cpp.
// Fortran calling convention: everything by pointer; LAPACK's character arguments carry hidden size_t lengths.
// The engine calls it single-threaded only (dispatch.cpp sets its thread count to 1 for the call): multithreaded
// OpenBLAS changes bits with its thread count, and its own pool would fight ours.
struct Blas {
    void (*dgemm)(const char*, const char*, const i64*, const i64*, const i64*, const double*, const double*,
                  const i64*, const double*, const i64*, const double*, double*, const i64*, size_t, size_t);
    void (*dsyrk)(const char*, const char*, const i64*, const i64*, const double*, const double*, const i64*,
                  const double*, double*, const i64*, size_t, size_t);
    void (*dtrsm)(const char*, const char*, const char*, const char*, const i64*, const i64*, const double*,
                  const double*, const i64*, double*, const i64*, size_t, size_t, size_t, size_t);
    void (*dpotrf)(const char*, const i64*, double*, const i64*, i64*, size_t);
    void (*dsyevd)(const char*, const char*, const i64*, double*, const i64*, double*, double*, const i64*, i64*,
                   const i64*, i64*, size_t, size_t);
    void (*ssyevd)(const char*, const char*, const i64*, float*, const i64*, float*, float*, const i64*, i64*,
                   const i64*, i64*, size_t, size_t);  // the GPU engine's (epg_lapack)
    void (*dgeqp3)(const i64*, const i64*, double*, const i64*, i64*, double*, double*, const i64*, i64*);
    void (*dorgqr)(const i64*, const i64*, const i64*, double*, const i64*, const double*, double*, const i64*, i64*);
    int (*get_threads)();
    void (*set_threads)(int);
};
extern Blas blas;

// The input CSR as the caller holds it (no copy): indptr int32/int64, indices int32/int64, data float32/float64.
struct In {
    i64 n, G, nnz;  // nnz: the length of idx and val (ptr[n] may not exceed it)
    const void *ptr, *idx, *val;
    int ptr64, idx64, val64;
    const uint8_t* keep;  // G flags: the genes to use (pca: the HVGs; pcs: all)
    int dev;              // ptr, idx, val (and out) in device memory (pca_gpu on cupy's CSR): epg_pca_dev
    void* (*alloc)(void*, int64_t);  // dev: the caller's device allocator (or null), alloc(actx, bytes)
    void* actx;
    // ep_run_rows: X is rows[0..n) (strictly increasing, in [0, nsrc)) of the caller's CSR of nsrc rows; only those
    // rows are read. null: X is the caller's CSR (n rows).
    const int64_t* rows = nullptr;
    int64_t nsrc = 0;
};
enum Mode { PCA = 0, PCS_SCALE = 1, PCS = 2, PCA_GPU = 3 };  // PCA_GPU: pca, on the GPU if routed there

// The GPU engine, libeca_pca_gpu.so next to the binding, dlopened by dispatch.cpp on the first call routed to the GPU
// (never at import). gpu() is null, for the whole process, when the library or its CUDA libraries do not load or no
// device is usable: pca_gpu then runs on the CPU.
struct Gpu {
    decltype(&epg_pca2) pca;
    decltype(&epg_ready) ready;
    decltype(&epg_bytes) bytes;
    decltype(&epg_host_alloc) host_alloc;
    decltype(&epg_host_free) host_free;
    // the call in steps (null with a library that lacks them)
    decltype(&epg_open) open;
    decltype(&epg_put) put;
    decltype(&epg_run) run;
    decltype(&epg_close) close;
    decltype(&epg_put_slot) put_slot;  // null with a library that lacks them
    decltype(&epg_slot_wait) slot_wait;
    decltype(&epg_pca_dev) pca_dev;
    decltype(&epg_on_rows) on_rows;  // null with a library that lacks it
    int64_t mem;  // device 0's memory, bytes
    const char* why;  // why not, when unusable (for ECA_PCA_PROFILE)
};
const Gpu& gpu();
// RUNTIME / VALUE: the binding raises RuntimeError / ValueError with err. NONCANONICAL: the indices of some row are
// not strictly increasing (unsorted or duplicates); the caller sorts and sums duplicates, then calls again. WARN: out
// is the result, err a warning for the caller (the solver stopped at its application cap, DESIGN v2 §1.3).
// CPU (device input only): the GPU did not take the call; the caller runs it on the CPU from a host copy of X.
enum Rc { OK = 0, RUNTIME = 1, VALUE = 2, NONCANONICAL = 3, WARN = 4, CPU = 5 };

// out: n x k float32, row-major. T threads. Returns an Rc, with a message in err when not OK.
int run(const In& in, int k, int mode, int T, float* out, char* err, int errlen);
}  // namespace ep
