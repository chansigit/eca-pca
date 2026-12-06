// What the engine (engine.cpp, built for x86-64-v3) and dispatch.cpp (baseline x86-64: the CPU check, numpy's
// OpenBLAS, the C ABI the binding calls) share.
#pragma once
#include <cstddef>
#include <cstdint>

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
};
enum Mode { PCA = 0, PCS_SCALE = 1, PCS = 2 };
// RUNTIME / VALUE: the binding raises RuntimeError / ValueError with err. NONCANONICAL: the indices of some row are
// not strictly increasing (unsorted or duplicates); the caller sorts and sums duplicates, then calls again. WARN: out
// is the result, err a warning for the caller (the solver stopped at its application cap, DESIGN v2 §1.3).
enum Rc { OK = 0, RUNTIME = 1, VALUE = 2, NONCANONICAL = 3, WARN = 4 };

// out: n x k float32, row-major. T threads. Returns an Rc, with a message in err when not OK.
int run(const In& in, int k, int mode, int T, float* out, char* err, int errlen);
}  // namespace ep
