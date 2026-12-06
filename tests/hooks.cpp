// Test hooks, not shipped: the kernels of src/kern.hpp and the solver of src/engine.cpp behind a C ABI for the tests
// (ctypes). Built by tools/build-dev.sh into build/libhooks.so with dispatch.o (call ep_init() first: it binds numpy's
// OpenBLAS). engine.cpp is included, not linked, to reach the functions in its anonymous namespace.
#include <chrono>
#include <cstdio>
#include <xmmintrin.h>

#include "engine.cpp"

using namespace kern;
#define EXPORT extern "C" __attribute__((visibility("default")))

template <class T>
static Arr<T> copy(const void* src, i64 m) {
    Arr<T> a = alloc<T>(m);
    std::memcpy(a.get(), src, sizeof(T) * m);
    return a;
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Y = Xc V (K2) and Z = Xc^T W (K3), B = 16, on T threads; secs[0..1] = best of reps for each.
template <class T>
static void op(i64 n, i64 g, const i64* ptr, const int32_t* idx, const void* val, const double* mu, const void* V,
               const void* W, void* Y, double* Z, int threads, int reps, double* secs) {
    Csr<T> X;
    X.n = n, X.g = g, X.nnz = ptr[n];
    X.ptr = copy<i64>(ptr, n + 1), X.beg = copy<i64>(ptr, n);
    if (use16(g, sizeof(T))) {  // gene numbers -> byte offsets, as K1
        X.i16 = alloc<uint16_t>(X.nnz);
        for (i64 q = 0; q < X.nnz; ++q) X.i16[q] = (uint16_t)(idx[q] * BW * (i64)sizeof(T) / 8);
    } else {
        X.idx = copy<int32_t>(idx, X.nnz);
        for (i64 q = 0; q < X.nnz; ++q) X.idx[q] *= BW * (int32_t)sizeof(T);
    }
    X.val = copy<T>(val, X.nnz);
    X.mu = copy<double>(mu, g);
    auto Vb = copy<T>(V, g * 16), Wb = copy<T>(W, n * 16);
    auto Yb = alloc<T>(n * 16);
    const Chunks C = make_chunks(n, g, ptr, 16);
    auto part = alloc<T>(C.count() * g * 16);
    auto ps = alloc<double>(C.count() * 16);
    Pool pool(threads);
    secs[0] = secs[1] = 1e30;
    for (int r = 0; r < reps; ++r) {
        double t = now();
        xv<T, 16>(X, Vb.get(), Yb.get(), pool);
        secs[0] = std::min(secs[0], now() - t);
        t = now();
        xtw<T, 16>(X, C, Wb.get(), part.get(), ps.get(), Z, pool);
        secs[1] = std::min(secs[1], now() - t);
    }
    std::memcpy(Y, Yb.get(), sizeof(T) * n * 16);
}

EXPORT void t_op(int f64, int64_t n, int64_t g, const int64_t* ptr, const int32_t* idx, const void* val,
                 const double* mu, const void* V, const void* W, void* Y, double* Z, int threads, int reps,
                 double* secs) {
    (f64 ? op<double> : op<float>)(n, g, ptr, idx, val, mu, V, W, Y, Z, threads, reps, secs);
}

// The K3 chunks of an n x g CSR with row pointers ptr (n + 1): their count; bounds (count + 1) if cap allows.
EXPORT int64_t t_chunks(int64_t n, int64_t g, const int64_t* ptr, int64_t* bounds, int64_t cap) {
    const Chunks C = make_chunks(n, g, ptr, 16);
    if (C.count() + 1 <= cap) std::copy(C.b.begin(), C.b.end(), bounds);
    return C.count();
}

// K1 (prep): float for pca, double for pcs (the engine uses either for either mode: double on the dense route).
// Returns 0, ep::NONCANONICAL, or ep::VALUE with the message in err. Copies Xh into ptr (n+1), idx / val (capacity
// cap; the rows compacted), mu (g); info = {nnz, s2, g}; secs = K1's wall.
template <class T>
static int prep_into(const ep::In& in, int mode, int threads, int64_t* optr, int32_t* oidx, void* oval, double* omu,
                     int64_t cap, int64_t* info, double* secs) {
    Pool pool(threads);
    Csr<T> X;
    const double t = now();
    if (!prep(in, mode, pool, X)) return ep::NONCANONICAL;
    *secs = now() - t;
    info[0] = X.nnz, info[1] = X.s2, info[2] = X.g;
    if (X.nnz > cap) return ep::RUNTIME;
    std::memcpy(optr, X.ptr.get(), sizeof(i64) * (X.n + 1));
    for (i64 r = 0; r < X.n; ++r) {
        const i64 len = X.ptr[r + 1] - X.ptr[r];
        for (i64 q = X.beg[r]; q < X.beg[r] + len; ++q)
            oidx[X.ptr[r] + q - X.beg[r]] = (int32_t)((X.i16 ? 8 * (i64)X.i16[q] : X.idx[q]) / (BW * (i64)sizeof(T)));
        std::memcpy((T*)oval + X.ptr[r], X.val.get() + X.beg[r], sizeof(T) * len);
    }
    std::memcpy(omu, X.mu.get(), sizeof(double) * X.g);
    return ep::OK;
}

EXPORT int t_prep(int64_t n, int64_t G, int64_t nnz, const void* ptr, int ptr64, const void* idx, int idx64,
                  const void* val, int val64, const uint8_t* keep, int mode, int threads, int64_t* optr, int32_t* oidx,
                  void* oval, double* omu, int64_t cap, int64_t* info, double* secs, char* err, int errlen) {
    const ep::In in{n, G, nnz, ptr, idx, val, ptr64, idx64, val64, keep};
    try {
        return (mode == ep::PCA ? prep_into<float> : prep_into<double>)(in, mode, threads, optr, oidx, oval, omu, cap,
                                                                          info, secs);
    } catch (const std::exception& e) {
        std::snprintf(err, errlen, "%s", e.what());
        return ep::VALUE;
    }
}

// lanczos() as the engine calls it, on a dense symmetric C (dim x dim, fp64; C Q by dgemm), with the fp64 route's
// thresholds (pcs(scale=False): eta 1e-13, residual floor 1e-12), Delta_max from the cost model for nnz_model. theta
// (k), V (dim x k row-major); info = {A, checks, restarts, capped}; res = the last residual estimate. OpenBLAS pinned
// to 1 thread and MXCSR IEEE, as ep_run does.
EXPORT int t_lanczos(int64_t dim, const double* C, int k, int64_t nnz_model, int threads, double* theta, double* V,
                     int64_t* info, double* res, char* err, int errlen) {
    const int prev = ep::blas.get_threads();
    ep::blas.set_threads(1);
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(0x1f80);
    int rc = 0;
    try {
        Pool pool(threads);
        auto apply = [&](const double* Q, i64 ld, double* W) {  // W^T (B x dim) = Q^T C
            const i64 b = B, d = dim;
            const double one = 1, zero = 0;
            ep::blas.dgemm("N", "N", &b, &d, &d, &one, Q, &ld, C, &d, &zero, W, &b, 1, 1);
        };
        const Plan P = choose(dim, dim, k);
        Eig e = lanczos(apply, dim, k, P.m_max, P.p, 1e-13, 1e-12, check_gap(dim, nnz_model, P.m_max, P.p),
                        pool);
        std::copy(e.theta.begin(), e.theta.end(), theta);
        std::memcpy(V, e.V.get(), sizeof(double) * dim * k);
        info[0] = e.A, info[1] = e.checks, info[2] = e.restarts, info[3] = e.capped;
        *res = e.r;
    } catch (const std::exception& e) {
        std::snprintf(err, errlen, "%s", e.what());
        rc = 1;
    }
    _mm_setcsr(csr);
    ep::blas.set_threads(prev);
    return rc;
}

// ep_run with the route forced (dense 1: dense_small, 0: lanczos), for measuring M_DENSE (DESIGN v2 §8 step 6).
EXPORT int t_run_route(int64_t n, int64_t G, int64_t nnz, const void* ptr, int ptr64, const void* idx, int idx64,
                       const void* val, int val64, const uint8_t* keep, int k, int mode, int threads, int dense,
                       float* out, char* err, int errlen) {
    const ep::In in{n, G, nnz, ptr, idx, val, ptr64, idx64, val64, keep};
    const int prev = ep::blas.get_threads();
    ep::blas.set_threads(1);
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(0x1f80);
    int rc;
    try {
        i64 g = 0;
        for (i64 j = 0; j < G; ++j) g += keep[j] != 0;
        Pool pool(threads);
        Plan P = choose(n, g, k);
        P.dense = dense;
        rc = dense || mode == ep::PCS ? solve<double>(in, k, mode, P, false, pool, out, err, errlen)  // as ep::run
                                      : solve<float>(in, k, mode, P, false, pool, out, err, errlen);
    } catch (const std::exception& e) {
        std::snprintf(err, errlen, "%s", e.what());
        rc = ep::RUNTIME;
    }
    _mm_setcsr(csr);
    ep::blas.set_threads(prev);
    return rc;
}

// The calling thread's MXCSR, set to csr if csr >= 0; returns the value before (T1-FTZ in tests/test_threads.py).
EXPORT unsigned t_mxcsr(int csr) {
    const unsigned old = _mm_getcsr();
    if (csr >= 0) _mm_setcsr((unsigned)csr);
    return old;
}
