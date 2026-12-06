// Test hooks, not shipped: the kernels of src/kern.hpp behind a C ABI for tests/test_kern.py (ctypes).
// Built by tools/build-dev.sh into build/libhooks.so.
#include <chrono>

#include "kern.hpp"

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
    X.ptr = copy<i64>(ptr, n + 1), X.idx = copy<int32_t>(idx, X.nnz), X.val = copy<T>(val, X.nnz);
    X.mu = copy<double>(mu, g);
    auto Vb = copy<T>(V, g * 16), Wb = copy<T>(W, n * 16);
    auto Yb = alloc<T>(n * 16);
    const Chunks C = make_chunks(n, g, X.nnz, 16);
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

EXPORT int64_t t_chunks(int64_t n, int64_t g, int64_t nnz) { return make_chunks(n, g, nnz, 16).count(); }
