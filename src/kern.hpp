// The sparse kernels of the CPU engine (DESIGN v2 §4.2), one source for both value types T: float (pca) and double
// (pcs). Thread-count invariance: every output element comes from one fixed sequence of operations, whichever thread
// runs it. Rows of X V are independent; X^T W is summed per fixed row chunk (make_chunks: a function of the data and
// B only) into the chunk's own accumulator, and the chunks are added in chunk order in fp64. No atomics, no
// reductions whose order depends on the schedule.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

#include "pool.hpp"

namespace kern {
using i64 = int64_t;

// 64-byte aligned, not zeroed. A 64 B row of V or Y that straddles two cache lines costs 20-40% per operator
// application (cpu.md §5.4, numpy's 16 B alignment).
struct Free {
    void operator()(void* p) const { std::free(p); }
};
template <class T>
using Arr = std::unique_ptr<T[], Free>;
template <class T>
Arr<T> alloc(i64 m) {
    void* p = std::aligned_alloc(64, ((size_t)std::max<i64>(m, 1) * sizeof(T) + 63) / 64 * 64);
    if (!p) throw std::bad_alloc();
    return Arr<T>((T*)p);
}

// The matrix the operator applies: Xh, n x g CSR (int32 gene numbers, values T), with mu its column means (fp64,
// the implicit centre: Xc = Xh - 1 mu^T). s2 = sum over rows of nnz_r^2.
template <class T>
struct Csr {
    i64 n = 0, g = 0, nnz = 0, s2 = 0;
    Arr<i64> ptr;
    Arr<int32_t> idx;
    Arr<T> val;
    Arr<double> mu;
};

// B columns of T as NV native vectors (GCC vector extension; unaligned-safe, the buffers are aligned anyway)
#ifdef __AVX512F__
constexpr size_t VBYTES = 64;
#else
constexpr size_t VBYTES = 32;
#endif
template <class T, int B>
struct Vec {
    static constexpr int VS = (int)std::min<size_t>(VBYTES, B * sizeof(T));
    typedef T v __attribute__((vector_size(VS), aligned(sizeof(T))));
    static constexpr int NV = (int)(B * sizeof(T) / VS);
};

// Row chunks of X^T W: runs of R = 256 rows holding about max(2^18, 8 g B) nonzeros (cpu.md §2.1). Chunk a is rows
// [a rows, (a+1) rows).
struct Chunks {
    i64 n, rows;
    i64 count() const { return (n + rows - 1) / rows; }
    i64 lo(i64 a) const { return std::min(n, a * rows); }
};
inline Chunks make_chunks(i64 n, i64 g, i64 nnz, int B) {
    const i64 R = 256, runs = std::max<i64>(1, (n + R - 1) / R);
    const double d = n > 0 ? (double)nnz / n : 0, want = d > 0 ? std::max<i64>(1 << 18, 8 * g * B) / (R * d) : runs;
    return Chunks{n, R * std::clamp<i64>(std::llround(std::min<double>(want, runs)), 1, runs)};
}

// K2. Y (n x B) = Xh V - 1 t^T with t = mu^T V (fp64, rounded to T). Each row is one sum in the order of its entries,
// as U independent FMA chains (U = 4 hides the FMA latency) added at the end.
template <class T, int B, int U = 4>
void xv(const Csr<T>& X, const T* V, T* Y, Pool& pool) {
    using vec = typename Vec<T, B>::v;
    constexpr int NV = Vec<T, B>::NV;
    double s[B] = {};
    for (i64 j = 0; j < X.g; ++j)
        for (int c = 0; c < B; ++c) s[c] += X.mu[j] * (double)V[j * B + c];
    alignas(64) T t[B];
    for (int c = 0; c < B; ++c) t[c] = (T)s[c];
    const i64 R = 256;
    pool.run((X.n + R - 1) / R, [&](i64 a) {
        const vec* tt = (const vec*)t;
        for (i64 r = a * R; r < std::min(X.n, a * R + R); ++r) {
            vec acc[U][NV];
            for (int u = 0; u < U; ++u)
                for (int q = 0; q < NV; ++q) acc[u][q] = vec{};
            i64 p = X.ptr[r];
            const i64 e = X.ptr[r + 1];
            for (; p + U <= e; p += U)
#pragma GCC unroll 8
                for (int u = 0; u < U; ++u) {
                    const T x = X.val[p + u];
                    const vec* v = (const vec*)(V + (i64)X.idx[p + u] * B);
                    for (int q = 0; q < NV; ++q) acc[u][q] += x * v[q];
                }
            for (; p < e; ++p) {
                const T x = X.val[p];
                const vec* v = (const vec*)(V + (i64)X.idx[p] * B);
                for (int q = 0; q < NV; ++q) acc[0][q] += x * v[q];
            }
            for (int u = 1; u < U; ++u)
                for (int q = 0; q < NV; ++q) acc[0][q] += acc[u][q];
            vec* y = (vec*)(Y + r * B);
            for (int q = 0; q < NV; ++q) y[q] = acc[0][q] - tt[q];
        }
    });
}

// K3. Z (g x B, fp64) = Xc^T W = Xh^T W - mu (1^T W). Chunk a scatters its rows into its own g x B accumulator in T
// (part + a g B) and sums its rows of W in fp64 (ps + a B); then every gene adds the chunks in chunk order in fp64.
// part: C.count() * g * B, ps: C.count() * B, both scratch.
template <class T, int B>
void xtw(const Csr<T>& X, const Chunks& C, const T* W, T* part, double* ps, double* Z, Pool& pool) {
    using vec = typename Vec<T, B>::v;
    constexpr int NV = Vec<T, B>::NV;
    const i64 g = X.g, nc = C.count();
    pool.run(nc, [&](i64 a) {
        T* acc = part + a * g * B;
        std::memset(acc, 0, sizeof(T) * g * B);
        double s[B] = {};
        for (i64 r = C.lo(a); r < C.lo(a + 1); ++r) {
            const vec* w = (const vec*)(W + r * B);
            vec wr[NV];
            for (int q = 0; q < NV; ++q) wr[q] = w[q];
            for (int c = 0; c < B; ++c) s[c] += (double)W[r * B + c];
            for (i64 p = X.ptr[r]; p < X.ptr[r + 1]; ++p) {
                const T x = X.val[p];
                vec* z = (vec*)(acc + (i64)X.idx[p] * B);
                for (int q = 0; q < NV; ++q) z[q] += x * wr[q];
            }
        }
        std::memcpy(ps + a * B, s, sizeof s);
    });
    double s[B] = {};
    for (i64 a = 0; a < nc; ++a)
        for (int c = 0; c < B; ++c) s[c] += ps[a * B + c];
    const i64 G = 256;
    pool.run((g + G - 1) / G, [&](i64 b) {
        for (i64 j = b * G; j < std::min(g, b * G + G); ++j) {
            double z[B] = {};
            for (i64 a = 0; a < nc; ++a) {
                const T* pp = part + (a * g + j) * B;
                for (int c = 0; c < B; ++c) z[c] += (double)pp[c];
            }
            for (int c = 0; c < B; ++c) Z[j * B + c] = z[c] - X.mu[j] * s[c];
        }
    });
}
}  // namespace kern
