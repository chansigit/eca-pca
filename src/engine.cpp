// PLACEHOLDER (M1 step 1): the build study's prototype engine (randomized subspace iteration, q = 4 power passes,
// CholQR2, Rayleigh-Ritz; implicit centring), kept so the package builds and runs while the M1 engine (DESIGN v2 §4:
// prep/K1, K2/K3 in kern.hpp, block Lanczos) replaces it piece by piece. Its accuracy is NOT the gate's.
// The rules it already follows, which the real engine keeps:
//  - Every loop over cells runs over fixed parts, a function of n only; a reduction over cells adds the parts'
//    partial results in part order. So the output is the same bits for any thread count.
//  - OpenBLAS is called single-threaded (dispatch.cpp sets its thread count to 1 for the call), one call per part,
//    from inside our pool's regions: every BLAS result is a function of its part alone.
//  - Every thread runs with the IEEE default MXCSR (dispatch.cpp for the caller's thread, pool.hpp for the workers).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>
#include <chrono>

#include "eca_pca.h"
#include "pool.hpp"

namespace {
using ep::blas;
using ep::i64;

template <class T> using Buf = std::unique_ptr<T[]>;
template <class T> static Buf<T> alloc(i64 m) { return Buf<T>(new T[std::max<i64>(m, 1)]); }  // not zeroed

static i64 nparts(i64 n) { return std::max<i64>(1, std::min<i64>(512, (n + 1023) / 1024)); }
static i64 lo(i64 n, i64 P, i64 p) { return n * p / P; }

template <class F> static void par(i64 count, Pool& T, F f) { T.run(count, f); }

struct Csr {  // rows x cols, float values, int32 column (or row) numbers
    i64 rows = 0, cols = 0;
    Buf<i64> ptr;
    Buf<int32_t> idx;
    Buf<float> val;
};

template <class P, class I, class V>
static void select(const ep::In& in, const int32_t* gmap, i64 g, Csr& X, Pool& T) {
    const P* ptr = (const P*)in.ptr;
    const I* idx = (const I*)in.idx;
    const V* val = (const V*)in.val;
    const i64 n = in.n, Pn = nparts(n);
    X.rows = n, X.cols = g, X.ptr = alloc<i64>(n + 1);
    X.ptr[0] = 0;
    par(Pn, T, [&](i64 p) {
        for (i64 i = lo(n, Pn, p); i < lo(n, Pn, p + 1); ++i) {
            i64 m = 0;
            for (i64 q = ptr[i]; q < (i64)ptr[i + 1]; ++q) m += gmap[idx[q]] >= 0;
            X.ptr[i + 1] = m;
        }
    });
    for (i64 i = 0; i < n; ++i) X.ptr[i + 1] += X.ptr[i];
    X.idx = alloc<int32_t>(X.ptr[n]), X.val = alloc<float>(X.ptr[n]);
    par(Pn, T, [&](i64 p) {
        for (i64 i = lo(n, Pn, p); i < lo(n, Pn, p + 1); ++i) {
            i64 o = X.ptr[i];
            for (i64 q = ptr[i]; q < (i64)ptr[i + 1]; ++q) {
                const int32_t j = gmap[idx[q]];
                if (j >= 0) X.idx[o] = j, X.val[o++] = (float)val[q];
            }
        }
    });
}

// C = X^T as rows x cols CSR, the cells of each gene in increasing order (fixed parts: the same for any thread count).
static void transpose(const Csr& X, Csr& C, Pool& T) {
    const i64 n = X.rows, g = X.cols, Pt = std::min<i64>(16, nparts(n));
    std::vector<i64> cur(Pt * g, 0);
    par(Pt, T, [&](i64 p) {
        i64* c = &cur[p * g];
        for (i64 q = X.ptr[lo(n, Pt, p)]; q < X.ptr[lo(n, Pt, p + 1)]; ++q) ++c[X.idx[q]];
    });
    C.rows = g, C.cols = n, C.ptr = alloc<i64>(g + 1);
    i64 run = 0;
    for (i64 j = 0; j < g; ++j) {
        C.ptr[j] = run;
        for (i64 p = 0; p < Pt; ++p) {
            const i64 t = cur[p * g + j];
            cur[p * g + j] = run, run += t;
        }
    }
    C.ptr[g] = run;
    C.idx = alloc<int32_t>(run), C.val = alloc<float>(run);
    par(Pt, T, [&](i64 p) {
        i64* c = &cur[p * g];
        for (i64 i = lo(n, Pt, p); i < lo(n, Pt, p + 1); ++i)
            for (i64 q = X.ptr[i]; q < X.ptr[i + 1]; ++q) {
                const i64 o = c[X.idx[q]]++;
                C.idx[o] = (int32_t)i, C.val[o] = X.val[q];
            }
    });
}

// Gene statistics from the CSC (one gene = one serial sum: no cross-thread reduction), then each value replaced by
// its transform h (pca: clip((x - mu)/sd, +-10) - clip(-mu/sd, +-10); pcs scale: x/sd; pcs: x) in both copies.
// mh = column means of h (the implicit centre).
static void transform(Csr& X, Csr& C, int mode, std::vector<double>& mh, Pool& T) {
    const i64 n = X.rows, g = X.cols, Pg = nparts(g);
    std::vector<double> mu(g), sd(g, 1.0), zero(g, 0.0);
    mh.assign(g, 0.0);
    par(Pg, T, [&](i64 p) {
        for (i64 j = lo(g, Pg, p); j < lo(g, Pg, p + 1); ++j) {
            double s = 0, ss = 0;
            for (i64 q = C.ptr[j]; q < C.ptr[j + 1]; ++q) s += C.val[q];
            const double m = s / n;
            for (i64 q = C.ptr[j]; q < C.ptr[j + 1]; ++q) ss += (C.val[q] - m) * (C.val[q] - m);
            ss += (n - (C.ptr[j + 1] - C.ptr[j])) * m * m;
            double d = std::sqrt(ss / (n - 1));
            if (d == 0) d = 1;
            mu[j] = m;
            if (mode != ep::PCS) sd[j] = d;
            if (mode == ep::PCA) zero[j] = std::clamp(-m / d, -10.0, 10.0);
        }
    });
    auto h = [&](i64 j, float x) -> float {
        if (mode == ep::PCA) return (float)(std::clamp((x - mu[j]) / sd[j], -10.0, 10.0) - zero[j]);
        return mode == ep::PCS_SCALE ? (float)(x / sd[j]) : x;
    };
    par(Pg, T, [&](i64 p) {
        for (i64 j = lo(g, Pg, p); j < lo(g, Pg, p + 1); ++j) {
            double s = 0;
            for (i64 q = C.ptr[j]; q < C.ptr[j + 1]; ++q) s += (C.val[q] = h(j, C.val[q]));
            mh[j] = s / n;
        }
    });
    const i64 Pn = nparts(n);
    par(Pn, T, [&](i64 p) {
        for (i64 q = X.ptr[lo(n, Pn, p)]; q < X.ptr[lo(n, Pn, p + 1)]; ++q) X.val[q] = h(X.idx[q], X.val[q]);
    });
}

// Y (rows x b, row-major) = A V - 1 (m^T V): A = X (V g x b) or C (V n x b); m = mh for X, column sums / n for C
// handled by the caller through `t`.
static void spmm(const Csr& A, const double* V, i64 b, const double* t, double* Y, Pool& T) {
    const i64 r = A.rows, P = nparts(r);
    par(P, T, [&](i64 p) {
        for (i64 i = lo(r, P, p); i < lo(r, P, p + 1); ++i) {
            double* y = Y + i * b;
            std::fill(y, y + b, 0.0);
            for (i64 q = A.ptr[i]; q < A.ptr[i + 1]; ++q) {
                const double v = A.val[q];
                const double* x = V + (i64)A.idx[q] * b;
                for (i64 c = 0; c < b; ++c) y[c] += v * x[c];
            }
            for (i64 c = 0; c < b; ++c) y[c] -= t[c];
        }
    });
}

// t = W^T m (b) for W rows x b row-major, m given per row (or 1/n... ): parts of rows, partials added in part order.
static void colsum(const double* W, i64 rows, i64 b, const double* m, double scale, double* t, Pool& T) {
    const i64 P = nparts(rows);
    std::vector<double> part(P * b, 0.0);
    par(P, T, [&](i64 p) {
        double* s = &part[p * b];
        for (i64 i = lo(rows, P, p); i < lo(rows, P, p + 1); ++i) {
            const double w = m ? m[i] : 1.0;
            for (i64 c = 0; c < b; ++c) s[c] += w * W[i * b + c];
        }
    });
    for (i64 c = 0; c < b; ++c) {
        double s = 0;
        for (i64 p = 0; p < P; ++p) s += part[p * b + c];
        t[c] = s * scale;
    }
}

// M (rows x b, row-major) <- orthonormal basis of its columns: CholQR twice. The Gram matrix is a sum over fixed
// parts (one single-threaded dsyrk each), added in part order.
static void orth(double* M, i64 rows, i64 b, Pool& T) {
    const i64 P = nparts(rows);
    std::vector<double> part(P * b * b), G(b * b);
    for (int rep = 0; rep < 2; ++rep) {
        par(P, T, [&](i64 p) {
            const i64 r = lo(rows, P, p + 1) - lo(rows, P, p);
            const double one = 1, zero = 0;
            blas.dsyrk("U", "N", &b, &r, &one, M + lo(rows, P, p) * b, &b, &zero, &part[p * b * b], &b, 1, 1);
        });
        double tr = 0;
        for (i64 e = 0; e < b * b; ++e) {
            double s = 0;
            for (i64 p = 0; p < P; ++p) s += part[p * b * b + e];
            G[e] = s;
        }
        for (i64 c = 0; c < b; ++c) tr += G[c * b + c];
        i64 info = 0;
        blas.dpotrf("U", &b, G.data(), &b, &info, 1);
        if (info != 0) {  // prototype: rank-deficient block, shift and retry (the engine needs a real deflation rule)
            for (i64 e = 0; e < b * b; ++e) {
                double s = 0;
                for (i64 p = 0; p < P; ++p) s += part[p * b * b + e];
                G[e] = s;
            }
            for (i64 c = 0; c < b; ++c) G[c * b + c] += 1e-13 * tr + 1e-300;
            blas.dpotrf("U", &b, G.data(), &b, &info, 1);
        }
        par(P, T, [&](i64 p) {
            const i64 r = lo(rows, P, p + 1) - lo(rows, P, p);
            const double one = 1;
            blas.dtrsm("L", "U", "T", "N", &b, &r, &one, G.data(), &b, M + lo(rows, P, p) * b, &b, 1, 1, 1, 1);
        });
    }
}

static uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

template <class P, class I>
static void select_v(const ep::In& in, const int32_t* gmap, i64 g, Csr& X, Pool& T) {
    if (in.val64) select<P, I, double>(in, gmap, g, X, T);
    else select<P, I, float>(in, gmap, g, X, T);
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

int ep::run(const ep::In& in, int k, int mode, int threads, float* out, char* err, int errlen) try {
    Pool T(threads);
    const bool prof = std::getenv("ECA_PCA_PROFILE");
    double t0 = now();
    auto mark = [&](const char* what) {
        if (prof) std::fprintf(stderr, "  %-10s %8.3f ms\n", what, 1e3 * (now() - t0));
        t0 = now();
    };
    const char* q_env = std::getenv("ECA_PCA_Q");  // prototype knob
    const int q = q_env ? std::atoi(q_env) : 4;
    std::vector<int32_t> gmap(in.G);
    i64 g = 0;
    for (i64 j = 0; j < in.G; ++j) gmap[j] = in.keep[j] ? (int32_t)g++ : -1;
    const i64 n = in.n;
    Csr X, C;
    if (in.ptr64) {
        if (in.idx64) select_v<int64_t, int64_t>(in, gmap.data(), g, X, T);
        else select_v<int64_t, int32_t>(in, gmap.data(), g, X, T);
    } else {
        if (in.idx64) select_v<int32_t, int64_t>(in, gmap.data(), g, X, T);
        else select_v<int32_t, int32_t>(in, gmap.data(), g, X, T);
    }
    mark("select");
    transpose(X, C, T);
    mark("transpose");
    std::vector<double> mh;
    transform(X, C, mode, mh, T);
    mark("transform");

    const i64 b = std::min<i64>(std::min(n, g), (k + 10 + 7) / 8 * 8);
    auto Y = alloc<double>(n * b), Z = alloc<double>(g * b);
    std::vector<double> t(b), s(b);
    for (i64 e = 0; e < g * b; ++e) Z[e] = (double)(splitmix(e) >> 11) * 0x1.0p-53 - 0.5;
    auto xc = [&]() {  // Y = Xc Z
        colsum(Z.get(), g, b, mh.data(), 1.0, t.data(), T);
        spmm(X, Z.get(), b, t.data(), Y.get(), T);
    };
    auto xct = [&]() {  // Z = Xc^T Y = X^T Y - mh (1^T Y)
        colsum(Y.get(), n, b, nullptr, 1.0, s.data(), T);
        std::vector<double> zero(b, 0.0);
        spmm(C, Y.get(), b, zero.data(), Z.get(), T);
        const i64 Pg = nparts(g);
        par(Pg, T, [&](i64 p) {
            for (i64 j = lo(g, Pg, p); j < lo(g, Pg, p + 1); ++j)
                for (i64 c = 0; c < b; ++c) Z[j * b + c] -= mh[j] * s[c];
        });
    };
    double tx = 0, to = 0, tt;
    auto tm = [&](auto f, double& acc) { tt = now(); f(); acc += now() - tt; };
    tm(xc, tx);
    tm([&] { orth(Y.get(), n, b, T); }, to);
    for (int it = 0; it < q; ++it) {
        tm(xct, tx);
        tm([&] { orth(Z.get(), g, b, T); }, to);
        tm(xc, tx);
        tm([&] { orth(Y.get(), n, b, T); }, to);
    }
    if (prof) std::fprintf(stderr, "  (spmm %.3f ms, orth %.3f ms)\n", tx * 1e3, to * 1e3);
    mark("iterate");
    xct();  // Z = B^T (g x b), B = Y^T Xc
    // M = B B^T = Z^T Z (b x b), parts of genes
    const i64 Pg = nparts(g);
    std::vector<double> part(Pg * b * b), M(b * b), w(b);
    par(Pg, T, [&](i64 p) {
        const i64 r = lo(g, Pg, p + 1) - lo(g, Pg, p);
        const double one = 1, zero = 0;
        blas.dsyrk("U", "N", &b, &r, &one, Z.get() + lo(g, Pg, p) * b, &b, &zero, &part[p * b * b], &b, 1, 1);
    });
    for (i64 e = 0; e < b * b; ++e) {
        double sum = 0;
        for (i64 p = 0; p < Pg; ++p) sum += part[p * b * b + e];
        M[e] = sum;
    }
    i64 info = 0, lwork = -1, liwork = -1, iw = 0;
    double wq = 0;
    blas.dsyevd("V", "U", &b, M.data(), &b, w.data(), &wq, &lwork, &iw, &liwork, &info, 1, 1);
    lwork = (i64)wq, liwork = iw;
    std::vector<double> work(lwork);
    std::vector<i64> iwork(liwork);
    blas.dsyevd("V", "U", &b, M.data(), &b, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
    mark("ritz");
    if (info != 0) {
        std::snprintf(err, errlen, "dsyevd failed (info %lld)", (long long)info);
        return 1;
    }
    const i64 kk = k;
    std::vector<double> A(kk * b), Wt(kk * b), L(kk * g);  // A = diag(sv) W_k^T, Wt = W_k^T (k x b column-major)
    for (i64 i = 0; i < kk; ++i)
        for (i64 c = 0; c < b; ++c) {
            Wt[i + c * kk] = M[c + (b - 1 - i) * b];
            A[i + c * kk] = std::sqrt(std::max(w[b - 1 - i], 0.0)) * Wt[i + c * kk];
        }
    par(Pg, T, [&](i64 p) {  // loadings L^T (k x g) = W_k^T B
        const i64 r = lo(g, Pg, p + 1) - lo(g, Pg, p);
        const double one = 1, zero = 0;
        blas.dgemm("N", "N", &kk, &r, &b, &one, Wt.data(), &kk, Z.get() + lo(g, Pg, p) * b, &b, &zero,
                   &L[lo(g, Pg, p) * kk], &kk, 1, 1);
    });
    std::vector<float> sign(kk, 1.0f);  // scanpy's: the loading of largest magnitude positive (ties: first gene)
    for (i64 i = 0; i < kk; ++i) {
        i64 best = 0;
        for (i64 j = 1; j < g; ++j)
            if (std::fabs(L[i + j * kk]) > std::fabs(L[i + best * kk])) best = j;
        if (L[i + best * kk] < 0) sign[i] = -1.0f;
    }
    const i64 Pn = nparts(n);
    par(Pn, T, [&](i64 p) {  // scores S^T (k x n) = A Y^T, per part, rounded to float32
        const i64 r0 = lo(n, Pn, p), r = lo(n, Pn, p + 1) - r0;
        std::vector<double> S(kk * r);
        const double one = 1, zero = 0;
        blas.dgemm("N", "N", &kk, &r, &b, &one, A.data(), &kk, Y.get() + r0 * b, &b, &zero, S.data(), &kk, 1, 1);
        for (i64 i = 0; i < r; ++i)
            for (i64 c = 0; c < kk; ++c) out[(r0 + i) * kk + c] = sign[c] * (float)S[i * kk + c];
    });
    mark("scores");
    return 0;
} catch (const std::bad_alloc&) {
    std::snprintf(err, errlen, "out of memory");
    return ep::RUNTIME;
} catch (const std::exception& e) {
    std::snprintf(err, errlen, "%s", e.what());
    return ep::RUNTIME;
}
