// The GPU engine (DESIGN v2 §5, M2): statistics -> Xh -> explicit Gram -> sy32r -> projection, from the entries the
// host K1 selected.
//  0. The selected entries to the device (K1's staging area: page-locked, or registered for the copy), compact. The gene
//     statistics and Xh as K1 computes them (kern.hpp prep), each sum over fixed panels of SR rows added in panel
//     order: m, sd, the clip offset, Xh = clip((x - m) / sd, +-10) - clip(-m / sd, +-10), mu its column means.
//  2. Gram: 1024-row panels densified in fp32 with only the dense columns shifted (borrow-verdicts #3), one cuBLAS
//     SSYRK per panel into a ring of KRING fp32 slots, the slots added in panel order into the fp64 G, lower triangle
//     only (borrow-verdicts #4: the sum starts from G, so the bits do not depend on KRING).
//  3. C = (G - n d d^T) / (n - 1), d = mu - s, in fp64, both triangles from one expression.
//  4. sy32r: the top p = k + 16 of fl32(C) (borrow-verdicts #9) by Chebyshev-filtered subspace iteration (cheb(); the
//     dense ssyevdx, 52 ms at g = 3000 on L40S, only when it does not converge), then one Rayleigh-Ritz on span[V0, C V0]
//     in an fp64 basis (gpu.md §5.1-5.2: ssyevd alone had rho up to 8.5e-7; with the RR <= 1.6e-7 everywhere).
//  5. Sign rule A on the host, S = Xh V - 1 (mu^T V) with products and sums in fp64, float32 out.
// Deterministic on one card: no floating-point atomics, every sum in a fixed order, cuBLAS PEDANTIC, cuSOLVER
// DETERMINISTIC_RESULTS, one stream. No host threads, so nothing here depends on the caller's thread count.
#include "eca_pca_gpu.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define EXPORT extern "C" __attribute__((visibility("default")))

namespace {
using i64 = int64_t;
constexpr int PANEL = 1024;     // rows per SSYRK: 4096 gave pbmc68k k10 rho 3.6e-7 > 0.0.2's 3.2e-7 (gpu.md §4.2)
constexpr int KRING = 4;        // panels per fp64 reduction (borrow-verdicts #4: K = 4 has ~94% of the gain)
constexpr int EXTRA = EPG_EXTRA;  // sy32r takes the top k + 16 from the fp32 eigensolver
constexpr double ZERO = 1e-6;     // theta_j <= ZERO theta_1: a zero column (DESIGN v2 §2.6, f32 kernels' threshold)
constexpr int G_MAX = EPG_G_MAX;
constexpr int SR = 1024;        // rows per statistics panel

struct Fail : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct NoRoom : Fail {  // cudaMalloc out of memory: thrown only before any work (pca() allocates everything first)
    using Fail::Fail;
};
struct Bad : Fail {  // the input: squares beyond float64 (K1's check)
    using Fail::Fail;
};
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw Fail(std::string(what) + ": " + cudaGetErrorString(e));
}
void ck(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw Fail(std::string(what) + ": cuBLAS status " + std::to_string((int)e));
}
void ck(cusolverStatus_t e, const char* what) {
    if (e != CUSOLVER_STATUS_SUCCESS) throw Fail(std::string(what) + ": cuSOLVER status " + std::to_string((int)e));
}
#define CK(x) ck((x), #x)

// HEADROOM: CUDA 12 loads each library kernel on its first launch, and that load needs device memory. A process's first
// call with less than that left failed inside cusolverDnSsyevdx, which went on and left an illegal address that broke
// CUDA for the whole process (verify-020: L40S, free 0.2-1.9 MiB above the allocation). 256 MiB is ~100x the margin
// that sufficed there. Ctx needs it free too: a cublasCreate / cusolverDnCreate that fails for want of memory can
// leave the library broken for the process, so later calls failed with memory free again (r013 cold0, 2-16 MiB free).
// ponytail: fixed headroom; measure the lazy-load footprint per card if 256 MiB ever proves short.
constexpr i64 HEADROOM = (i64)256 << 20;

// Per process: created by the first call, never destroyed (borrow-verdicts #10b: static destructors would run after
// the interpreter's teardown). cuBLAS and cuSOLVER on one stream, in their deterministic modes (DESIGN v2 §5.5).
struct Ctx {
    pid_t pid = getpid();
    cudaStream_t s = nullptr, h = nullptr;  // h: the H2D copies
    std::vector<cudaEvent_t> ev;  // one per H2D chunk, grown as needed
    cublasHandle_t b = nullptr;
    cusolverDnHandle_t q = nullptr;
    int sms;
    bool f64;  // C Q by DGEMM where fp64 is fast (P100, V100, H100), else SGEMM (DESIGN v2 §5.1 step 4)
    Ctx() {
        try {
            init();
        } catch (...) {  // the static stays unbuilt and the next call builds it again: free what this attempt made
            if (q) cusolverDnDestroy(q);
            if (b) cublasDestroy(b);
            if (h) cudaStreamDestroy(h);
            if (s) cudaStreamDestroy(s);
            cudaGetLastError();
            throw;
        }
    }
    void init() {
        int dev;
        cudaDeviceProp p;
        CK(cudaGetDevice(&dev));
        CK(cudaGetDeviceProperties(&p, dev));
        size_t free = 0, total = 0;
        CK(cudaMemGetInfo(&free, &total));
        if ((i64)free < HEADROOM)  // no handles made: the next call tries again (see HEADROOM)
            throw Fail("only " + std::to_string(free >> 20) + " MiB free device memory");
        sms = p.multiProcessorCount;
        f64 = p.singleToDoublePrecisionPerfRatio <= 4;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&h, cudaStreamNonBlocking));
        CK(cublasCreate(&b));
        CK(cublasSetStream(b, s));
        CK(cublasSetMathMode(b, CUBLAS_PEDANTIC_MATH));
        CK(cusolverDnCreate(&q));
        CK(cusolverDnSetStream(q, s));
        CK(cusolverDnSetDeterministicMode(q, CUSOLVER_DETERMINISTIC_RESULTS));
    }
};
Ctx& ctx() {
    static Ctx c;  // a throw leaves it uninitialised: the next call tries again
    // a fork()ed child inherits c, but CUDA does not work after fork ("initialization error"): epg_ready says so and
    // the call goes to the CPU before K1 commits to the GPU
    if (c.pid != getpid()) throw Fail("fork()ed child of the process that created the CUDA context");
    return c;
}
cudaEvent_t event(Ctx& c, size_t q) {
    while (c.ev.size() <= q) {
        cudaEvent_t e;
        CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        c.ev.push_back(e);
    }
    return c.ev[q];
}

// ---- kernels --------------------------------------------------------------------------------------------------
#define GRID_STRIDE(e, m) for (i64 e = blockIdx.x * (i64)blockDim.x + threadIdx.x; e < (m); e += (i64)gridDim.x * blockDim.x)

// The gene statistics (kern.hpp prep, mode pca). A block per panel of SR rows walks its rows in order, its threads over
// a row's entries: a row's genes are distinct, so no two threads add into one partial at once, and each partial adds
// its entries in row order. The partials of panel b are at b g ..; comb* add them in panel order.
// statsA: sums and counts of the values (fp64)
template <class V>
__global__ void statsA(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const V* __restrict__ x, i64 n,
                       int g, double* __restrict__ ps, int* __restrict__ pc) {
    const i64 r0 = (i64)blockIdx.x * SR, r1 = min(n, r0 + SR);
    double* s = ps + (i64)blockIdx.x * g;
    int* c = pc + (i64)blockIdx.x * g;
    for (i64 r = r0; r < r1; ++r) {
        for (i64 e = ptr[r] + threadIdx.x; e < ptr[r + 1]; e += blockDim.x) {
            const int j = idx[e];
            s[j] += (double)x[e];
            c[j] += 1;
        }
        __syncthreads();  // the next row may hold the same genes in other threads
    }
}
// m = sum / n, cnt = nonzeros
__global__ void combA(const double* __restrict__ ps, const int* __restrict__ pc, i64 np, i64 n, int g,
                      double* __restrict__ m, i64* __restrict__ cnt) {
    GRID_STRIDE(j, g) {
        double s = 0;
        i64 k = 0;
        for (i64 b = 0; b < np; ++b) s += ps[b * g + j], k += pc[b * g + j];
        m[j] = s / (double)n, cnt[j] = k;
    }
}
// statsB: squared deviations from m; extremes of the genes with n nonzeros
template <class V>
__global__ void statsB(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const V* __restrict__ x, i64 n,
                       int g, const double* __restrict__ m, const i64* __restrict__ cnt, double* __restrict__ pd,
                       double* __restrict__ pl, double* __restrict__ ph) {
    const i64 r0 = (i64)blockIdx.x * SR, r1 = min(n, r0 + SR), o = (i64)blockIdx.x * g;
    for (i64 r = r0; r < r1; ++r) {
        for (i64 e = ptr[r] + threadIdx.x; e < ptr[r + 1]; e += blockDim.x) {
            const int j = idx[e];
            const double v = (double)x[e], d = v - m[j];
            pd[o + j] += d * d;
            if (cnt[j] == n) pl[o + j] = v < pl[o + j] ? v : pl[o + j], ph[o + j] = ph[o + j] < v ? v : ph[o + j];
        }
        __syncthreads();
    }
}
__global__ void fill(double* __restrict__ a, i64 m, double v) {
    GRID_STRIDE(e, m) a[e] = v;
}
// sd (ddof 1; 1 for a constant gene, decided exactly), the clip offset c0, m of a constant gene with n nonzeros; bad
// when the squares overflow fp64 (K1 raises "values too large")
__global__ void combB(const double* __restrict__ pd, const double* __restrict__ pl, const double* __restrict__ ph,
                      i64 np, i64 n, int g, double* __restrict__ m, const i64* __restrict__ cnt,
                      double* __restrict__ sd, double* __restrict__ c0, int* __restrict__ bad) {
    GRID_STRIDE(j, g) {
        double s = 0, l = INFINITY, h = -INFINITY;
        for (i64 b = 0; b < np; ++b) {
            s += pd[b * g + j];
            const double lb = pl[b * g + j], hb = ph[b * g + j];
            l = lb < l ? lb : l, h = h < hb ? hb : h;
        }
        const i64 nz = cnt[j];
        const bool full = nz == n;
        double mj = m[j];
        s += (double)(n - nz) * mj * mj;
        if (!(s <= DBL_MAX)) atomicOr(bad, 1);
        const bool constant = nz == 0 || (full && l == h);
        if (full && l == h) mj = l;
        const double d = sqrt(s / (double)(n - 1)), sj = constant || !(d > 0) ? 1.0 : d, z = -mj / sj;
        m[j] = mj, sd[j] = sj, c0[j] = full ? 0.0 : z < -10.0 ? -10.0 : 10.0 < z ? 10.0 : z;
    }
}
// Xh (float32) = clip((x - m) / sd, +-10) - c0, in place when V is float; ps: its partial column sums
template <class V>
__global__ void xform(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const V* x, i64 n, int g,
                      const double* __restrict__ m, const double* __restrict__ sd, const double* __restrict__ c0,
                      float* xh, double* __restrict__ ps) {
    const i64 r0 = (i64)blockIdx.x * SR, r1 = min(n, r0 + SR);
    double* s = ps + (i64)blockIdx.x * g;
    for (i64 r = r0; r < r1; ++r) {
        for (i64 e = ptr[r] + threadIdx.x; e < ptr[r + 1]; e += blockDim.x) {
            const int j = idx[e];
            double t = ((double)x[e] - m[j]) / sd[j];
            t = t < -10.0 ? -10.0 : 10.0 < t ? 10.0 : t;
            const float v = (float)(t - c0[j]);
            xh[e] = v;
            s[j] += (double)v;
        }
        __syncthreads();
    }
}
// mu = the column means of Xh
__global__ void combM(const double* __restrict__ ps, i64 np, i64 n, int g, double* __restrict__ mu) {
    GRID_STRIDE(j, g) {
        double s = 0;
        for (i64 b = 0; b < np; ++b) s += ps[b * g + j];
        mu[j] = s / (double)n;
    }
}

// The panels hold Xh - 1 s^T: a column in more than half the rows is shifted by s_j = fl32(mu_j), the others keep
// their exact zeros (borrow-verdicts #3, cuBLAS-order model: pbmc68k 1024 rows rho 3.3e-8, against 2.0e-7 unshifted
// and 4.6e-7 with every column centred). d = mu - s puts the centre back exactly: Xc^T Xc = G_s - n d d^T. The counts
// come from K1, so the shift is known before the first chunk arrives.
__global__ void shift(const i64* __restrict__ cnt, const double* __restrict__ mu, i64 n, int g, float* __restrict__ s,
                      double* __restrict__ d) {
    GRID_STRIDE(j, g) {
        const float sj = 2 * cnt[j] > n ? (float)mu[j] : 0.f;
        s[j] = sj;
        d[j] = mu[j] - (double)sj;
    }
}

// rows r0 .. r0 + rows - 1 into the panel P, row-major rows x g (= column-major g x rows for SSYRK); a warp a row
__global__ void densify(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const float* __restrict__ val,
                        const float* __restrict__ s, i64 r0, int rows, int g, float* __restrict__ P) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= rows) return;
    float* o = P + (i64)w * g;
    for (int j = lane; j < g; j += 32) o[j] = -s[j];
    __syncwarp();  // orders the fill before the scatter within the warp
    for (i64 e = ptr[r0 + w] + lane; e < ptr[r0 + w + 1]; e += 32) {
        const int j = idx[e];
        o[j] = val[e] - s[j];
    }
}

// G (fp64, lower triangle, column-major) = G + the nslots panel Grams of the ring, added in panel order
__global__ void reduce(const float* __restrict__ R, int nslots, int g, double* __restrict__ G) {
    const i64 gg = (i64)g * g;
    GRID_STRIDE(e, gg) {
        if (e % g < e / g) continue;
        double a = G[e];
        for (int q = 0; q < nslots; ++q) a += (double)R[q * gg + e];
        G[e] = a;
    }
}

// C = (G - n d d^T) / (n - 1) from G's lower triangle; (i, j) and (j, i) evaluate the same expression, so C is exactly
// symmetric. C64 (fp64) and Ca (fp32) for the products, either may be null; Ce (fp32) for the eigensolver.
__global__ void centre(const double* __restrict__ G, const double* __restrict__ d, i64 n, int g,
                       double* __restrict__ C64, float* __restrict__ Ce, float* __restrict__ Ca) {
    GRID_STRIDE(e, (i64)g * g) {
        const int i = (int)(e % g), j = (int)(e / g), a = max(i, j), b = min(i, j);
        const double v = (G[a + (i64)b * g] - (double)n * d[a] * d[b]) / (double)(n - 1);
        if (C64) C64[e] = v;
        Ce[e] = (float)v;
        if (Ca) Ca[e] = (float)v;
    }
}

// Element e of the counter sequence the subspace iteration starts from, in [-0.5, 0.5) (engine.cpp rnd)
__global__ void start(float* __restrict__ Q, i64 m) {
    GRID_STRIDE(e, m) {
        uint64_t x = (uint64_t)e + 12345ull * 0x100000001b3ull + 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        x ^= x >> 31;
        Q[e] = (float)((double)(x >> 40) * 0x1.0p-24 - 0.5);
    }
}
// Y = a A + c B
__global__ void axpby(float* __restrict__ Y, float a, const float* __restrict__ A, float c, const float* __restrict__ B,
                      i64 m) {
    GRID_STRIDE(e, m) Y[e] = a * A[e] + (B ? c * B[e] : 0.f);
}
// Z (b x b) with its columns in reverse order (syevd's ascending -> largest first), and t likewise
__global__ void flip(const float* __restrict__ Z, const float* __restrict__ w, int b, float* __restrict__ Zr,
                     float* __restrict__ t) {
    GRID_STRIDE(e, (i64)b * b) {
        const int i = (int)(e % b), j = (int)(e / b);
        Zr[e] = Z[i + (i64)(b - 1 - j) * b];
        if (i == 0) t[j] = w[b - 1 - j];
    }
}
// r[j] = ||CQ[:, j] - t_j Q[:, j]|| for j < p, a block a column, summed in a fixed order
__global__ void resid(const float* __restrict__ CQ, const float* __restrict__ Q, const float* __restrict__ t, int g,
                      float* __restrict__ r) {
    __shared__ double sh[256];
    const int j = blockIdx.x;
    double a = 0;
    for (int i = threadIdx.x; i < g; i += 256) {
        const double d = (double)CQ[i + (i64)j * g] - (double)t[j] * (double)Q[i + (i64)j * g];
        a += d * d;
    }
    sh[threadIdx.x] = a;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (threadIdx.x < h) sh[threadIdx.x] += sh[threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x == 0) r[j] = (float)sqrt(sh[0]);
}
// Y (fp64, g x p) = the first p columns of Q (fp32): the basis the Rayleigh-Ritz starts from
__global__ void first(const float* __restrict__ Q, i64 m, double* __restrict__ Y) {
    GRID_STRIDE(e, m) Y[e] = (double)Q[e];
}

// Y[:, j] = A[:, p - 1 - j]: ssyevdx's vectors (ascending) as an fp64 basis, the largest first
__global__ void top(const float* __restrict__ A, int g, int p, double* __restrict__ Y) {
    GRID_STRIDE(e, (i64)g * p) Y[e] = (double)A[e % g + (p - 1 - e / g) * (i64)g];
}

__global__ void to32(const double* __restrict__ a, float* __restrict__ b, i64 m) {
    GRID_STRIDE(e, m) b[e] = (float)a[e];
}
__global__ void to64(const float* __restrict__ a, double* __restrict__ b, i64 m) {
    GRID_STRIDE(e, m) b[e] = (double)a[e];
}

// T (m x m, column-major) = (T + T^T) / 2
__global__ void symm(double* T, int m) {
    GRID_STRIDE(e, (i64)m * m) {
        const int i = (int)(e % m), j = (int)(e / m);
        if (i > j) T[e] = T[j + (i64)i * m] = 0.5 * (T[e] + T[j + (i64)i * m]);
    }
}

// S[r, j0 + c] = sum_e val[e] V[idx[e], j0 + c] - m[j0 + c] for c < kb <= 32 NS; a warp a row, a row's entries
// broadcast by shuffles in batches of 32, lanes over columns. Values become fp64 once per batch and V is fp64 already
// (borrow-verdicts #11: the conversions, not the FMAs, were the cost of gpu.md's project3). Each sum runs in the
// row's entry order: deterministic.
template <int NS>
__global__ void project(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const float* __restrict__ val,
                        const double* __restrict__ V, const double* __restrict__ m, i64 n, int k, int j0, int kb,
                        float* __restrict__ S) {
    const i64 r = (blockIdx.x * (i64)blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= n) return;  // the whole warp
    double acc[NS];
#pragma unroll
    for (int q = 0; q < NS; ++q) acc[q] = 0;
    const i64 e1 = ptr[r + 1];
    for (i64 eb = ptr[r]; eb < e1; eb += 32) {
        const int cnt = (int)min((i64)32, e1 - eb);
        const int myc = lane < cnt ? idx[eb + lane] : 0;
        const double myv = lane < cnt ? (double)val[eb + lane] : 0.0;
        for (int t = 0; t < cnt; ++t) {
            const int c = __shfl_sync(0xffffffffu, myc, t);
            const double v = __shfl_sync(0xffffffffu, myv, t);
            const double* Vr = V + (i64)c * k + j0;
#pragma unroll
            for (int q = 0; q < NS; ++q)
                if (lane + 32 * q < kb) acc[q] = fma(v, Vr[lane + 32 * q], acc[q]);
        }
    }
#pragma unroll
    for (int q = 0; q < NS; ++q)
        if (lane + 32 * q < kb) S[r * k + j0 + lane + 32 * q] = (float)(acc[q] - m[j0 + lane + 32 * q]);
}

// ---- host side ------------------------------------------------------------------------------------------------
// All device buffers of a call in one allocation (borrow-verdicts #10a), 256 B aligned; epg_bytes sizes the same.
struct Bufs {
    i64 off = 0;
    i64 take(i64 bytes) {
        const i64 o = off;
        off += (bytes + 255) / 256 * 256;
        return o;
    }
    i64 ptr, idx, val, raw, ps, pc, pd, pl, ph, mg, sd, c0, bad, mu, cnt, s, d, panel, ring, G, Ce, Ca, W, Y, tau, CQ,
        Q32, R32, T, w, Vk, V, m, S, info, cq, cy0, cy1, ccq, cT, cZ, cw, ct, cr;
    Bufs(i64 n, i64 g, i64 nnz, int k, bool val64) {
        const i64 p2 = 2 * (k + EXTRA), gg = g * g, np = (n + SR - 1) / SR;
        ptr = take(8 * (n + 1)), idx = take(2 * nnz), val = take(4 * nnz), raw = take(val64 ? 8 * nnz : 0);
        ps = take(8 * np * g), pc = take(4 * np * g), pd = take(8 * np * g), pl = take(8 * np * g), ph = take(8 * np * g);
        mg = take(8 * g), sd = take(8 * g), c0 = take(8 * g), bad = take(4), mu = take(8 * g), cnt = take(8 * g);
        s = take(4 * g), d = take(8 * g), panel = take(4 * PANEL * g), ring = take(4 * KRING * gg), G = take(8 * gg);
        Ce = take(4 * gg), Ca = take(8 * gg), W = take(4 * g), Y = take(8 * g * p2), tau = take(8 * p2);
        CQ = take(8 * g * p2), Q32 = take(4 * g * p2), R32 = take(4 * g * p2), T = take(8 * p2 * p2), w = take(8 * p2);
        Vk = take(8 * g * k), V = take(8 * g * k), m = take(8 * k), S = take(4 * n * k), info = take(4 * 8);
        cq = take(4 * g * p2), cy0 = take(4 * g * p2), cy1 = take(4 * g * p2), ccq = take(4 * g * p2);
        cT = take(4 * p2 * p2), cZ = take(4 * p2 * p2), cw = take(4 * p2), ct = take(4 * p2), cr = take(4 * p2);
    }
};

struct Dev {
    void* p = nullptr;
    explicit Dev(i64 bytes) {
        const cudaError_t e = cudaMalloc(&p, (size_t)std::max<i64>(bytes, 1));
        if (e == cudaErrorMemoryAllocation) cudaGetLastError(), throw NoRoom("cudaMalloc: out of device memory");
        CK(e);
    }
    ~Dev() { cudaFree(p); }
    template <class T>
    T* at(i64 off) const {
        return (T*)((char*)p + off);
    }
};

// Pageable host memory is registered for the copy (pinned copies are 4-8x faster, gpu.md §3); memory pinned already
// (epg_host_alloc) is copied as it is. If registering fails (read-only or shared pages), the copy is pageable.
struct Pin {
    void* p = nullptr;
    Pin(const void* q, i64 bytes) {
        cudaPointerAttributes a;
        if (bytes > 0 && cudaPointerGetAttributes(&a, q) == cudaSuccess && a.type == cudaMemoryTypeUnregistered &&
            cudaHostRegister((void*)q, (size_t)bytes, cudaHostRegisterDefault) == cudaSuccess)
            p = (void*)q;
        cudaGetLastError();
    }
    ~Pin() {
        if (p) cudaHostUnregister(p);
    }
};

// The page ranges of a staging array's runs (base + (src .. src + len) esz), merged where they touch, registered
void pin_runs(std::vector<std::unique_ptr<Pin>>& v, const void* base, int esz, i64 nruns, const i64* runs) {
    const uintptr_t pg = 4096;
    uintptr_t lo = 0, hi = 0;
    for (i64 q = 0; q < nruns; ++q) {
        const uintptr_t a = ((uintptr_t)base + runs[3 * q] * esz) / pg * pg,
                        b = ((uintptr_t)base + (runs[3 * q] + runs[3 * q + 2]) * esz + pg - 1) / pg * pg;
        if (hi && a <= hi) {
            hi = std::max(hi, b);
            continue;
        }
        if (hi) v.emplace_back(new Pin((void*)lo, (i64)(hi - lo)));
        lo = a, hi = b;
    }
    if (hi) v.emplace_back(new Pin((void*)lo, (i64)(hi - lo)));
}

double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// R (g x m, fp64) = C Q: DGEMM where fp64 is fast, else SGEMM on fp32 copies (gpu.md §5.1: sy32r with C V in fp32
// had every cell no worse than 0.0.2)
void apply(Ctx& c, int g, int m, const double* C64, const float* Ca, const double* Q, float* Q32, float* R32,
           double* R) {
    const int grid = 8 * c.sms;
    if (c.f64) {
        const double one = 1, zero = 0;
        CK(cublasDgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, m, g, &one, C64, g, Q, g, &zero, R, g));
        return;
    }
    const float one = 1, zero = 0;
    to32<<<grid, 256, 0, c.s>>>(Q, Q32, (i64)g * m);
    CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, m, g, &one, Ca, g, Q32, g, &zero, R32, g));
    to64<<<grid, 256, 0, c.s>>>(R32, R, (i64)g * m);
}

// cuSOLVER's workspace for the four calls of pca(), one buffer. pca() passes its device arrays; epg_bytes asks before
// anything is allocated, with null pointers (undocumented: on cuSOLVER 11.6.1.9 the sizes equal pca()'s; elsewhere a
// refusal only makes epg_bytes fall back to its bound, pca() is not affected).
i64 work_bytes(Ctx& c, int g, int p, int* lw, float* A = nullptr, float* W = nullptr, double* Y = nullptr,
               double* tau = nullptr, double* T = nullptr, double* w = nullptr) {
    const int p2 = 2 * p;
    int meig = 0;
    CK(cusolverDnSsyevdx_bufferSize(c.q, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_LOWER, g, A,
                                    g, 0.f, 0.f, g - p + 1, g, &meig, W, &lw[0]));
    CK(cusolverDnDgeqrf_bufferSize(c.q, g, p2, Y, g, &lw[1]));
    CK(cusolverDnDorgqr_bufferSize(c.q, g, p2, p2, Y, g, tau, &lw[2]));
    CK(cusolverDnDsyevd_bufferSize(c.q, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, p2, T, p2, w, &lw[3]));
    CK(cusolverDnSpotrf_bufferSize(c.q, CUBLAS_FILL_MODE_LOWER, p2, (float*)T, p2, &lw[4]));
    CK(cusolverDnSsyevd_bufferSize(c.q, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, p2, (float*)T, p2, (float*)w,
                                   &lw[5]));
    return std::max({4 * (i64)lw[0], 8 * (i64)lw[1], 8 * (i64)lw[2], 8 * (i64)lw[3], 4 * (i64)lw[4], 4 * (i64)lw[5]});
}

// cheb: the top p eigenvectors of C (fp32, g x g) into Y (fp64, g x p), by Chebyshev-filtered subspace iteration
// (Zhou & Saad's ChFSI) on b = 2p vectors: a step applies T_2 of C mapped from [0, c] to [-1, 1], c the smallest Ritz
// value of the block (C is PSD: [0, c] holds the unwanted part), then CholQR2; a Rayleigh-Ritz every RR_EVERY steps,
// in fp32, gives c and the residuals; stop when those of the top p are <= CHEB_TOL theta_1. Degree 2: T_2 at theta_1
// is ~5e4 times that at the bulk (Lymph), well inside fp32's precision; degree 3 reaches 1e7. Simulated on Lymph,
// pbmc68k and Lymph subsamples (round3/gpueig/sim2.py): 6-24 steps, final rho 1.1-1.3e-7 after the fp64 RR (ssyevdx's
// basis 7-9e-8). Returns false (Y unset) after CHEB_MAX steps or when CholQR fails (C of rank < b): then ssyevdx.
constexpr int RR_EVERY = 3, CHEB_MAX = 60;
constexpr float CHEB_TOL = 1e-6f;
bool cheb(Ctx& c, int g, int p, const float* C, const Bufs& L, const Dev& D, const Dev& Wk, const int* lw, double* Y,
          int* steps) {
    const int b = 2 * p, grid = 8 * c.sms;
    const i64 gb = (i64)g * b;
    float *Q = D.at<float>(L.cq), *Y0 = D.at<float>(L.cy0), *Y1 = D.at<float>(L.cy1), *CQ = D.at<float>(L.ccq);
    float *T = D.at<float>(L.cT), *Z = D.at<float>(L.cZ), *w = D.at<float>(L.cw), *t = D.at<float>(L.ct);
    float *r = D.at<float>(L.cr), *wk = Wk.at<float>(0);
    int* info = D.at<int>(L.info) + 4;
    const float one = 1, zero = 0;
    std::vector<int> inf(2);
    // Q <- Q R^-1, Q^T Q = R^T R, twice; false if Cholesky fails
    auto cholqr2 = [&](float* A) {
        for (int pass = 0; pass < 2; ++pass) {
            CK(cublasSsyrk(c.b, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, b, g, &one, A, g, &zero, T, b));
            CK(cusolverDnSpotrf(c.q, CUBLAS_FILL_MODE_LOWER, b, T, b, wk, lw[4], info + pass));
            CK(cublasStrsm(c.b, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, g, b, &one,
                           T, b, A, g));
        }
        CK(cudaMemcpyAsync(inf.data(), info, 8, cudaMemcpyDeviceToHost, c.s));
        CK(cudaStreamSynchronize(c.s));
        return inf[0] == 0 && inf[1] == 0;
    };
    std::vector<float> th(b), res(p);
    // Rayleigh-Ritz in fp32: Q <- Q Z, CQ <- C Q Z, t the Ritz values largest first; th, res on the host
    auto rr = [&] {
        CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, g, &one, C, g, Q, g, &zero, CQ, g));
        CK(cublasSgemm(c.b, CUBLAS_OP_T, CUBLAS_OP_N, b, b, g, &one, Q, g, CQ, g, &zero, T, b));
        CK(cusolverDnSsyevd(c.q, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, b, T, b, w, wk, lw[5], info + 2));
        flip<<<grid, 256, 0, c.s>>>(T, w, b, Z, t);
        CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, b, &one, Q, g, Z, b, &zero, Y0, g));
        CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, b, &one, CQ, g, Z, b, &zero, Y1, g));
        std::swap(Q, Y0), std::swap(CQ, Y1);
        resid<<<p, 256, 0, c.s>>>(CQ, Q, t, g, r);
        CK(cudaMemcpyAsync(th.data(), t, 4 * b, cudaMemcpyDeviceToHost, c.s));
        CK(cudaMemcpyAsync(res.data(), r, 4 * p, cudaMemcpyDeviceToHost, c.s));
        CK(cudaMemcpyAsync(inf.data(), info + 2, 4, cudaMemcpyDeviceToHost, c.s));
        CK(cudaStreamSynchronize(c.s));
        return inf[0] == 0;
    };
    start<<<grid, 256, 0, c.s>>>(Q, gb);
    if (!cholqr2(Q)) return false;
    CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, g, &one, C, g, Q, g, &zero, Y1, g));  // one plain step
    std::swap(Q, Y1);
    if (!cholqr2(Q) || !rr()) return false;
    for (*steps = 0; *steps < CHEB_MAX;) {
        const float e = th[b - 1] / 2, h = e;  // [0, c] -> [-1, 1]
        if (!(h > 0)) return false;
        for (int q = 0; q < RR_EVERY; ++q, ++*steps) {
            // Y1 = (C Q - e Q) / h; Y0 = 2 (C Y1 - e Y1) / h - Q
            axpby<<<grid, 256, 0, c.s>>>(Y1, -e / h, Q, 0.f, nullptr, gb);
            const float ih = 1 / h, ih2 = 2 / h;
            CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, g, &ih, C, g, Q, g, &one, Y1, g));
            axpby<<<grid, 256, 0, c.s>>>(Y0, -2 * e / h, Y1, -1.f, Q, gb);
            CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, g, &ih2, C, g, Y1, g, &one, Y0, g));
            std::swap(Q, Y0);
            if (!cholqr2(Q)) return false;
        }
        if (!rr()) return false;
        float m = 0;
        for (int j = 0; j < p; ++j) m = std::max(m, res[j]);
        if (m <= CHEB_TOL * th[0]) {
            first<<<grid, 256, 0, c.s>>>(Q, (i64)g * p, Y);
            return true;
        }
    }
    return false;
}

void pca(i64 n, i64 g, const i64* ptr, i64 nruns, const i64* runs, const uint16_t* idx, const void* val, bool val64,
         bool lent, int k, float* out, bool bounce) {
    if (n < 2 || k < 1 || 2 * (k + EXTRA) > g || g > G_MAX || ptr[0] != 0)
        throw Fail("epg_pca2: needs n >= 2, 2 (k + 16) <= g <= 4096, ptr[0] = 0");
    const i64 nnz = ptr[n];
    if (nnz == 0) {  // no HVG count in any cell: no direction to report
        std::memset(out, 0, sizeof(float) * n * k);
        return;
    }
    const bool prof = std::getenv("ECA_PCA_PROFILE");
    double t0 = secs();
    Ctx& c = ctx();
    auto mark = [&](const char* what) {
        if (!prof) return;
        CK(cudaStreamSynchronize(c.s));
        std::fprintf(stderr, "  gpu %-8s %8.2f ms\n", what, 1e3 * (secs() - t0));
        t0 = secs();
    };
    const int p = k + EXTRA, p2 = 2 * p, grid = 8 * c.sms;
    const i64 gg = g * g, np = (n + SR - 1) / SR, esz = val64 ? 8 : 4;
    mark("ctx");
    // registered before the allocation, so unregistered after its cudaFree, which waits for the copies (also on a throw)
    const Pin pa(ptr, 8 * (n + 1));
    std::vector<std::unique_ptr<Pin>> pins;
    if (!lent) pin_runs(pins, idx, 2, nruns, runs), pin_runs(pins, val, (int)esz, nruns, runs);
    const Bufs L(n, g, nnz, k, val64);
    Dev D(L.off);
    i64 *dptr = D.at<i64>(L.ptr), *dcnt = D.at<i64>(L.cnt);
    uint16_t* didx = D.at<uint16_t>(L.idx);
    float* dval = D.at<float>(L.val);
    void* draw = val64 ? (void*)D.at<double>(L.raw) : (void*)dval;  // the values as selected
    double *dmu = D.at<double>(L.mu), *d = D.at<double>(L.d), *G = D.at<double>(L.G);
    double *ps = D.at<double>(L.ps), *pd = D.at<double>(L.pd), *pl = D.at<double>(L.pl), *ph = D.at<double>(L.ph);
    double *mg = D.at<double>(L.mg), *sd = D.at<double>(L.sd), *c0 = D.at<double>(L.c0);
    int *pc = D.at<int>(L.pc), *bad = D.at<int>(L.bad), *info = D.at<int>(L.info);
    float *s = D.at<float>(L.s), *panel = D.at<float>(L.panel), *ring = D.at<float>(L.ring), *Ce = D.at<float>(L.Ce);
    // one workspace for the four cuSOLVER calls, also taken before any work: an allocation that fails (NoRoom) leaves
    // nothing done on the device, and the caller runs the call on the CPU
    double *Y = D.at<double>(L.Y), *tau = D.at<double>(L.tau), *T = D.at<double>(L.T), *w = D.at<double>(L.w);
    float* W = D.at<float>(L.W);
    int meig = 0, lw[6];
    const i64 wbytes = work_bytes(c, (int)g, p, lw, Ce, W, Y, tau, T, w);
    Dev Wk(wbytes);
    mark("alloc");
    const auto H2D = cudaMemcpyHostToDevice;
    CK(cudaMemcpyAsync(dptr, ptr, 8 * (n + 1), H2D, c.h));
    for (i64 q = 0; q < nruns; ++q) {
        const i64 src = runs[3 * q], dst = runs[3 * q + 1], len = runs[3 * q + 2];
        CK(cudaMemcpyAsync(didx + dst, idx + src, 2 * len, H2D, c.h));
        CK(cudaMemcpyAsync((char*)draw + dst * esz, (const char*)val + src * esz, esz * len, H2D, c.h));
    }
    CK(cudaEventRecord(event(c, 0), c.h));
    CK(cudaMemsetAsync(ps, 0, 8 * np * g, c.s));
    CK(cudaMemsetAsync(pc, 0, 4 * np * g, c.s));
    CK(cudaMemsetAsync(pd, 0, 8 * np * g, c.s));
    CK(cudaMemsetAsync(bad, 0, 4, c.s));
    fill<<<grid, 256, 0, c.s>>>(pl, np * g, INFINITY);
    fill<<<grid, 256, 0, c.s>>>(ph, np * g, -INFINITY);
    CK(cudaStreamWaitEvent(c.s, event(c, 0), 0));
    mark("h2d");

    // the statistics and Xh (kern.hpp prep)
    const int gb = (int)((g + 255) / 256);
    if (val64) {
        statsA<double><<<(int)np, 256, 0, c.s>>>(dptr, didx, (const double*)draw, n, (int)g, ps, pc);
        combA<<<gb, 256, 0, c.s>>>(ps, pc, np, n, (int)g, mg, dcnt);
        statsB<double><<<(int)np, 256, 0, c.s>>>(dptr, didx, (const double*)draw, n, (int)g, mg, dcnt, pd, pl, ph);
    } else {
        statsA<float><<<(int)np, 256, 0, c.s>>>(dptr, didx, dval, n, (int)g, ps, pc);
        combA<<<gb, 256, 0, c.s>>>(ps, pc, np, n, (int)g, mg, dcnt);
        statsB<float><<<(int)np, 256, 0, c.s>>>(dptr, didx, dval, n, (int)g, mg, dcnt, pd, pl, ph);
    }
    combB<<<gb, 256, 0, c.s>>>(pd, pl, ph, np, n, (int)g, mg, dcnt, sd, c0, bad);
    int bad_h = 0;
    CK(cudaMemcpyAsync(&bad_h, bad, 4, cudaMemcpyDeviceToHost, c.s));
    CK(cudaStreamSynchronize(c.s));
    if (bad_h)
        throw Bad("X: values too large (pcs without scale: |x| > float32's max; otherwise squares > float64's)");
    CK(cudaMemsetAsync(ps, 0, 8 * np * g, c.s));
    if (val64)
        xform<double><<<(int)np, 256, 0, c.s>>>(dptr, didx, (const double*)draw, n, (int)g, mg, sd, c0, dval, ps);
    else
        xform<float><<<(int)np, 256, 0, c.s>>>(dptr, didx, dval, n, (int)g, mg, sd, c0, dval, ps);
    combM<<<gb, 256, 0, c.s>>>(ps, np, n, (int)g, dmu);
    std::vector<double> mu(g);
    CK(cudaMemcpyAsync(mu.data(), dmu, 8 * g, cudaMemcpyDeviceToHost, c.s));
    mark("xh");

    CK(cudaMemsetAsync(G, 0, 8 * gg, c.s));
    shift<<<gb, 256, 0, c.s>>>(dcnt, dmu, n, (int)g, s, d);
    const float one = 1, zero = 0;
    int slots = 0;
    for (i64 r0 = 0; r0 < n; r0 += PANEL) {
        const int rows = (int)std::min<i64>(PANEL, n - r0);
        densify<<<(rows * 32 + 255) / 256, 256, 0, c.s>>>(dptr, didx, dval, s, r0, rows, (int)g, panel);
        CK(cublasSsyrk(c.b, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, (int)g, rows, &one, panel, (int)g, &zero,
                       ring + slots * gg, (int)g));
        if (++slots == KRING || r0 + PANEL >= n) {
            reduce<<<grid, 256, 0, c.s>>>(ring, slots, (int)g, G);
            slots = 0;
        }
    }
    mark("gram");

    double *C64 = c.f64 ? D.at<double>(L.Ca) : nullptr, *CQ = D.at<double>(L.CQ);
    float* Ca = c.f64 ? nullptr : D.at<float>(L.Ca);
    centre<<<grid, 256, 0, c.s>>>(G, d, n, (int)g, C64, Ce, Ca);
    CK(cudaMemsetAsync(info, 0, 4 * 8, c.s));
    int steps = -1;
    const bool fast = cheb(c, (int)g, p, Ce, L, D, Wk, lw, Y, &steps);
    if (!fast) {
        CK(cusolverDnSsyevdx(c.q, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_LOWER, (int)g, Ce,
                             (int)g, 0.f, 0.f, (int)g - p + 1, (int)g, &meig, W, Wk.at<float>(0), lw[0], info));
        if (meig != p) throw Fail("ssyevdx: " + std::to_string(meig) + " eigenpairs, not " + std::to_string(p));
        top<<<grid, 256, 0, c.s>>>(Ce, (int)g, p, Y);
    }
    mark(fast ? "cheb" : "evdx");

    // Rayleigh-Ritz on span[V0, C V0], fp64 basis
    float *Q32 = D.at<float>(L.Q32), *R32 = D.at<float>(L.R32);
    apply(c, (int)g, p, C64, Ca, Y, Q32, R32, Y + g * p);
    CK(cusolverDnDgeqrf(c.q, (int)g, p2, Y, (int)g, tau, Wk.at<double>(0), lw[1], info + 1));
    CK(cusolverDnDorgqr(c.q, (int)g, p2, p2, Y, (int)g, tau, Wk.at<double>(0), lw[2], info + 2));
    apply(c, (int)g, p2, C64, Ca, Y, Q32, R32, CQ);
    const double one64 = 1, zero64 = 0;
    CK(cublasDgemm(c.b, CUBLAS_OP_T, CUBLAS_OP_N, p2, p2, (int)g, &one64, Y, (int)g, CQ, (int)g, &zero64, T, p2));
    symm<<<(p2 * p2 + 255) / 256, 256, 0, c.s>>>(T, p2);
    CK(cusolverDnDsyevd(c.q, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, p2, T, p2, w, Wk.at<double>(0), lw[3],
                        info + 3));
    double* Vk = D.at<double>(L.Vk);  // the top k Ritz vectors, ascending: Q Y[:, p2 - k ..]
    CK(cublasDgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, (int)g, k, p2, &one64, Y, (int)g, T + (i64)(p2 - k) * p2, p2,
                   &zero64, Vk, (int)g));
    std::vector<double> V((size_t)g * k), th(k), Vh((size_t)g * k), m(k, 0.0);
    int inf[4];
    CK(cudaMemcpyAsync(Vh.data(), Vk, 8 * g * k, cudaMemcpyDeviceToHost, c.s));
    CK(cudaMemcpyAsync(th.data(), w + p2 - k, 8 * k, cudaMemcpyDeviceToHost, c.s));
    CK(cudaMemcpyAsync(inf, info, sizeof inf, cudaMemcpyDeviceToHost, c.s));
    CK(cudaStreamSynchronize(c.s));
    for (int i = 0; i < 4; ++i)
        if (inf[i]) throw Fail("cuSOLVER info " + std::to_string(inf[i]) + " in step " + std::to_string(i));
    mark("rr");

    // Largest first; zero columns below the kernels' resolution (DESIGN v2 §2.6); sign rule A (DESIGN v2 §1.3: in
    // each column the loading of largest magnitude positive, ties to the lower gene); m = mu^T V in a fixed order.
    std::reverse(th.begin(), th.end());
    for (double& t : th) t = std::max(t, 0.0);
    for (int j = 0; j < k; ++j) {
        const double* v = &Vh[(size_t)(k - 1 - j) * g];
        const bool live = th[0] > 0 && th[j] > ZERO * th[0];
        i64 best = 0;
        for (i64 i = 1; i < g; ++i)
            if (std::fabs(v[i]) > std::fabs(v[best])) best = i;
        const double sg = !live ? 0.0 : v[best] < 0 ? -1.0 : 1.0;
        for (i64 i = 0; i < g; ++i) V[i * k + j] = sg * v[i];
        for (i64 i = 0; i < g; ++i) m[j] += mu[i] * V[i * k + j];
    }
    double *dV = D.at<double>(L.V), *dm = D.at<double>(L.m);
    float* S = D.at<float>(L.S);
    CK(cudaMemcpyAsync(dV, V.data(), 8 * g * k, cudaMemcpyHostToDevice, c.s));
    CK(cudaMemcpyAsync(dm, m.data(), 8 * k, cudaMemcpyHostToDevice, c.s));
    const int pblocks = (int)((32 * n + 255) / 256);
    for (int j0 = 0; j0 < k; j0 += 64) {
        const int kb = std::min(64, k - j0);
        if (kb <= 32)
            project<1><<<pblocks, 256, 0, c.s>>>(dptr, didx, dval, dV, dm, n, k, j0, kb, S);
        else
            project<2><<<pblocks, 256, 0, c.s>>>(dptr, didx, dval, dV, dm, n, k, j0, kb, S);
    }
    CK(cudaGetLastError());
    mark("project");
    {
        // into the page-locked bounce buffer, or registered: step 1 measured 31 ms for 120 MB of untouched np.empty (24
        // of them the page faults) against 53 ms pageable (L40S, job 54893986)
        std::unique_ptr<Pin> o(bounce ? nullptr : new Pin(out, 4 * n * k));
        CK(cudaMemcpyAsync(out, S, 4 * n * k, cudaMemcpyDeviceToHost, c.s));
        CK(cudaStreamSynchronize(c.s));
    }
    mark("d2h");
    if (prof)
        std::fprintf(stderr, "  gpu n %lld g %lld nnz %lld k %d device %lld B: theta1 %.6e theta_k %.6e, C V in %s, %s\n",
                     (long long)n, (long long)g, (long long)nnz, k, (long long)(L.off + wbytes), th[0], th[k - 1],
                     c.f64 ? "fp64" : "fp32", fast ? ("cheb " + std::to_string(steps) + " steps").c_str() : "ssyevdx");
}
}  // namespace

EXPORT int epg_pca2(int64_t n, int64_t g, const int64_t* ptr, int64_t nruns, const int64_t* runs, const uint16_t* idx,
                    const void* val, int val64, int lent, int k, float* out, int bounce, char* err, int errlen) {
    try {
        pca(n, g, ptr, nruns, runs, idx, val, val64, lent, k, out, bounce);
        return 0;
    } catch (const NoRoom& e) {
        std::snprintf(err, errlen, "%s", e.what());
        return 2;
    } catch (const Bad& e) {
        std::snprintf(err, errlen, "%s", e.what());
        return 3;
    } catch (const std::exception& e) {
        std::snprintf(err, errlen, "%s", e.what());
        cudaGetLastError();
        return 1;
    }
}

EXPORT int epg_ready(int64_t bytes, char* err, int errlen) {
    try {
        ctx();
        size_t free = 0, total = 0;
        CK(cudaMemGetInfo(&free, &total));
        if ((int64_t)free < bytes) {  // e.g. a cupy / RMM pool of this process holds it
            std::snprintf(err, errlen, "not enough free device memory (%lld MiB needed, %lld MiB free)",
                          (long long)(bytes >> 20), (long long)(free >> 20));
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(err, errlen, "GPU not available: %s", e.what());
        cudaGetLastError();
        return 1;
    }
}

EXPORT int64_t epg_device_memory(void) {
    int nd = 0;
    cudaDeviceProp p;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0 || cudaGetDeviceProperties(&p, 0) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return (int64_t)p.totalGlobalMem;
}

// What pca() allocates, plus HEADROOM (top of file) for what CUDA takes during the call.
EXPORT int64_t epg_bytes(int64_t n, int64_t g, int64_t nnz, int k, int val64) {
    const i64 base = Bufs(n, g, nnz, k, val64).off + HEADROOM;
    if (base > 0.8 * epg_device_memory())  // too big for the card whatever the workspace: no CUDA context for it
        return base;
    i64 w;
    try {
        int lw[6];
        w = work_bytes(ctx(), (int)g, k + EXTRA, lw);
    } catch (const std::exception&) {  // no context (no device, fork()ed child): epg_ready reports why
        cudaGetLastError();
        w = 8 * (1 + 6 * g + 2 * g * g);  // twice LAPACK's ssyevd lwork bound
    }
    return Bufs(n, g, nnz, k, val64).off + w + HEADROOM;
}

EXPORT void* epg_host_alloc(int64_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, (size_t)std::max<int64_t>(bytes, 1), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return p;
}

EXPORT void epg_host_free(void* p) {
    if (p) cudaFreeHost(p);
}
