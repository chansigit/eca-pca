// The GPU engine (DESIGN v2 §5, M2): statistics -> Xh -> explicit Gram -> sy32r -> projection, from the entries the
// host K1 selected.
//  0. The selected entries to the device (K1's staging area: page-locked, or registered for the copy), compact; with
//     every gene kept, each K1 block as K1 finishes it (epg_open / epg_put). The gene statistics and Xh as K1 computes
//     them (kern.hpp prep), each sum over fixed panels of rows_p(n) rows added in panel order: m, sd, the clip offset,
//     Xh = clip((x - m) / sd, +-10) - clip(-m / sd, +-10), mu its column means.
//  1. Xh's rows come back sorted by gene rank (genes by count, descending), so the genes of a 32-rank tile are
//     contiguous in each row (off: where each tile starts).
//  2. Gram, split at a rank D chosen by a cost model (round4 PLAN-hybrid.md): the genes of rank < D (the dense ones)
//     by 1024-row panels densified in fp32 with only the dense columns shifted (borrow-verdicts #3), each panel's Gram
//     (batched SGEMM of 256 x 256 tiles up to D = TBMAX, else SSYRK) into a ring of fp32 slots, the slots added in
//     panel order into the fp64 G, lower triangle only (borrow-verdicts #4: the sum starts from G, so the bits do not
//     depend on the ring's size); every pair with a gene of rank >= D from the sparse entries, as integer sums of
//     rounded products (sgram): exact, so in any order.
//  3. C = (G - n d d^T) / (n - 1), d = mu - s, in fp64, both triangles from one expression.
//  4. sy32r: the top p = k + 16 of fl32(C) (borrow-verdicts #9) by Chebyshev-filtered subspace iteration (cheb(); the
//     dense ssyevdx, 52 ms at g = 3000 on L40S, only when it does not converge), then one Rayleigh-Ritz on
//     span[V0, C V0] in an fp64 basis (gpu.md §5.1-5.2: ssyevd alone had rho up to 8.5e-7; with the RR <= 1.6e-7).
//  5. Sign rule A on the host, S = Xh V - 1 (mu^T V) with products and sums in fp64, float32 out.
// Deterministic on one card: no floating-point atomics, every sum in a fixed order, cuBLAS PEDANTIC, cuSOLVER
// DETERMINISTIC_RESULTS, one stream for the work. K1's threads may epg_put in any order, each block to its own place,
// and the work waits for all of them: nothing here depends on the caller's thread count.
#include "eca_pca_gpu.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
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
constexpr int XT = 256, XE = G_MAX / XT;  // xform's threads; a row's entries (<= g) per thread
constexpr int DMIN = 256;   // the densest genes always go to SSYRK: v4's rounding errors on them add up (PLAN-hybrid.md)
constexpr int DSTEP = 256;  // the cost model's candidates: D = d0, d0 + DSTEP, .. and g
constexpr double RHO = 55;  // SSYRK FMAs per sparse pair at equal time (L40S ~60, 2080 Ti ~51: round4 hyb jobs)
constexpr int RS = 4;       // sgram's row shares per tile pair
constexpr int MAXPR = 2048; // tile pairs: (g - DMIN) / 256 A tiles x g / 32 B tiles
constexpr int MAXTB = 4096; // the tile-batched dense Gram's GEMMs per batch
// the dense Gram by batched SGEMM of 256 x 256 tiles up to D = TBMAX, else SSYRK, whose small-D panels run far below
// peak (round4 h4, lymph D 1024: 2080 Ti 15.8 ms against 20.9, V100 14.5 against 24.5; mb L40S: batched ahead to
// D 1024, SSYRK from 1536)
constexpr int TBMAX = 1024;
// cheb's Grams (CholQR's Q^T Q, the Rayleigh-Ritz's Q^T C Q) by SGEMM over CNB row chunks, the partials summed in order
// in fp64: SSYRK ran at 10x the time (mb: 2080 Ti, L40S), and its fp32 sums left residuals at ~CHEB_TOL, where the
// steps went chaotic (24-51) and lineage_CD4T, lineage_Tcell never converged (ssyevdx, 240-340 ms; round4 h6)
constexpr int CNB = 24;

struct Fail : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// cudaMalloc out of memory (pca() allocates everything first, before any work), or a fallback that cannot have cuSOLVER
// (Work): the call runs again on the CPU; out is written only at the end
struct NoRoom : Fail {
    using Fail::Fail;
};
struct Bad : Fail {  // the input: squares beyond float64 (K1's check)
    using Fail::Fail;
};
struct Skip : Fail {  // epg_pca_dev: not for the GPU (no device, not enough memory, too few entries): the CPU runs it
    using Fail::Fail;
};
struct Unsorted : Fail {  // epg_pca_dev: some row's gene numbers not strictly increasing
    using Fail::Fail;
};

// numpy's OpenBLAS dsyevd, ssyevd, dpotrf (ILP64, Fortran ABI), set by dispatch.cpp (epg_lapack): the small dense
// problems (cheb's b x b eigenproblems, the final 2p x 2p one, cholqr_basis's p x p Choleskys) on the host, where they
// take 0.3-1.6 ms against cuSOLVER's 1-5 ms of launches (round5 mb1: L40S, 2080 Ti, b = 46-132). dispatch.cpp pins
// OpenBLAS to one thread for the call (engine.cpp checks it afterwards): the bits do not depend on the thread count.
using Syevd = void (*)(const char*, const char*, const int64_t*, double*, const int64_t*, double*, double*,
                       const int64_t*, int64_t*, const int64_t*, int64_t*, size_t, size_t);
using Ssyevd = void (*)(const char*, const char*, const int64_t*, float*, const int64_t*, float*, float*,
                        const int64_t*, int64_t*, const int64_t*, int64_t*, size_t, size_t);
using Potrf = void (*)(const char*, const int64_t*, double*, const int64_t*, int64_t*, size_t);
Syevd host_syevd = nullptr;
Ssyevd host_ssyevd = nullptr;
Potrf host_potrf = nullptr;
// T (m x m, column-major, its lower triangle read) <- its eigenvectors; w the eigenvalues, ascending
void eigh(int m, double* T, double* w) {
    const i64 M = m, lwork = 1 + 6 * M + 2 * M * M, liwork = 3 + 5 * M;
    std::vector<double> work(lwork);
    std::vector<i64> iwork(liwork);
    i64 info = 0;
    if (!host_syevd) throw Fail("no host dsyevd (epg_lapack)");
    host_syevd("V", "L", &M, T, &M, w, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
    if (info) throw Fail("dsyevd info " + std::to_string(info));
}
// the same in fp32 (cheb's Rayleigh-Ritz); false when it fails (cheb then gives up: ssyevdx)
bool eighf(int m, float* T, float* w) {
    const i64 M = m, lwork = 1 + 6 * M + 2 * M * M, liwork = 3 + 5 * M;
    std::vector<float> work(lwork);
    std::vector<i64> iwork(liwork);
    i64 info = 0;
    if (!host_ssyevd) throw Fail("no host ssyevd (epg_lapack)");
    host_ssyevd("V", "L", &M, T, &M, w, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
    return info == 0;
}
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
// the interpreter's teardown). cuBLAS (and cuSOLVER, sol()) on one stream, in their deterministic modes (DESIGN v2
// §5.5).
struct Ctx {
    pid_t pid = getpid();
    cudaStream_t s = nullptr, h = nullptr;  // h: the H2D copies
    std::vector<cudaEvent_t> ev;  // one per H2D chunk, grown as needed
    cublasHandle_t b = nullptr;
    int dev, sms;  // dev: the device the context was made on (the caller thread's then)
    bool f64;  // C Q by DGEMM where fp64 is fast (V100, H100), else SGEMM (DESIGN v2 §5.1 step 4)
    int ib;    // sgram's A tile: 512 genes where a block may have 64 KiB of shared memory (round4: faster), else 256
    bool flat;   // sgramf (Ampere on) instead of sgram (round 9)
    bool cholk;  // cheb's Cholesky by the chol kernel from Turing on, else spotrf (round4 mb, b 52 / 92 / 132: 2080 Ti
                // 32 / 45 / 85 us against 74 / 86 / 142, L40S 18 / 33 / 60 against 44 / 67 / 109; V100 27 / 49 / 82
                // against 27 / 37 / 63)
    Ctx() {
        try {
            init();
        } catch (...) {  // the static stays unbuilt and the next call builds it again: free what this attempt made
            if (b) cublasDestroy(b);
            if (h) cudaStreamDestroy(h);
            if (s) cudaStreamDestroy(s);
            cudaGetLastError();
            throw;
        }
    }
    void init() {
        cudaDeviceProp p;
        CK(cudaGetDevice(&dev));
        CK(cudaGetDeviceProperties(&p, dev));
        size_t free = 0, total = 0;
        CK(cudaMemGetInfo(&free, &total));
        if ((i64)free < HEADROOM)  // no handles made: the next call tries again (see HEADROOM)
            throw Fail("only " + std::to_string(free >> 20) + " MiB free device memory");
        sms = p.multiProcessorCount;
        f64 = p.singleToDoublePrecisionPerfRatio <= 4;
        ib = p.sharedMemPerBlockOptin >= 32 * 512 * 4 ? 512 : 256;
        cholk = 10 * p.major + p.minor >= 75;
        flat = p.major >= 8;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&h, cudaStreamNonBlocking));
        CK(cublasCreate(&b));
        CK(cublasSetStream(b, s));
        CK(cublasSetMathMode(b, CUBLAS_PEDANTIC_MATH));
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

// cuSOLVER, for the fallbacks only (cheb's Choleskys before Turing or past CHOL_MAX, ssyevdx when cheb does not
// converge, Householder when cholqr_basis fails): loaded on first use, not linked. Linked, it and what it needs
// (cuSPARSE, nvJitLink) took ~300 ms of each process's first call in a fresh apptainer exec, the image's squashfs
// decompressed anew there (L40S, round8 d3: cuBLAS alone 265 ms, with cuSOLVER's chain 570). It cannot load, or
// its handle cannot be made: NoRoom, so the call runs again on the CPU (nothing is written to out before the end).
struct Sol {
    cusolverDnHandle_t q = nullptr;
#define SOLF(X)                                                                                                       \
    X(cusolverDnCreate) X(cusolverDnSetStream) X(cusolverDnSetDeterministicMode) X(cusolverDnSsyevdx_bufferSize)     \
        X(cusolverDnSsyevdx) X(cusolverDnDgeqrf_bufferSize) X(cusolverDnDgeqrf) X(cusolverDnDorgqr_bufferSize)        \
            X(cusolverDnDorgqr) X(cusolverDnSpotrf_bufferSize) X(cusolverDnSpotrf)
#define SOLM(f) decltype(&::f) f = nullptr;
    SOLF(SOLM)
};
Sol& sol(Ctx& c) {
    static Sol S;  // calls are serialised (the binding's lock); a failed attempt leaves q null for the next to retry
    if (S.q) return S;
    // its handle and lazily loaded kernels need room (HEADROOM), asked once, at the load: loaded, a later call whose
    // caller's pool holds the device (test_device_input) runs as when cuSOLVER was linked and made with the context
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    if ((i64)fr < HEADROOM) throw NoRoom("cuSOLVER: not enough free device memory");
    Sol t;
    void* h = dlopen("libcusolver.so.11", RTLD_NOW | RTLD_LOCAL);  // this library's RUNPATH: the wheel's nvidia dirs
    if (!h) throw NoRoom(std::string("cuSOLVER: ") + dlerror());
#define SOLL(f) \
    if (!(*(void**)&t.f = dlsym(h, #f))) throw NoRoom("cuSOLVER lacks " #f);
    SOLF(SOLL)
    if (t.cusolverDnCreate(&t.q) != CUSOLVER_STATUS_SUCCESS) throw NoRoom("cusolverDnCreate failed");
    if (t.cusolverDnSetStream(t.q, c.s) != CUSOLVER_STATUS_SUCCESS ||
        t.cusolverDnSetDeterministicMode(t.q, CUSOLVER_DETERMINISTIC_RESULTS) != CUSOLVER_STATUS_SUCCESS)
        throw Fail("cuSOLVER: stream or deterministic mode not set");
    return S = t;
}

// ---- kernels --------------------------------------------------------------------------------------------------
#define GRID_STRIDE(e, m) for (i64 e = blockIdx.x * (i64)blockDim.x + threadIdx.x; e < (m); e += (i64)gridDim.x * blockDim.x)

// The gene statistics (kern.hpp prep, mode pca) and Xh's column sums, by gene ranges: a warp owns TPW tiles of 32
// columns (genes; ranks once xform has run), 32 TPW partials in shared memory, and walks the rows of its panel in
// order, its lanes over the row's entries in those tiles (off[r][t]: the row's entries before tile t; a row's columns
// are distinct, so no two lanes add into one partial at once, and __syncwarp orders the rows). So each partial adds
// its entries in row order, every panel's warps run at once with no block barrier (a block per panel behind a barrier
// per row kept one row per block in flight: 2080 Ti Lymph 6.5 ms statistics, 12.9 ms xform), and the fp64 arithmetic
// runs a lane per entry (a lane per column left most lanes idle, which costs where fp64 is slow: 2080 Ti Lymph 11.8 ms
// statistics; round4 h10; this: 6.6 ms statistics, 5.7 ms xform, h11). The partials of panel b are at b g ..; comb*
// add them in panel order.
constexpr int SW = 8, TPW = 4;  // warps per block, tiles per warp
constexpr i64 NPAN = 512;       // panels at most, of 64 rows at least
i64 rows_p(i64 n) { return std::max<i64>(64, (n + NPAN - 1) / NPAN); }

// off[r][t] = the row's entries in tiles < t (genes < 32 t), t = 0 .. n32: K1's rows are sorted. A warp a row
__global__ void tiles(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, i64 n, int n32,
                      uint16_t* __restrict__ off) {
    const int lane = threadIdx.x & 31;
    const i64 nw = ((i64)gridDim.x * blockDim.x) >> 5;
    for (i64 r = (blockIdx.x * (i64)blockDim.x + threadIdx.x) >> 5; r < n; r += nw) {
        const i64 e0 = ptr[r];
        const int E = (int)(ptr[r + 1] - e0);
        uint16_t* o = off + r * (n32 + 1);
        for (int i = lane; i <= E; i += 32) {  // entry i starts the tiles after its predecessor's, up to its own
            const int cur = i < E ? idx[e0 + i] >> 5 : n32, prev = i > 0 ? idx[e0 + i - 1] >> 5 : -1;
            for (int t = prev + 1; t <= cur; ++t) o[t] = (uint16_t)i;
        }
    }
}

// Q 0: sums and counts of x (pa, pi); 1: squared deviations from m, and the extremes of the genes with n nonzeros (pa,
// pb, ph); 2 (x = Xh, columns = ranks): sums and sums of squares (pa, pb)
template <class V, int Q>
__global__ void __launch_bounds__(SW * 32)
    tstats(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const V* __restrict__ x,
           const uint16_t* __restrict__ off, i64 n, i64 rp, int n32, int g, const double* __restrict__ m,
           const i64* __restrict__ cnt, double* __restrict__ pa, double* __restrict__ pb, double* __restrict__ ph,
           int* __restrict__ pi) {
    constexpr int W = 32 * TPW;
    __shared__ double sa[SW][W], sb[SW][Q == 0 ? 1 : W], sh[SW][Q == 1 ? W : 1], sm[SW][Q == 1 ? W : 1];
    __shared__ int sk[SW][Q == 0 ? W : 1];
    __shared__ bool sf[SW][Q == 1 ? W : 1];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, t0 = (blockIdx.y * SW + w) * TPW;
    if (t0 >= n32) return;  // the whole warp
    const int t1 = min(t0 + TPW, n32), j0 = 32 * t0;
    for (int c = lane; c < W; c += 32) {
        const int j = j0 + c;
        sa[w][c] = 0;
        if (Q == 0) sk[w][c] = 0;
        if (Q == 1)
            sb[w][c] = INFINITY, sh[w][c] = -INFINITY, sm[w][c] = j < g ? m[j] : 0, sf[w][c] = j < g && cnt[j] == n;
        if (Q == 2) sb[w][c] = 0;
    }
    __syncwarp();
    const i64 r0 = blockIdx.x * rp, r1 = min(n, r0 + rp);
    for (i64 r = r0; r < r1; ++r) {
        const i64 e0 = ptr[r];
        const uint16_t* o = off + r * (n32 + 1);
        const int a = o[t0], b = o[t1];
        for (int e = a + lane; e < b; e += 32) {
            const int c = idx[e0 + e] - j0;
            const double v = (double)x[e0 + e];
            if (Q == 0) sa[w][c] += v, sk[w][c] += 1;
            if (Q == 1) {
                const double d = v - sm[w][c];
                sa[w][c] += d * d;
                if (sf[w][c]) sb[w][c] = v < sb[w][c] ? v : sb[w][c], sh[w][c] = sh[w][c] < v ? v : sh[w][c];
            }
            if (Q == 2) sa[w][c] += v, sb[w][c] += v * v;
        }
        __syncwarp();  // the next row may hold the same columns in other lanes
    }
    const i64 ob = (i64)blockIdx.x * g;
    for (int c = lane; c < W; c += 32) {
        const int j = j0 + c;
        if (j >= g) continue;
        pa[ob + j] = sa[w][c];
        if (Q == 0) pi[ob + j] = sk[w][c];
        if (Q >= 1) pb[ob + j] = sb[w][c];
        if (Q == 1) ph[ob + j] = sh[w][c];
    }
}
// m = sum / n, cnt = nonzeros
__global__ void combA(const double* __restrict__ ps, const int* __restrict__ pc, i64 np, i64 n, int g,
                      double* __restrict__ m, i64* __restrict__ cnt) {
    GRID_STRIDE(j, g) {
        double s = 0;
        i64 k = 0;
#pragma unroll 8
        for (i64 b = 0; b < np; ++b) s += ps[b * g + j], k += pc[b * g + j];
        m[j] = s / (double)n, cnt[j] = k;
    }
}
// sd (ddof 1; 1 for a constant gene, decided exactly), the clip offset c0, m of a constant gene with n nonzeros; bad
// when the squares overflow fp64 (K1 raises "values too large")
__global__ void combB(const double* __restrict__ pd, const double* __restrict__ pl, const double* __restrict__ ph,
                      i64 np, i64 n, int g, double* __restrict__ m, const i64* __restrict__ cnt,
                      double* __restrict__ sd, double* __restrict__ c0, int* __restrict__ bad) {
    GRID_STRIDE(j, g) {
        double s = 0, l = INFINITY, h = -INFINITY;
#pragma unroll 8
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
// Xh (float32) = clip((x - m) / sd, +-10) - c0, in place, each row sorted by rank (idx gets the ranks, xh the values;
// with V float, xh is x): a block a row holds it in registers, marks its ranks in 32-bit tile masks, and writes rank c
// at its tile's start + the marked ranks below c. off[r][t] = the row's entries of rank < 32 t, t <= n32. The order is
// a function of the input: deterministic.
template <class V>
__global__ void __launch_bounds__(XT) xform(const i64* __restrict__ ptr, uint16_t* idx, const V* x, i64 n,
                                            const int* __restrict__ rank, int n32, const double* __restrict__ m,
                                            const double* __restrict__ sd, const double* __restrict__ c0, float* xh,
                                            uint16_t* __restrict__ off) {
    // mk by row parity: row r clears its masks before the barrier that the block's previous row's last readers may not
    // have reached
    __shared__ unsigned mk2[2][G_MAX / 32];
    __shared__ int st[G_MAX / 32];
    int par = 0;
    for (i64 r = blockIdx.x; r < n; r += gridDim.x, par ^= 1) {
        unsigned* mk = mk2[par];
        for (int t = threadIdx.x; t < n32; t += XT) mk[t] = 0;
        __syncthreads();  // also: the previous row is done with st
        const i64 e0 = ptr[r], e1 = ptr[r + 1];
        int c[XE];
        float v[XE];
#pragma unroll
        for (int q = 0; q < XE; ++q) {
            const i64 e = e0 + threadIdx.x + q * XT;
            if (e < e1) {
                const int j = idx[e];
                double t = ((double)x[e] - m[j]) / sd[j];
                t = t < -10.0 ? -10.0 : 10.0 < t ? 10.0 : t;
                v[q] = (float)(t - c0[j]);
                c[q] = rank[j];
                atomicOr(&mk[c[q] >> 5], 1u << (c[q] & 31));
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) {  // st: the exclusive scan of the tiles' counts
            const int lane = threadIdx.x;
            int carry = 0;
            for (int t0 = 0; t0 < n32; t0 += 32) {
                const int t = t0 + lane, k = t < n32 ? __popc(mk[t]) : 0;
                int y = k;
                for (int o = 1; o < 32; o <<= 1) {
                    const int z = __shfl_up_sync(0xffffffffu, y, o);
                    if (lane >= o) y += z;
                }
                if (t < n32) st[t] = carry + y - k, off[r * (n32 + 1) + t] = (uint16_t)(carry + y - k);
                carry += __shfl_sync(0xffffffffu, y, 31);
            }
            if (lane == 0) off[r * (n32 + 1) + n32] = (uint16_t)carry;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < XE; ++q) {
            const i64 e = e0 + threadIdx.x + q * XT;
            if (e < e1) {
                const int t = c[q] >> 5;
                const i64 o = e0 + st[t] + __popc(mk[t] & ((1u << (c[q] & 31)) - 1));
                idx[o] = (uint16_t)c[q], xh[o] = v[q];
            }
        }
    }
}
// mu = the column means of Xh; q (rank order) = its column sums of squares; the partials in rank order
__global__ void combM(const double* __restrict__ ps, const double* __restrict__ pq, i64 np, i64 n, int g,
                      const int* __restrict__ rank, double* __restrict__ mu, double* __restrict__ q) {
    GRID_STRIDE(j, g) {
        const int rj = rank[j];
        double s = 0, s2 = 0;
#pragma unroll 8
        for (i64 b = 0; b < np; ++b) s += ps[b * g + rj], s2 += pq[b * g + rj];
        mu[j] = s / (double)n, q[rj] = s2;
    }
}

// The panels hold Xh - 1 s^T: a column in more than half the rows is shifted by s_j = fl32(mu_j), the others keep
// their exact zeros (borrow-verdicts #3, cuBLAS-order model: pbmc68k 1024 rows rho 3.3e-8, against 2.0e-7 unshifted
// and 4.6e-7 with every column centred). d = mu - s puts the centre back exactly: Xc^T Xc = G_s - n d d^T. s in rank
// order (the shifted genes have the top ranks), d in gene order.
__global__ void shift(const i64* __restrict__ cnt, const double* __restrict__ mu, const int* __restrict__ rank, i64 n,
                      int g, float* __restrict__ s, double* __restrict__ d) {
    GRID_STRIDE(j, g) {
        const float sj = 2 * cnt[j] > n ? (float)mu[j] : 0.f;
        s[rank[j]] = sj;
        d[j] = mu[j] - (double)sj;
    }
}

// ranks < D of rows r0 .. r0 + rows - 1 into the panel P, row-major rows x ld (= column-major ld x rows for SSYRK):
// a row's first off[r][dt] entries, dt = ceil(D / 32) (D is g or a multiple of 32), zeros in D .. ld - 1 and in the
// rows from n on; a warp a row
__global__ void densify(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const float* __restrict__ val,
                        const uint16_t* __restrict__ off, int n32, int dt, const float* __restrict__ s, i64 r0,
                        int rows, i64 n, int D, int ld, float* __restrict__ P) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= rows) return;
    float* o = P + (i64)w * ld;
    const bool live = r0 + w < n;
    for (int j = lane; j < ld; j += 32) o[j] = live && j < D ? -s[j] : 0.f;
    if (!live) return;
    __syncwarp();  // orders the fill before the scatter within the warp
    const i64 p = ptr[r0 + w];
    for (int e = lane, m = off[(r0 + w) * (n32 + 1) + dt]; e < m; e += 32) {
        const int j = idx[p + e];
        o[j] = val[p + e] - s[j];
    }
}

// G (fp64, lower triangle, column-major, ld g) = G + the nslots panel Grams (D x D, slots ld x ld) of the ring,
// added in panel order
__global__ void reduce(const float* __restrict__ R, int nslots, int D, int ld, int g, double* __restrict__ G) {
    const i64 dd = (i64)D * D, ll = (i64)ld * ld;
    GRID_STRIDE(e, dd) {
        const int i = (int)(e % D), j = (int)(e / D);
        if (i < j) continue;
        double a = G[i + (i64)j * g];
        for (int q = 0; q < nslots; ++q) a += (double)R[q * ll + i + (i64)j * ld];
        G[i + (i64)j * g] = a;
    }
}

// The cost model's sparse work for the candidate D = 32 dt[c]: P[c] = the pairs (i >= j, rank i >= D) of each row's
// entries, sum_r (m (m + 1) - t (t + 1)) / 2, t = off[r][dt[c]], m = off[r][n32]. Integer sums: deterministic.
struct Cand {
    int nc, dt[16];
};
__global__ void pairs(const uint16_t* __restrict__ off, i64 n, int n32, Cand cd, unsigned long long* __restrict__ P) {
    __shared__ unsigned long long sh[16];
    if (threadIdx.x < 16) sh[threadIdx.x] = 0;
    __syncthreads();
    unsigned long long a[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) a[c] = 0;
    GRID_STRIDE(r, n) {
        const uint16_t* o = off + r * (n32 + 1);
        const unsigned long long m = o[n32];
#pragma unroll
        for (int c = 0; c < 16; ++c)
            if (c < cd.nc) {
                const unsigned long long t = o[cd.dt[c]];
                a[c] += (m * (m + 1) - t * (t + 1)) / 2;
            }
    }
#pragma unroll
    for (int c = 0; c < 16; ++c)
        if (c < cd.nc) atomicAdd(&sh[c], a[c]);
    __syncthreads();
    if (threadIdx.x < cd.nc) atomicAdd(&P[threadIdx.x], sh[threadIdx.x]);
}

// sgram's scales. F: 2^F max q <= 2^61, so every |StS| 2^F < 2^62 (Cauchy-Schwarz) and the rounding terms below fit
// int64 as well. fb[p]: tile pair p's, 2^fb sqrt(qA qB) <= 2^31 - n - 4096, qA and qB the largest q (= sum_r S_ri^2)
// of its A and B tiles: a block's int32 sum of rounded products, <= sqrt(q_i q_j) 2^fb (1 + 2^-24) + n / 2, cannot
// overflow. At most F; 2^(F - fb) <= 2^32 / (1 - (n + 4096) 2^-31).
__global__ void scales(const double* __restrict__ q, int g, i64 n, int D, int IB, const int* __restrict__ pr,
                       int npr, int* __restrict__ F, int* __restrict__ fb) {
    __shared__ double mx[256];
    __shared__ int Fs;
    double a = 0;
    for (int j = threadIdx.x; j < g; j += 256) a = fmax(a, q[j]);
    mx[threadIdx.x] = a;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (threadIdx.x < h) mx[threadIdx.x] = fmax(mx[threadIdx.x], mx[threadIdx.x + h]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *F = Fs = mx[0] > 0 ? min(100, ilogb(0x1p61 / mx[0])) : 100;
    __syncthreads();
    for (int p = threadIdx.x; p < npr; p += 256) {
        const int A = pr[2 * p], B = pr[2 * p + 1];
        double qa = 0, qb = 0;
        for (int j = D + A * IB; j < min(g, D + (A + 1) * IB); ++j) qa = fmax(qa, q[j]);
        for (int j = 32 * B; j < min(g, 32 * B + 32); ++j) qb = fmax(qb, q[j]);
        const double x = qa > 0 && qb > 0 ? (0x1p31 - (double)n - 4096) / sqrt(qa * qb * (1 + 1e-6)) : INFINITY;
        fb[p] = isinf(x) ? Fs : min(Fs, ilogb(x));
    }
}

// StS (int64, rank order, lower: G[i + j g]) += sum_r round(S_ri S_rj 2^f) 2^(F - f) for i in tile pair p's A tile
// (IB ranks from D + A IB), j <= i in its B tile (32 ranks from 32 B), over blockIdx.y's share of the rows. In a block
// int32 sums in shared memory (2^f = 2^fb[p]: they cannot overflow), across blocks int64 atomics. Integer sums, so the
// order does not matter: deterministic. Lanes over the row's A-tile entries, the B tile's broadcast (round4 sgram4).
__global__ void __launch_bounds__(1024)
    sgram(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const float* __restrict__ S,
          const uint16_t* __restrict__ off, const int* __restrict__ pr, const int* __restrict__ fb,
          const int* __restrict__ F, i64 n, int n32, int g, int D, int IB, unsigned long long* __restrict__ G) {
    extern __shared__ unsigned sh4[];
    const int A = pr[2 * blockIdx.x], B = pr[2 * blockIdx.x + 1], f = fb[blockIdx.x];
    const float sc = ldexpf(1.f, f);
    for (int e = threadIdx.x; e < 32 * IB; e += blockDim.x) sh4[e] = 0;
    __syncthreads();
    const int I0 = D + A * IB, J0 = 32 * B, ta0 = I0 / 32, ta1 = min(ta0 + IB / 32, n32);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const i64 r0 = n * blockIdx.y / gridDim.y, r1 = n * (blockIdx.y + 1) / gridDim.y;
    // a warp takes 32 rows at a time, a lane each to read where the tiles start, and works through those with entries
    // in both tiles (most rows have none in a sparse tile pair)
    for (i64 rb = r0 + 32 * wid; rb < r1; rb += 32 * nw) {
        int a0l = 0, lal = 0, b0l = 0, lbl = 0;
        i64 pl = 0;
        if (rb + lane < r1) {
            const uint16_t* o = off + (rb + lane) * (n32 + 1);
            a0l = o[ta0], lal = o[ta1] - a0l, b0l = o[B], lbl = o[B + 1] - b0l, pl = ptr[rb + lane];
        }
        for (unsigned live = __ballot_sync(0xffffffffu, lal && lbl); live; live &= live - 1) {
        const int l = __ffs(live) - 1;
        const int a0 = __shfl_sync(0xffffffffu, a0l, l), la = __shfl_sync(0xffffffffu, lal, l);
        const int b0 = __shfl_sync(0xffffffffu, b0l, l), lb = __shfl_sync(0xffffffffu, lbl, l);
        const i64 p = __shfl_sync(0xffffffffu, pl, l);
        for (int jb = 0; jb < lb; jb += 32) {
            float bv = 0.f;
            int bc = 0;
            if (jb + lane < lb) bv = S[p + b0 + jb + lane], bc = idx[p + b0 + jb + lane];
            const int nb = min(32, lb - jb);
            for (int ib = 0; ib < la; ib += 32) {
                const bool act = ib + lane < la;
                float av = 0.f;
                int ac = 0;
                if (act) av = S[p + a0 + ib + lane], ac = idx[p + a0 + ib + lane];
                for (int j = 0; j < nb; ++j) {
                    const float bj = __shfl_sync(0xffffffffu, bv, j);
                    const int cj = __shfl_sync(0xffffffffu, bc, j);
                    if (act && ac >= cj)
                        atomicAdd(&sh4[(cj - J0) * IB + (ac - I0)], (unsigned)__float2int_rn(av * bj * sc));
                }
            }
        }
        }
    }
    __syncthreads();
    const i64 u = (i64)1 << (*F - f);
    for (int e = threadIdx.x; e < 32 * IB; e += blockDim.x) {
        const int i = I0 + e % IB, j = J0 + e / IB, v = (int)sh4[e];
        if (v && i < g) atomicAdd(&G[i + (i64)j * g], (unsigned long long)(v * u));
    }
}

// sgram's sums by a leaner loop (Ampere on; round 9: issue-bound on H100, ~19 instructions a product in sgram's loop):
// a row's A chunk shorter than 32 has its na x nb products spread over the lanes (q = lane + 32 i: a = q % na,
// b = q / na; sgram leaves 32 - na lanes idle), branch-free (a lane without a product adds 0 to a slot of its own),
// shared addresses from one base, the i >= j test only where the B tile reaches into the A tile. The same products
// rounded the same way into the same integer sums: the same bits as sgram. Volta and Turing keep sgram (2080 Ti:
// this one 2-23% slower there).
__global__ void __launch_bounds__(1024)
    sgramf(const i64* __restrict__ ptr, const uint16_t* __restrict__ idx, const float* __restrict__ S,
          const uint16_t* __restrict__ off, const int* __restrict__ pr, const int* __restrict__ fb,
          const int* __restrict__ F, i64 n, int n32, int g, int D, int IB, unsigned long long* __restrict__ G) {
    extern __shared__ unsigned sh4[];
    const int A = pr[2 * blockIdx.x], B = pr[2 * blockIdx.x + 1], f = fb[blockIdx.x];
    const float sc = ldexpf(1.f, f);
    for (int e = threadIdx.x; e < 32 * IB; e += blockDim.x) sh4[e] = 0;
    __syncthreads();
    const int I0 = D + A * IB, J0 = 32 * B, ta0 = I0 / 32, ta1 = min(ta0 + IB / 32, n32);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned sb = (unsigned)__cvta_generic_to_shared(sh4), dz = sb + 4u * lane, rs = 4u * IB;
    const bool diag = J0 + 32 > I0;
    const i64 r0 = n * blockIdx.y / gridDim.y, r1 = n * (blockIdx.y + 1) / gridDim.y;
    // a warp takes 32 rows at a time, a lane each to read where the tiles start, and works through those with entries
    // in both tiles (most rows have none in a sparse tile pair)
    for (i64 rb = r0 + 32 * wid; rb < r1; rb += 32 * nw) {
        int a0l = 0, lal = 0, b0l = 0, lbl = 0;
        i64 pl = 0;
        if (rb + lane < r1) {
            const uint16_t* o = off + (rb + lane) * (n32 + 1);
            a0l = o[ta0], lal = o[ta1] - a0l, b0l = o[B], lbl = o[B + 1] - b0l, pl = ptr[rb + lane];
        }
        for (unsigned live = __ballot_sync(0xffffffffu, lal && lbl); live; live &= live - 1) {
        const int l = __ffs(live) - 1;
        const int a0 = __shfl_sync(0xffffffffu, a0l, l), la = __shfl_sync(0xffffffffu, lal, l);
        const int b0 = __shfl_sync(0xffffffffu, b0l, l), lb = __shfl_sync(0xffffffffu, lbl, l);
        const i64 p = __shfl_sync(0xffffffffu, pl, l);
        for (int jb = 0; jb < lb; jb += 32) {
            float bv = 0.f;
            int bc = 0;
            if (jb + lane < lb) bv = S[p + b0 + jb + lane], bc = idx[p + b0 + jb + lane];
            const int nb = min(32, lb - jb);
            for (int ib = 0; ib < la; ib += 32) {
                const bool act = ib + lane < la;
                float av = 0.f;
                int ac = 0;
                if (act) av = S[p + a0 + ib + lane], ac = idx[p + a0 + ib + lane];
                const int na = min(32, la - ib);
                if (na < 32) {  // the na x nb products, lane q0 + lane: (a, b) = (q % na, q / na)
                    const int tot = na * nb, da = 32 % na, db = 32 / na;
                    int a = lane % na, b = lane / na;
                    for (int q0 = 0; q0 < tot; q0 += 32) {
                        const float x = __shfl_sync(0xffffffffu, av, a), y = __shfl_sync(0xffffffffu, bv, b);
                        const int cx = __shfl_sync(0xffffffffu, ac, a), cy = __shfl_sync(0xffffffffu, bc, b);
                        const bool ok = q0 + lane < tot && (!diag || cx >= cy);
                        const int v = __float2int_rn(x * y * sc);
                        const unsigned ad = sb + 4u * (unsigned)(cx - I0) + (unsigned)(cy - J0) * rs;
                        asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(ok ? ad : dz), "r"(ok ? v : 0) : "memory");
                        a += da, b += db;
                        if (a >= na) a -= na, ++b;
                    }
                    continue;
                }
                const unsigned ab = sb + 4u * (unsigned)(ac - I0) - (unsigned)J0 * rs;
                for (int j = 0; j < nb; ++j) {
                    const float bj = __shfl_sync(0xffffffffu, bv, j);
                    const int cj = __shfl_sync(0xffffffffu, bc, j);
                    const bool ok = act && (!diag || ac >= cj);
                    const int v = __float2int_rn(av * bj * sc);
                    asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(ok ? ab + (unsigned)cj * rs : dz), "r"(ok ? v : 0)
                                 : "memory");
                }
            }
        }
        }
    }
    __syncthreads();
    const i64 u = (i64)1 << (*F - f);
    for (int e = threadIdx.x; e < 32 * IB; e += blockDim.x) {
        const int i = I0 + e % IB, j = J0 + e / IB, v = (int)sh4[e];
        if (v && i < g) atomicAdd(&G[i + (i64)j * g], (unsigned long long)(v * u));
    }
}

// C = (G - n d d^T) / (n - 1) in gene order, from G's lower triangle in rank order: where both ranks are < D, G is the
// panels' fp64 sum and d = mu - s; elsewhere G holds the int64 StS 2^F of unshifted genes, so G = StS 2^-F and d = mu
// (for j < D shifted by s_j the panels would hold StS - n s_j mu_i: the same C). (i, j) and (j, i) evaluate the same
// expression, so C is exactly symmetric. C64 (fp64) and Ca (fp32) for the products, either may be null; Ce (fp32) for
// the eigensolver.
__global__ void centre(const double* __restrict__ G, const double* __restrict__ d, const double* __restrict__ mu,
                       const int* __restrict__ rank, int D, const int* __restrict__ F, i64 n, int g,
                       double* __restrict__ C64, float* __restrict__ Ce, float* __restrict__ Ca) {
    const double sc = D < g ? ldexp(1.0, -*F) : 0.0;
    GRID_STRIDE(e, (i64)g * g) {
        const int i = (int)(e % g), j = (int)(e / g), hi = rank[i] < rank[j] ? j : i, lo = i + j - hi;
        const int a = rank[hi], b = rank[lo];
        const i64 at = a + (i64)b * g;
        const double v = a < D ? (G[at] - (double)n * d[hi] * d[lo]) / (double)(n - 1)
                               : ((double)((const i64*)G)[at] * sc - (double)n * mu[hi] * mu[lo]) / (double)(n - 1);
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
// Cholesky A = L L^T in place (fp32, lower, column-major ld n, n <= CHOL_MAX) by one block: 32-column steps, the
// diagonal block by warp 0 in shared memory, the panel below solved a row per thread and kept in shared memory for
// the trailing update. info: 0, or 1 + the first column with a pivot <= 0 (or NaN); the factor is then garbage.
constexpr int CHOL_MAX = 320;
__global__ void __launch_bounds__(512) chol(float* __restrict__ A, int n, int* __restrict__ info) {
    extern __shared__ float sm[];
    float(*D)[33] = (float(*)[33])sm;         // the diagonal block, 32 x 32
    float(*P)[33] = (float(*)[33])(sm + 32 * 33);  // the panel below it, up to n - 32 rows x 32
    __shared__ int bad;
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid == 0) bad = 0;
    for (int k0 = 0; k0 < n; k0 += 32) {
        const int nb = min(32, n - k0), m = n - k0 - nb;
        for (int e = tid; e < 32 * 32; e += blockDim.x) {
            const int i = e & 31, j = e >> 5;
            D[i][j] = i < nb && j <= i ? A[k0 + i + (i64)(k0 + j) * n] : 0.f;
        }
        __syncthreads();
        if (tid < 32) {  // the diagonal block: lane i holds row i in registers, column j of L by shuffles
            float r[32];
#pragma unroll
            for (int k = 0; k < 32; ++k) r[k] = D[lane][k];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (j < nb) {  // uniform
                    float d = __shfl_sync(0xffffffffu, r[j], j);
                    if (!(d > 0.f)) {
                        if (lane == 0 && !bad) bad = k0 + j + 1;
                        d = 1.f;
                    }
                    d = sqrtf(d);
                    const float lj = lane > j ? r[j] / d : lane == j ? d : 0.f;
                    if (lane >= j) r[j] = lj;
#pragma unroll
                    for (int k = j + 1; k < 32; ++k) {
                        const float t = __shfl_sync(0xffffffffu, lj, k);
                        if (k <= lane) r[k] -= lj * t;
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 32; ++k) D[lane][k] = r[k];
        }
        __syncthreads();
        for (int i = tid; i < m; i += blockDim.x) {  // row k0 + nb + i of the panel: x L11^T = a
            float x[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) x[j] = j < nb ? A[k0 + nb + i + (i64)(k0 + j) * n] : 0.f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float s = x[j];
#pragma unroll
                for (int t = 0; t < j; ++t) s -= x[t] * D[j][t];
                x[j] = j < nb ? s / D[j][j] : 0.f;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) P[i][j] = x[j];
        }
        for (int e = tid; e < 32 * 32; e += blockDim.x) {
            const int i = e & 31, j = e >> 5;
            if (i < nb && j <= i) A[k0 + i + (i64)(k0 + j) * n] = D[i][j];
        }
        __syncthreads();
        for (int e = tid; e < m * m; e += blockDim.x) {  // trailing update, lower triangle; the panel written back
            const int i = e % m, j = e / m;
            if (i < j) continue;
            float s = 0.f;
#pragma unroll
            for (int t = 0; t < 32; ++t) s += P[i][t] * P[j][t];
            A[k0 + nb + i + (i64)(k0 + nb + j) * n] -= s;
            if (j == 0)
                for (int t = 0; t < nb; ++t) A[k0 + nb + i + (i64)(k0 + t) * n] = P[i][t];
        }
        __syncthreads();
    }
    if (tid == 0) *info = bad;
}

// T = the sum of nb partials of bb entries each, in order, in fp64
__global__ void sumparts(const float* __restrict__ P, int nb, int bb, float* __restrict__ T) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < bb; i += gridDim.x * blockDim.x) {
        double a = 0;
        for (int q = 0; q < nb; ++q) a += P[(i64)q * bb + i];
        T[i] = (float)a;
    }
}
// s = 1 when a is not 0: a failed Cholesky stays failed until rr() reads it
__global__ void stick(const int* __restrict__ a, int* __restrict__ s) {
    if (*a) *s = 1;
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
// pca_gpu on a CSR on the device (epg_pca_dev): K1's selection (kern.hpp prep) by a warp a row, in two passes.
// W = 0 counts each row's kept entries (gene kept, value nonzero) into cnt[r + 1]; W = 1 writes them in order from
// cnt[r] (the compact row pointers by then): u16 gene numbers to oi, the values as given to ov. Flags: indptr
// decreasing, a gene number out of range, a row's gene numbers not strictly increasing, a kept value not finite.
enum { D_PTR = 1, D_OOB = 2, D_UNSORTED = 4, D_NONFINITE = 8 };
template <int W, class P, class I, class V>
__global__ void dsel(const P* __restrict__ ptr, const I* __restrict__ idx, const V* __restrict__ val, i64 n, i64 G,
                     const int* __restrict__ map, i64* __restrict__ cnt, uint16_t* __restrict__ oi,
                     V* __restrict__ ov, int* __restrict__ flags) {
    const int lane = threadIdx.x & 31;
    const unsigned below = (1u << lane) - 1;
    const V big = sizeof(V) == 4 ? (V)FLT_MAX : (V)DBL_MAX;
    const i64 nw = (i64)gridDim.x * blockDim.x / 32;
    for (i64 r = (blockIdx.x * (i64)blockDim.x + threadIdx.x) / 32; r < n; r += nw) {
        const i64 q0 = (i64)ptr[r], q1 = (i64)ptr[r + 1];
        int f = q1 < q0 ? D_PTR : 0;
        i64 at = W ? cnt[r] : 0;
        for (i64 b = q0; b < q1; b += 32) {  // the same trip count in every lane
            const i64 q = b + lane;
            const bool in = q < q1;
            const i64 j = in ? (i64)idx[q] : 0;
            const bool ok = in && j >= 0 && j < G;
            f |= in && !ok ? D_OOB : 0;
            f |= in && q > q0 && (i64)idx[q - 1] >= j ? D_UNSORTED : 0;
            const int m = ok ? map[j] : -1;
            const V x = m >= 0 ? val[q] : (V)0;
            f |= m >= 0 && !(fabs(x) <= big) ? D_NONFINITE : 0;
            const unsigned kept = __ballot_sync(~0u, m >= 0 && x != 0);
            if (W && (kept >> lane & 1)) {
                const i64 o = at + __popc(kept & below);
                oi[o] = (uint16_t)m, ov[o] = x;
            }
            at += __popc(kept);
        }
        if (!W && lane == 0) cnt[r + 1] = at;
        if (f) atomicOr(flags, f);
    }
}

struct Bufs {
    i64 off = 0;
    i64 take(i64 bytes) {
        const i64 o = off;
        off += (bytes + 255) / 256 * 256;
        return o;
    }
    i64 ptr, idx, val, raw, ps, pc, pd, pl, ph, mg, sd, c0, bad, mu, cnt, s, d, panel, ring, G, Ce, Ca, W, Y, tau, CQ,
        Q32, R32, T, Vk, V, m, S, info, cq, cy0, cy1, ccq, cT, cZ, ct, cr, cpart, rank, q, toff, P, pr, fb, F,
        tp;
    Bufs(i64 n, i64 g, i64 nnz, int k, bool val64) {
        const i64 p2 = 2 * (k + EXTRA), gg = g * g, np = (n + rows_p(n) - 1) / rows_p(n), n32 = (g + 31) / 32;
        ptr = take(8 * (n + 1)), idx = take(2 * nnz), val = take(4 * nnz), raw = take(val64 ? 8 * nnz : 0);
        rank = take(4 * g), q = take(8 * g), toff = take(2 * n * (n32 + 1)), P = take(8 * 16), pr = take(8 * MAXPR);
        fb = take(4 * MAXPR), F = take(4);
        ps = take(8 * np * g), pc = take(4 * np * g), pd = take(8 * np * g), pl = take(8 * np * g), ph = take(8 * np * g);
        mg = take(8 * g), sd = take(8 * g), c0 = take(8 * g), bad = take(4), mu = take(8 * g), cnt = take(8 * g);
        s = take(4 * g), d = take(8 * g), panel = take(16 * PANEL * g), tp = take(8 * 3 * MAXTB);
        ring = take(4 * KRING * gg), G = take(8 * gg);
        Ce = take(4 * gg), Ca = take(8 * gg), W = take(4 * g), Y = take(8 * g * p2), tau = take(8 * p2);
        CQ = take(8 * g * p2), Q32 = take(4 * g * p2), R32 = take(4 * g * p2), T = take(8 * p2 * p2);
        Vk = take(8 * g * k), V = take(8 * g * k), m = take(8 * k), S = take(4 * n * k), info = take(4 * 8);
        cq = take(4 * g * p2), cy0 = take(4 * g * p2), cy1 = take(4 * g * p2), ccq = take(4 * g * p2);
        cT = take(4 * p2 * p2), cZ = take(4 * p2 * p2), ct = take(4 * p2), cr = take(4 * p2);
        cpart = take(4 * (CNB + 1) * p2 * p2);
    }
};

// epg_pca_dev's caller's allocator (cupy's: its pool, or RMM's) for the call's device memory, else cudaMalloc. The
// caller frees what it gave after the call (calls are serialised by the binding's lock).
struct {
    void* (*f)(void*, int64_t) = nullptr;
    void* ctx = nullptr;
} ext;
struct Dev {
    void* p = nullptr;
    bool own = true;
    explicit Dev(i64 bytes) {
        if (ext.f) {
            own = false;
            if (!(p = ext.f(ext.ctx, std::max<i64>(bytes, 1)))) throw NoRoom("the caller's allocator: no device memory");
            return;
        }
        const cudaError_t e = cudaMalloc(&p, (size_t)std::max<i64>(bytes, 1));
        if (e == cudaErrorMemoryAllocation) cudaGetLastError(), throw NoRoom("cudaMalloc: out of device memory");
        CK(e);
    }
    ~Dev() {
        if (own) cudaFree(p);
    }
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

// cuSOLVER and its workspace for the four calls of pca() (one buffer), made by a call's first fallback (get()); a
// call without one has neither. The sizes are asked for pca()'s device arrays. bytes: 0 until then. Where every call
// needs it (sure()), it is made with the call's other device memory and counted in epg_bytes, as before 0.1.8: a
// fallback's workspace that does not fit mid-call makes the call run again on the CPU (rc 2), its GPU work lost.
struct Work {
    const int g, p;
    float *A, *W;
    double *Y, *tau;
    std::unique_ptr<Dev> buf;
    int lw[4] = {};
    i64 bytes = 0;
    i64 size(Sol& S) {
        const int p2 = 2 * p;
        int meig = 0;
        CK(S.cusolverDnSsyevdx_bufferSize(S.q, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_LOWER,
                                          g, A, g, 0.f, 0.f, g - p + 1, g, &meig, W, &lw[0]));
        CK(S.cusolverDnDgeqrf_bufferSize(S.q, g, p2, Y, g, &lw[1]));
        CK(S.cusolverDnDorgqr_bufferSize(S.q, g, p2, p2, Y, g, tau, &lw[2]));
        CK(S.cusolverDnSpotrf_bufferSize(S.q, CUBLAS_FILL_MODE_LOWER, p2, nullptr, p2, &lw[3]));
        return std::max({4 * (i64)lw[0], 8 * (i64)lw[1], 8 * (i64)lw[2], 4 * (i64)lw[3]});
    }
    Sol& get() {
        if (buf) return sol(ctx());
        Sol& S = sol(ctx());
        const i64 b = size(S);
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        if (!ext.f && (i64)fr < b + HEADROOM) throw NoRoom("cuSOLVER's workspace: not enough free device memory");
        buf.reset(new Dev(b));  // NoRoom: the call on the CPU
        bytes = b;
        return S;
    }
    template <class T>
    T* at() const {
        return buf->at<T>(0);
    }
};

// cheb's Choleskys by cuSOLVER on every call: before Turing, or past CHOL_MAX
bool sure(Ctx& c, int p) { return !c.cholk || 2 * p > CHOL_MAX; }

// Y (g x 2p, fp64; V0 | C V0) <- an orthonormal basis of its span: V0 by one CholQR (orthonormal to fp32's precision
// already), then W = C V0 less its part in span V0, CholQR, again less that part, CholQR (CholQR2 with the projection
// redone once W is normalised: done first only, it comes back magnified by R^-1, ~1e-6 for residual-sized columns).
// Cholesky on the host, T (p x p) the scratch. cuSOLVER's Householder QR takes 3.3-4.7 ms on the 2080 Ti (round5
// mb1). false: a Cholesky failed, or the last pass's Gram was far from I (W past CholQR2's reach in fp64): the caller
// takes Householder.
bool cholqr_basis(Ctx& c, int g, int p, double* Y, double* T) {
    const double one = 1, zero = 0, mone = -1;
    std::vector<double> G((size_t)p * p);
    double* W = Y + (i64)g * p;
    // Q <- Q R^-1 (Q g x p, Q^T Q = R^T R); *dev = max |Q^T Q - I| before
    auto pass = [&](double* Q, double* dev) {
        CK(cublasDgemm(c.b, CUBLAS_OP_T, CUBLAS_OP_N, p, p, g, &one, Q, g, Q, g, &zero, T, p));
        CK(cudaMemcpyAsync(G.data(), T, 8 * (i64)p * p, cudaMemcpyDeviceToHost, c.s));
        CK(cudaStreamSynchronize(c.s));
        if (dev) {
            *dev = 0;
            for (int j = 0; j < p; ++j)
                for (int i = 0; i < p; ++i) *dev = std::max(*dev, std::fabs(G[i + (i64)j * p] - (i == j)));
        }
        const i64 P = p;
        i64 info = 0;
        if (!host_potrf) throw Fail("no host dpotrf (epg_lapack)");
        host_potrf("L", &P, G.data(), &P, &info, 1);
        if (info) return false;
        CK(cudaMemcpyAsync(T, G.data(), 8 * (i64)p * p, cudaMemcpyHostToDevice, c.s));
        CK(cublasDtrsm(c.b, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, g, p, &one,
                       T, p, Q, g));
        return true;
    };
    auto project = [&] {  // W <- W - V (V^T W)
        CK(cublasDgemm(c.b, CUBLAS_OP_T, CUBLAS_OP_N, p, p, g, &one, Y, g, W, g, &zero, T, p));
        CK(cublasDgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, p, p, &mone, Y, g, T, p, &one, W, g));
    };
    double dev = 1;
    if (!pass(Y, nullptr)) return false;
    project();
    if (!pass(W, nullptr)) return false;
    project();
    return pass(W, &dev) && dev < 0.5;
}

// cheb: the top p eigenvectors of C (fp32, g x g) into Y (fp64, g x p), by Chebyshev-filtered subspace iteration
// (Zhou & Saad's ChFSI) on b = 2p vectors: a step applies T_d of C mapped from [0, c] to [-1, 1], c the smallest Ritz
// value of the block (C is PSD: [0, c] holds the unwanted part), then CholQR2. A Rayleigh-Ritz gives c, the Ritz values
// and the residuals; stop when those of the top k are <= CHEB_TOL theta_1 (those of the top p: 588 steps against 426
// over the 45 accuracy cases, rho at most 0.22 against 0.50 times 0.0.2's; round4 h6). Between two Rayleigh-Ritz steps:
// the degree d, the largest <= DMAX with T_d(theta_1 mapped) <= TDMAX (beyond ~2e8 the filtered block is too
// ill-conditioned for CholQR in fp32), and as many steps as the slowest of the top k needs to reach AIM CHEB_TOL at the
// rate 1 / T_d(theta_j mapped) a step, SAFE times, at most RRMAX (0.1.4: degree 2, a Rayleigh-Ritz every 3 steps; round5
// c1-c3: pbmc68k k30 21 -> 16 steps, cheb's time -25-40%). Returns false (Y unset) after CHEB_MAX steps or when CholQR
// fails (C of rank < b): then ssyevdx.
constexpr int CHEB_MAX = 60, DMAX = 3, RRMAX = 16;
constexpr double TDMAX = 2e7, SAFE = 1.1, AIM = 0.25;
constexpr float CHEB_TOL = 1e-6f;
bool cheb(Ctx& c, int g, int p, const float* C, const Bufs& L, const Dev& D, Work& wk, double* Y, int* steps) {
    const int b = 2 * p, k = p - EXTRA, grid = 8 * c.sms;
    const i64 gb = (i64)g * b;
    float *Q = D.at<float>(L.cq), *Y0 = D.at<float>(L.cy0), *Y1 = D.at<float>(L.cy1), *CQ = D.at<float>(L.ccq);
    float *T = D.at<float>(L.cT), *Z = D.at<float>(L.cZ), *t = D.at<float>(L.ct), *r = D.at<float>(L.cr);
    float* part = D.at<float>(L.cpart);
    int* info = D.at<int>(L.info) + 4;
    const float one = 1, zero = 0;
    if (c.cholk) CK(cudaFuncSetAttribute(chol, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 33 * (32 + CHOL_MAX)));
    // T = A^T B: CNB row chunks by strided batched SGEMM, the partials summed in order in fp64
    auto gram = [&](const float* A, const float* B) {
        const int ch = g / CNB, rem = g - CNB * ch;
        CK(cublasSgemmStridedBatched(c.b, CUBLAS_OP_T, CUBLAS_OP_N, b, b, ch, &one, A, g, ch, B, g, ch, &zero, part, b,
                                     (i64)b * b, CNB));
        if (rem)
            CK(cublasSgemm(c.b, CUBLAS_OP_T, CUBLAS_OP_N, b, b, rem, &one, A + CNB * ch, g, B + CNB * ch, g, &zero,
                           part + (i64)CNB * b * b, b));
        sumparts<<<64, 256, 0, c.s>>>(part, CNB + (rem > 0), b * b, T);
    };
    // Q <- Q R^-1, Q^T Q = R^T R, twice. No sync: a failed Cholesky sets info[3] (sticky), which rr() reads
    auto cholqr2 = [&] {
        for (int pass = 0; pass < 2; ++pass) {
            gram(Q, Q);
            if (c.cholk && b <= CHOL_MAX)
                chol<<<1, 512, 4 * 33 * (32 + b), c.s>>>(T, b, info + pass);
            else {
                Sol& S = wk.get();
                CK(S.cusolverDnSpotrf(S.q, CUBLAS_FILL_MODE_LOWER, b, T, b, wk.at<float>(), wk.lw[3], info + pass));
            }
            stick<<<1, 1, 0, c.s>>>(info + pass, info + 3);
            CK(cublasStrsm(c.b, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, g, b,
                           &one, T, b, Q, g));
        }
    };
    // a step: Y1 = (C Q - e Q) / h; Y0 = 2 (C Y1 - e Y1) / h - Q; then Y_j = 2 (C Y_j-1 - e Y_j-1) / h - Y_j-2 to deg
    auto filt = [&](int deg, float e, float h) {
        axpby<<<grid, 256, 0, c.s>>>(Y1, -e / h, Q, 0.f, nullptr, gb);
        const float ih = 1 / h, ih2 = 2 / h;
        CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, g, &ih, C, g, Q, g, &one, Y1, g));
        float *pv = Q, *cu = Y1, *nx = Y0;
        for (int d = 2; d <= deg; ++d) {
            axpby<<<grid, 256, 0, c.s>>>(nx, -2 * e / h, cu, -1.f, pv, gb);
            CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, g, &ih2, C, g, cu, g, &one, nx, g));
            float* f = pv;
            pv = cu, cu = nx, nx = f;
        }
        Q = cu, Y1 = pv, Y0 = nx;
        cholqr2();
    };
    std::vector<float> th(b), res(p), Th((size_t)b * b), Zh((size_t)b * b), wh(b);
    // Rayleigh-Ritz in fp32: Q <- Q Z, CQ <- C Q Z, t the Ritz values largest first; th, res on the host. The b x b
    // eigenproblem by ssyevd on the host: cuSOLVER's Ssyevd left P up to 1.7 times 0.0.2's on lineage_myeloid:30 (3 of
    // 20 start blocks failed R1), the host's at most 0.29 times, in less time (dsyevd: 0.19 times, cheb +5-15%; round5 c12)
    auto rr = [&] {
        CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, g, &one, C, g, Q, g, &zero, CQ, g));
        gram(Q, CQ);
        int bad = 0;
        CK(cudaMemcpyAsync(Th.data(), T, 4 * (i64)b * b, cudaMemcpyDeviceToHost, c.s));
        CK(cudaMemcpyAsync(&bad, info + 3, 4, cudaMemcpyDeviceToHost, c.s));  // the Choleskys' sticky info
        CK(cudaStreamSynchronize(c.s));
        if (bad || !eighf(b, Th.data(), wh.data())) return false;
        for (int j = 0; j < b; ++j) {  // ascending -> largest first
            th[j] = wh[b - 1 - j];
            std::copy_n(Th.data() + (i64)(b - 1 - j) * b, b, Zh.data() + (i64)j * b);
        }
        CK(cudaMemcpyAsync(Z, Zh.data(), 4 * (i64)b * b, cudaMemcpyHostToDevice, c.s));
        CK(cudaMemcpyAsync(t, th.data(), 4 * b, cudaMemcpyHostToDevice, c.s));
        CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, b, &one, Q, g, Z, b, &zero, Y0, g));
        CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, b, &one, CQ, g, Z, b, &zero, Y1, g));
        std::swap(Q, Y0), std::swap(CQ, Y1);
        resid<<<p, 256, 0, c.s>>>(CQ, Q, t, g, r);
        CK(cudaMemcpyAsync(res.data(), r, 4 * p, cudaMemcpyDeviceToHost, c.s));
        CK(cudaStreamSynchronize(c.s));
        return true;
    };
    start<<<grid, 256, 0, c.s>>>(Q, gb);
    cholqr2();
    CK(cublasSgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, g, b, g, &one, C, g, Q, g, &zero, Y1, g));  // one plain step
    std::swap(Q, Y1);
    cholqr2();
    auto td = [](int d, double x) { return std::cosh(d * std::acosh(x)); };  // T_d(x), x >= 1
    if (!rr()) return false;
    for (*steps = 0; *steps < CHEB_MAX;) {
        const float e = th[b - 1] / 2, h = e;  // [0, c] -> [-1, 1]
        if (!(h > 0)) return false;
        const double x1 = 2.0 * th[0] / th[b - 1] - 1;
        int deg = 2, ns = 1;
        while (deg < DMAX && x1 > 1 && td(deg + 1, x1) <= TDMAX) ++deg;
        for (int j = 0; j < k; ++j) {
            if (res[j] <= CHEB_TOL * th[0]) continue;
            const double xj = 2.0 * th[j] / th[b - 1] - 1, lr = xj > 1 ? std::log(td(deg, xj)) : 0;
            const double sj = lr > 0 ? SAFE * std::log(res[j] / (AIM * CHEB_TOL * th[0])) / lr : RRMAX;
            ns = std::max(ns, (int)std::min<double>(RRMAX, std::ceil(sj)));
        }
        ns = std::min(ns, CHEB_MAX - *steps);
        for (int q = 0; q < ns; ++q, ++*steps) filt(deg, e, h);
        if (!rr()) return false;
        float mk = 0;  // the top k's largest residual
        for (int j = 0; j < k; ++j) mk = std::max(mk, res[j]);
        if (mk <= CHEB_TOL * th[0]) {
            first<<<grid, 256, 0, c.s>>>(Q, (i64)g * p, Y);
            return true;
        }
    }
    return false;
}

// A call's device side. All device memory is taken first, for room for nnz entries: an allocation that fails (NoRoom)
// leaves nothing done on the device, and the caller runs the call on the CPU. Then the entries (put, or the runs that
// run() copies), then run().
struct Job {
    const i64 n, g, nnz;
    const int k;
    const bool val64;
    const Bufs L;
    Dev D;
    Work wk;  // cuSOLVER's, only if a fallback needs it
    std::string err;  // put's first error, which run() reports
    Job(i64 n, i64 g, i64 nnz, int k, bool val64)
        : n(n), g(g), nnz(nnz), k(k), val64(val64), L(n, g, nnz, k, val64), D(L.off),
          wk{(int)g, k + EXTRA, D.at<float>(L.Ce), D.at<float>(L.W), D.at<double>(L.Y), D.at<double>(L.tau)} {
        if (sure(ctx(), k + EXTRA)) wk.get();  // NoRoom here: nothing done on the device yet
    }
    void* raw() const { return val64 ? (void*)D.at<double>(L.raw) : (void*)D.at<float>(L.val); }
    // len entries to entry dst, on the copy stream (any host thread)
    void put(i64 dst, const uint16_t* idx, const void* val, i64 len) {
        Ctx& c = ctx();
        const i64 esz = val64 ? 8 : 4;
        CK(cudaMemcpyAsync(D.at<uint16_t>(L.idx) + dst, idx, 2 * len, cudaMemcpyHostToDevice, c.h));
        CK(cudaMemcpyAsync((char*)raw() + dst * esz, val, esz * len, cudaMemcpyHostToDevice, c.h));
    }
    // epg_put_slot / epg_slot_wait: one event per page-locked slot of the caller's, recorded after the slot's copy
    std::mutex em;
    std::vector<cudaEvent_t> ev;
    cudaEvent_t slot(int s) {
        std::lock_guard<std::mutex> l(em);
        if ((size_t)s >= ev.size()) ev.resize(s + 1, nullptr);
        if (!ev[s]) CK(cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming));
        return ev[s];
    }
    ~Job() {
        for (cudaEvent_t e : ev)
            if (e) cudaEventDestroy(e);
    }
};

void check(i64 n, i64 g, int k) {
    if (n < 2 || k < 1 || 2 * (k + EXTRA) > g || g > G_MAX)
        throw Fail("epg_pca2: needs n >= 2, 2 (k + 16) <= g <= 4096, ptr[0] = 0");
}

// epg_on_rows: the next run's chunk hook on this thread
thread_local void (*rows_f)(void*, int64_t, int64_t) = nullptr;
thread_local void* rows_ctx = nullptr;

// The rest of the call: ptr (compact) and the runs to the device, then the work; the caller keeps ptr and the runs'
// memory registered (or page-locked) until this returns. dnnz >= 0 (epg_pca_dev): the dnnz entries and ptr are on the
// device already, and out is device memory.
void run(Job& j, const i64* ptr, i64 nruns, const i64* runs, const uint16_t* idx, const void* val, float* out,
         bool bounce, i64 dnnz = -1) {
    const i64 n = j.n, g = j.g;
    const int k = j.k;
    const bool val64 = j.val64, dev = dnnz >= 0;
    if (!j.err.empty()) throw Fail(j.err);
    if (!dev && (ptr[0] != 0 || ptr[n] > j.nnz)) throw Fail("epg_run: ptr[0] != 0, or more entries than room for");
    const i64 nnz = dev ? dnnz : ptr[n];
    Ctx& c = ctx();
    struct Drain {  // the copies done before the caller unregisters their memory, also on a throw
        cudaStream_t h;
        ~Drain() { cudaStreamSynchronize(h); }
    } drain{c.h};
    if (nnz == 0) {  // no HVG count in any cell: no direction to report
        if (dev) CK(cudaMemset(out, 0, sizeof(float) * n * k));
        else std::memset(out, 0, sizeof(float) * n * k);
        return;
    }
    const bool prof = std::getenv("ECA_PCA_PROFILE");
    double t0 = secs();
    auto mark = [&](const char* what) {
        if (!prof) return;
        CK(cudaStreamSynchronize(c.s));
        std::fprintf(stderr, "  gpu %-8s %8.2f ms\n", what, 1e3 * (secs() - t0));
        t0 = secs();
    };
    const int p = k + EXTRA, p2 = 2 * p, grid = 8 * c.sms;
    const i64 gg = g * g, rp = rows_p(n), np = (n + rp - 1) / rp, esz = val64 ? 8 : 4;
    const int n32 = (int)((g + 31) / 32);
    const Bufs& L = j.L;
    Dev& D = j.D;
    i64 *dptr = D.at<i64>(L.ptr), *dcnt = D.at<i64>(L.cnt);
    uint16_t* didx = D.at<uint16_t>(L.idx);
    float* dval = D.at<float>(L.val);
    void* draw = j.raw();  // the values as selected
    double *dmu = D.at<double>(L.mu), *d = D.at<double>(L.d), *G = D.at<double>(L.G);
    double *ps = D.at<double>(L.ps), *pd = D.at<double>(L.pd), *pl = D.at<double>(L.pl), *ph = D.at<double>(L.ph);
    double *mg = D.at<double>(L.mg), *sd = D.at<double>(L.sd), *c0 = D.at<double>(L.c0);
    int *pc = D.at<int>(L.pc), *bad = D.at<int>(L.bad), *info = D.at<int>(L.info);
    float *s = D.at<float>(L.s), *panel = D.at<float>(L.panel), *ring = D.at<float>(L.ring), *Ce = D.at<float>(L.Ce);
    double *Y = D.at<double>(L.Y), *tau = D.at<double>(L.tau), *T = D.at<double>(L.T);
    float* W = D.at<float>(L.W);
    int meig = 0;
    const auto H2D = cudaMemcpyHostToDevice;
    if (!dev) CK(cudaMemcpyAsync(dptr, ptr, 8 * (n + 1), H2D, c.h));
    for (i64 q = 0; q < nruns; ++q) j.put(runs[3 * q + 1], idx + runs[3 * q], (const char*)val + runs[3 * q] * esz,
                                          runs[3 * q + 2]);
    CK(cudaEventRecord(event(c, 0), c.h));
    CK(cudaMemsetAsync(bad, 0, 4, c.s));
    CK(cudaStreamWaitEvent(c.s, event(c, 0), 0));
    mark("h2d");

    // the statistics and Xh (kern.hpp prep)
    const int gb = (int)((g + 255) / 256);
    uint16_t* off = D.at<uint16_t>(L.toff);
    const dim3 sg((unsigned)np, (unsigned)((n32 + SW * TPW - 1) / (SW * TPW)));
    tiles<<<grid, 256, 0, c.s>>>(dptr, didx, n, n32, off);  // gene order, until xform
    if (val64) {
        const double* x = (const double*)draw;
        tstats<double, 0><<<sg, SW * 32, 0, c.s>>>(dptr, didx, x, off, n, rp, n32, (int)g, nullptr, nullptr, ps,
                                                   nullptr, nullptr, pc);
        combA<<<gb, 256, 0, c.s>>>(ps, pc, np, n, (int)g, mg, dcnt);
        tstats<double, 1><<<sg, SW * 32, 0, c.s>>>(dptr, didx, x, off, n, rp, n32, (int)g, mg, dcnt, pd, pl, ph,
                                                   nullptr);
    } else {
        tstats<float, 0><<<sg, SW * 32, 0, c.s>>>(dptr, didx, dval, off, n, rp, n32, (int)g, nullptr, nullptr, ps,
                                                  nullptr, nullptr, pc);
        combA<<<gb, 256, 0, c.s>>>(ps, pc, np, n, (int)g, mg, dcnt);
        tstats<float, 1><<<sg, SW * 32, 0, c.s>>>(dptr, didx, dval, off, n, rp, n32, (int)g, mg, dcnt, pd, pl, ph,
                                                  nullptr);
    }
    combB<<<gb, 256, 0, c.s>>>(pd, pl, ph, np, n, (int)g, mg, dcnt, sd, c0, bad);
    int bad_h = 0;
    std::vector<i64> cnt(g);
    CK(cudaMemcpyAsync(&bad_h, bad, 4, cudaMemcpyDeviceToHost, c.s));
    CK(cudaMemcpyAsync(cnt.data(), dcnt, 8 * g, cudaMemcpyDeviceToHost, c.s));
    CK(cudaStreamSynchronize(c.s));
    mark("stats");
    if (bad_h)
        throw Bad("X: values too large (pcs without scale: |x| > float32's max; otherwise squares > float64's)");
    // genes by count, descending, ties by index: the shifted genes (2 cnt > n) on top, then the densest
    std::vector<int> ord(g), rk(g);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    for (int r = 0; r < (int)g; ++r) rk[ord[r]] = r;
    const i64 nshift = std::count_if(cnt.begin(), cnt.end(), [&](i64 x) { return 2 * x > n; });
    int *drank = D.at<int>(L.rank), *dpr = D.at<int>(L.pr), *dfb = D.at<int>(L.fb), *dF = D.at<int>(L.F);
    double* dq = D.at<double>(L.q);
    auto* dP = D.at<unsigned long long>(L.P);
    CK(cudaMemcpyAsync(drank, rk.data(), 4 * g, cudaMemcpyHostToDevice, c.s));
    const int xg = (int)std::min<i64>(n, 16 * c.sms);
    if (val64)
        xform<double><<<xg, XT, 0, c.s>>>(dptr, didx, (const double*)draw, n, drank, n32, mg, sd, c0, dval, off);
    else
        xform<float><<<xg, XT, 0, c.s>>>(dptr, didx, dval, n, drank, n32, mg, sd, c0, dval, off);
    tstats<float, 2><<<sg, SW * 32, 0, c.s>>>(dptr, didx, dval, off, n, rp, n32, (int)g, nullptr, nullptr, ps, pd,
                                              nullptr, nullptr);
    combM<<<gb, 256, 0, c.s>>>(ps, pd, np, n, (int)g, drank, dmu, dq);
    shift<<<gb, 256, 0, c.s>>>(dcnt, dmu, drank, n, (int)g, s, d);
    mark("xform");
    // D: the ranks below go to SSYRK (n D^2 / 2 FMAs), the pairs with a rank >= D to sgram (P(D) pairs, RHO FMAs each);
    // candidates d0 = max(DMIN, nshift) (rounded up to 32), d0 + DSTEP, .. and g
    Cand cd{};
    std::vector<int> ds;
    const i64 d0 = std::min(g, std::max<i64>(DMIN, (nshift + 31) / 32 * 32));
    if (n < ((i64)1 << 30))  // sgram's int32 sums need n < 2^31 - 4096
        for (i64 x = d0; x < g && cd.nc < 16; x += DSTEP) cd.dt[cd.nc++] = (int)(x / 32), ds.push_back((int)x);
    std::vector<unsigned long long> Ph(16);
    if (cd.nc) {
        CK(cudaMemsetAsync(dP, 0, 8 * 16, c.s));
        pairs<<<grid, 256, 0, c.s>>>(off, n, n32, cd, dP);
        CK(cudaMemcpyAsync(Ph.data(), dP, 8 * 16, cudaMemcpyDeviceToHost, c.s));
    }
    std::vector<double> mu(g);
    CK(cudaMemcpyAsync(mu.data(), dmu, 8 * g, cudaMemcpyDeviceToHost, c.s));
    CK(cudaStreamSynchronize(c.s));
    int Dr = (int)g;
    double best = 0.5 * n * g * g;
    for (int q = 0; q < cd.nc; ++q) {
        const double cost = 0.5 * n * ds[q] * ds[q] + RHO * (double)Ph[q];
        if (cost < best) best = cost, Dr = ds[q];
    }
    const int IB = c.ib;
    mark("plan");

    const float one = 1, zero = 0;
    const i64 dd = (i64)Dr * Dr;
    const int dt = (Dr + 31) / 32;
    int slots = 0;
    CK(cudaMemsetAsync(G, 0, 8 * gg, c.s));
    if (Dr <= TBMAX) {  // tile-batched: the lower TS x TS tiles of each 1024-row sub-panel's Gram by one batched
        // SGEMM over m sub-panels (about TG GEMMs; rows past n zero), the slots (ld Dp) reduced in order
        constexpr int TS = 256, TG = 128;
        const int Dp = (Dr + TS - 1) / TS * TS, nt = Dp / TS, ntp = nt * (nt + 1) / 2;
        const i64 dpp = (i64)Dp * Dp, sub = (i64)Dp * PANEL, nsub = (n + PANEL - 1) / PANEL;
        const int m = (int)std::min<i64>({(TG + ntp - 1) / ntp, 4 * PANEL * g / sub, KRING * gg / dpp, nsub,
                                          MAXTB / ntp});
        if (m < 1) throw Fail("tile batch: no room");
        std::vector<const float*> pt(3 * (size_t)m * ntp);
        for (int q = 0, t = 0; q < m; ++q)
            for (int I = 0; I < nt; ++I)
                for (int J = 0; J <= I; ++J, ++t) {
                    pt[t] = panel + q * sub + I * TS, pt[m * ntp + t] = panel + q * sub + J * TS;
                    pt[2 * m * ntp + t] = ring + q * dpp + I * TS + (i64)J * TS * Dp;
                }
        const float** dpt = D.at<const float*>(L.tp);
        CK(cudaMemcpyAsync(dpt, pt.data(), 8 * pt.size(), cudaMemcpyHostToDevice, c.s));
        for (i64 s0 = 0; s0 < nsub; s0 += m) {
            const int ms = (int)std::min<i64>(m, nsub - s0), rows = ms * PANEL;
            densify<<<(rows * 32 + 255) / 256, 256, 0, c.s>>>(dptr, didx, dval, off, n32, dt, s, s0 * PANEL, rows, n,
                                                              Dr, Dp, panel);
            CK(cublasSgemmBatched(c.b, CUBLAS_OP_N, CUBLAS_OP_T, TS, TS, PANEL, &one, dpt, Dp, dpt + m * ntp, Dp,
                                  &zero, (float**)(dpt + 2 * m * ntp), Dp, ms * ntp));
            reduce<<<grid, 256, 0, c.s>>>(ring, ms, Dr, Dp, (int)g, G);
        }
    } else {
        for (i64 r0 = 0; r0 < n; r0 += PANEL) {  // ranks < Dr
            const int rows = (int)std::min<i64>(PANEL, n - r0);
            densify<<<(rows * 32 + 255) / 256, 256, 0, c.s>>>(dptr, didx, dval, off, n32, dt, s, r0, rows, n, Dr, Dr,
                                                              panel);
            CK(cublasSsyrk(c.b, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, Dr, rows, &one, panel, Dr, &zero,
                           ring + slots * dd, Dr));
            if (++slots == KRING || r0 + PANEL >= n) {
                reduce<<<grid, 256, 0, c.s>>>(ring, slots, Dr, Dr, (int)g, G);
                slots = 0;
            }
        }
    }
    if (Dr < g) mark("dense");
    int npr = 0;
    if (Dr < g) {  // the pairs with a rank >= Dr: A tiles of IB ranks from Dr, B tiles of 32 up to the A tile's end
        std::vector<int> pr;
        for (int A = 0; Dr + A * IB < g; ++A)
            for (int B = 0; B < std::min(n32, (Dr + (A + 1) * IB) / 32); ++B) pr.push_back(A), pr.push_back(B);
        npr = (int)pr.size() / 2;
        if (npr > MAXPR) throw Fail("sgram: " + std::to_string(npr) + " tile pairs");
        CK(cudaMemcpyAsync(dpr, pr.data(), 4 * pr.size(), cudaMemcpyHostToDevice, c.s));
        scales<<<1, 256, 0, c.s>>>(dq, (int)g, n, Dr, IB, dpr, npr, dF, dfb);
        const int sm = 32 * IB * 4;
        if (c.flat) {
            CK(cudaFuncSetAttribute(sgramf, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            sgramf<<<dim3(npr, RS), 1024, sm, c.s>>>(dptr, didx, dval, off, dpr, dfb, dF, n, n32, (int)g, Dr, IB,
                                                     (unsigned long long*)G);
        } else {
            CK(cudaFuncSetAttribute(sgram, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
            sgram<<<dim3(npr, RS), 1024, sm, c.s>>>(dptr, didx, dval, off, dpr, dfb, dF, n, n32, (int)g, Dr, IB,
                                                    (unsigned long long*)G);
        }
    }
    mark(Dr < g ? "sparse" : "gram");

    double *C64 = c.f64 ? D.at<double>(L.Ca) : nullptr, *CQ = D.at<double>(L.CQ);
    float* Ca = c.f64 ? nullptr : D.at<float>(L.Ca);
    centre<<<grid, 256, 0, c.s>>>(G, d, dmu, drank, Dr, dF, n, (int)g, C64, Ce, Ca);
    CK(cudaMemsetAsync(info, 0, 4 * 8, c.s));
    int steps = -1;
    const bool fast = cheb(c, (int)g, p, Ce, L, D, j.wk, Y, &steps);
    if (!fast) {
        Sol& S = j.wk.get();
        CK(S.cusolverDnSsyevdx(S.q, CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_LOWER, (int)g, Ce,
                               (int)g, 0.f, 0.f, (int)g - p + 1, (int)g, &meig, W, j.wk.at<float>(), j.wk.lw[0], info));
        if (meig != p) throw Fail("ssyevdx: " + std::to_string(meig) + " eigenpairs, not " + std::to_string(p));
        top<<<grid, 256, 0, c.s>>>(Ce, (int)g, p, Y);
    }
    mark(fast ? "cheb" : "evdx");

    // Rayleigh-Ritz on span[V0, C V0], fp64 basis: CGS + CholQR2 (cholqr_basis), Householder when that fails; the
    // 2p x 2p eigenproblem by dsyevd on the host, the top k eigenvectors back into T's last k columns. cuSOLVER's QR and
    // Dsyevd: this step 5.5 -> 1.6 ms on the L40S, 8.8 -> 2.8 ms on the 2080 Ti (Lymph k30; round5 c9, c11)
    float *Q32 = D.at<float>(L.Q32), *R32 = D.at<float>(L.R32);
    apply(c, (int)g, p, C64, Ca, Y, Q32, R32, Y + g * p);
    if (!cholqr_basis(c, (int)g, p, Y, T)) {
        apply(c, (int)g, p, C64, Ca, Y, Q32, R32, Y + g * p);  // C V0 again: Y's last p columns may be spent
        Sol& S = j.wk.get();
        CK(S.cusolverDnDgeqrf(S.q, (int)g, p2, Y, (int)g, tau, j.wk.at<double>(), j.wk.lw[1], info + 1));
        CK(S.cusolverDnDorgqr(S.q, (int)g, p2, p2, Y, (int)g, tau, j.wk.at<double>(), j.wk.lw[2], info + 2));
    }
    apply(c, (int)g, p2, C64, Ca, Y, Q32, R32, CQ);
    const double one64 = 1, zero64 = 0;
    CK(cublasDgemm(c.b, CUBLAS_OP_T, CUBLAS_OP_N, p2, p2, (int)g, &one64, Y, (int)g, CQ, (int)g, &zero64, T, p2));
    symm<<<(p2 * p2 + 255) / 256, 256, 0, c.s>>>(T, p2);
    std::vector<double> V((size_t)g * k), th(k), Vh((size_t)g * k), m(k, 0.0), Th((size_t)p2 * p2), wh(p2);
    CK(cudaMemcpyAsync(Th.data(), T, 8 * (i64)p2 * p2, cudaMemcpyDeviceToHost, c.s));
    CK(cudaStreamSynchronize(c.s));
    eigh(p2, Th.data(), wh.data());
    std::copy(wh.end() - k, wh.end(), th.begin());
    CK(cudaMemcpyAsync(T + (i64)(p2 - k) * p2, Th.data() + (i64)(p2 - k) * p2, 8 * (i64)p2 * k, cudaMemcpyHostToDevice,
                       c.s));
    double* Vk = D.at<double>(L.Vk);  // the top k Ritz vectors, ascending: Q Y[:, p2 - k ..]
    CK(cublasDgemm(c.b, CUBLAS_OP_N, CUBLAS_OP_N, (int)g, k, p2, &one64, Y, (int)g, T + (i64)(p2 - k) * p2, p2,
                   &zero64, Vk, (int)g));
    int inf[3];
    CK(cudaMemcpyAsync(Vh.data(), Vk, 8 * g * k, cudaMemcpyDeviceToHost, c.s));
    CK(cudaMemcpyAsync(inf, info, sizeof inf, cudaMemcpyDeviceToHost, c.s));
    CK(cudaStreamSynchronize(c.s));
    for (int i = 0; i < 3; ++i)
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
        for (i64 i = 0; i < g; ++i) V[rk[i] * k + j] = sg * v[i];  // rank order: idx holds the ranks
        for (i64 i = 0; i < g; ++i) m[j] += mu[i] * V[rk[i] * k + j];
    }
    double *dV = D.at<double>(L.V), *dm = D.at<double>(L.m);
    float* S = D.at<float>(L.S);
    CK(cudaMemcpyAsync(dV, V.data(), 8 * g * k, cudaMemcpyHostToDevice, c.s));
    CK(cudaMemcpyAsync(dm, m.data(), 8 * k, cudaMemcpyHostToDevice, c.s));
    // rows [r0, r1): a warp a row, so the same bits in any split
    auto proj = [&](i64 r0, i64 r1) {
        const int pblocks = (int)((32 * (r1 - r0) + 255) / 256);
        for (int j0 = 0; j0 < k; j0 += 64) {
            const int kb = std::min(64, k - j0);
            if (kb <= 32)
                project<1><<<pblocks, 256, 0, c.s>>>(dptr + r0, didx, dval, dV, dm, r1 - r0, k, j0, kb, S + r0 * k);
            else
                project<2><<<pblocks, 256, 0, c.s>>>(dptr + r0, didx, dval, dV, dm, r1 - r0, k, j0, kb, S + r0 * k);
        }
        CK(cudaGetLastError());
    };
    if (bounce && !dev && rows_f && 4 * n * k > (32 << 20)) {
        // epg_on_rows: chunks of ~8 MB projected (stream s), copied out (stream h) and handed to the caller (this
        // thread) in turn, so the three overlap (round 10)
        const i64 ch = std::max<i64>(256, (8 << 20) / (4 * k)), nch = (n + ch - 1) / ch;
        for (i64 q = 0; q < nch; ++q) {
            const i64 r0 = q * ch, r1 = std::min(n, r0 + ch);
            proj(r0, r1);
            CK(cudaEventRecord(event(c, 1 + 2 * q), c.s));
            CK(cudaStreamWaitEvent(c.h, event(c, 1 + 2 * q), 0));
            CK(cudaMemcpyAsync(out + r0 * k, S + r0 * k, 4 * (r1 - r0) * k, cudaMemcpyDeviceToHost, c.h));
            CK(cudaEventRecord(event(c, 2 + 2 * q), c.h));
        }
        for (i64 q = 0; q < nch; ++q) {
            CK(cudaEventSynchronize(event(c, 2 + 2 * q)));
            rows_f(rows_ctx, q * ch, std::min(n, q * ch + ch));
        }
        mark("project+d2h+out");
    } else {
        proj(0, n);
        mark("project");
        // into the page-locked bounce buffer, or registered: step 1 measured 31 ms for 120 MB of untouched np.empty (24
        // of them the page faults) against 53 ms pageable (L40S, job 54893986)
        std::unique_ptr<Pin> o(bounce || dev ? nullptr : new Pin(out, 4 * n * k));
        CK(cudaMemcpyAsync(out, S, 4 * n * k, dev ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, c.s));
        CK(cudaStreamSynchronize(c.s));
        mark("d2h");
    }
    if (prof)
        std::fprintf(stderr,
                     "  gpu n %lld g %lld nnz %lld k %d device %lld B: theta1 %.6e theta_k %.6e, C V in %s, %s, D %d "
                     "(shifted %lld, IB %d, %d tile pairs)\n",
                     (long long)n, (long long)g, (long long)nnz, k, (long long)(L.off + j.wk.bytes), th[0], th[k - 1],
                     c.f64 ? "fp64" : "fp32", fast ? ("cheb " + std::to_string(steps) + " steps").c_str() : "ssyevdx",
                     Dr, (long long)nshift, IB, npr);
}

void pca(i64 n, i64 g, const i64* ptr, i64 nruns, const i64* runs, const uint16_t* idx, const void* val, bool val64,
         bool lent, int k, float* out, bool bounce) {
    check(n, g, k);
    if (ptr[0] != 0) throw Fail("epg_pca2: needs ptr[0] = 0");
    if (ptr[n] == 0) {  // no HVG count in any cell
        std::memset(out, 0, sizeof(float) * n * k);
        return;
    }
    const bool prof = std::getenv("ECA_PCA_PROFILE");
    double t0 = secs();
    ctx();
    // registered before the allocation, so unregistered after its cudaFree, which waits for the copies (also on a throw)
    const Pin pa(ptr, 8 * (n + 1));
    std::vector<std::unique_ptr<Pin>> pins;
    if (!lent) pin_runs(pins, idx, 2, nruns, runs), pin_runs(pins, val, val64 ? 8 : 4, nruns, runs);
    Job j(n, g, ptr[n], k, val64);
    if (prof) std::fprintf(stderr, "  gpu alloc    %8.2f ms\n", 1e3 * (secs() - t0));
    run(j, ptr, nruns, runs, idx, val, out, bounce);
}

// dsel<W> for the input's index and value types
template <int W>
void sel(const void* ptr, bool p64, const void* idx, bool i64x, const void* val, bool v64, i64 n, i64 G,
         const int* map, i64* cnt, uint16_t* oi, void* ov, int* f) {
    Ctx& c = ctx();
    auto go = [&](auto P, auto I, auto V) {
        using TP = decltype(P);
        using TI = decltype(I);
        using TV = decltype(V);
        dsel<W, TP, TI, TV><<<32 * c.sms, 256, 0, c.s>>>((const TP*)ptr, (const TI*)idx, (const TV*)val, n, G, map,
                                                         cnt, oi, (TV*)ov, f);
    };
    auto gv = [&](auto P, auto I) { v64 ? go(P, I, 0.0) : go(P, I, 0.0f); };
    auto gi = [&](auto P) { i64x ? gv(P, (int64_t)0) : gv(P, (int32_t)0); };
    p64 ? gi((int64_t)0) : gi((int32_t)0);
    CK(cudaGetLastError());
}

// pca_gpu on a CSR on the device (epg_pca_dev): K1's selection there (dsel), then the call as from the host, with the
// same entries in the same order, so the same bits as pca_gpu on the CSR copied to the host
void pca_dev(i64 n, i64 G, i64 nnz_in, const void* ptr, bool p64, const void* idx, bool i64x, const void* val,
             bool val64, const uint8_t* keep, int k, i64 min_nnz, i64 max_bytes, void* (*alloc)(void*, int64_t),
             void* actx, float* out) {
    struct Ext {  // the caller's allocator for this call only
        Ext(void* (*f)(void*, int64_t), void* c) { ext.f = f, ext.ctx = c; }
        ~Ext() { ext.f = nullptr, ext.ctx = nullptr; }
    } use(alloc, actx);
    const bool prof = std::getenv("ECA_PCA_PROFILE");
    const double t0 = secs();
    std::vector<int> map(G);
    i64 g = 0;
    for (i64 j = 0; j < G; ++j) map[j] = keep[j] ? (int)g++ : -1;
    check(n, g, k);
    if (n >= INT32_MAX) throw Skip("more than 2^31 - 1 cells");
    Ctx* cp;
    try {
        cp = &ctx();
    } catch (const std::exception& e) {
        throw Skip(std::string("GPU not available: ") + e.what());
    }
    Ctx& c = *cp;
    cudaPointerAttributes a;
    for (const void* q : {ptr, idx, val})
        if (cudaPointerGetAttributes(&a, q) != cudaSuccess || a.device != c.dev ||
            (a.type != cudaMemoryTypeDevice && a.type != cudaMemoryTypeManaged))
            cudaGetLastError(), throw Skip("X is not in the memory of device " + std::to_string(c.dev));
    CK(cudaDeviceSynchronize());  // the caller's work that made X (cupy's streams)
    const auto D2H = cudaMemcpyDeviceToHost;
    i64 pe[2];  // ptr[0], ptr[n]
    if (p64) {
        CK(cudaMemcpy(&pe[0], ptr, 8, D2H));
        CK(cudaMemcpy(&pe[1], (const int64_t*)ptr + n, 8, D2H));
    } else {
        int32_t q[2];
        CK(cudaMemcpy(&q[0], ptr, 4, D2H));
        CK(cudaMemcpy(&q[1], (const int32_t*)ptr + n, 4, D2H));
        pe[0] = q[0], pe[1] = q[1];
    }
    if (pe[0] < 0 || pe[1] > nnz_in) throw Bad("X: malformed CSR (indptr)");
    // scratch: the gene map, the row counts, their prefix sums, the flags, cub's
    size_t sb = 0;
    CK(cub::DeviceScan::InclusiveSum(nullptr, sb, (i64*)nullptr, (i64*)nullptr, (int)n, c.s));
    i64 off = 0;
    auto take = [&](i64 b) {
        const i64 o = off;
        off += (b + 255) / 256 * 256;
        return o;
    };
    const i64 om = take(4 * G), oc = take(8 * (n + 1)), op = take(8 * (n + 1)), of = take(4), os = take((i64)sb);
    std::unique_ptr<Dev> T(new Dev(off));
    int *dmap = T->at<int>(om), *df = T->at<int>(of);
    i64 *dc = T->at<i64>(oc), *dp = T->at<i64>(op);
    CK(cudaMemcpyAsync(dmap, map.data(), 4 * G, cudaMemcpyHostToDevice, c.s));
    CK(cudaMemsetAsync(dp, 0, 8, c.s));
    CK(cudaMemsetAsync(df, 0, 4, c.s));
    sel<0>(ptr, p64, idx, i64x, val, val64, n, G, dmap, dc, nullptr, nullptr, df);
    CK(cub::DeviceScan::InclusiveSum(T->at<void>(os), sb, dc + 1, dp + 1, (int)n, c.s));
    i64 nnz = 0;
    int f = 0;
    CK(cudaMemcpyAsync(&nnz, dp + n, 8, D2H, c.s));
    CK(cudaMemcpyAsync(&f, df, 4, D2H, c.s));
    CK(cudaStreamSynchronize(c.s));
    if (f & D_PTR) throw Bad("X: malformed CSR (indptr not increasing)");
    if (f & D_OOB) throw Bad("X: column index out of range");
    if (f & D_NONFINITE) throw Bad("X has NaN or Inf");
    if (f & D_UNSORTED) throw Unsorted("X is not canonical");
    // pca_gpu's route (engine.cpp), as for an input on the host
    if (nnz < min_nnz) throw Skip("nnz < NNZ_GPU");
    const i64 bytes = epg_bytes(n, g, nnz, k, val64);
    if (bytes > max_bytes) throw Skip("not enough device memory");
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    if (!alloc && (i64)fr < bytes)  // the caller's allocator: its pool may hold what is not free
        throw Skip("not enough free device memory (" + std::to_string(bytes >> 20) + " MiB needed, " +
                   std::to_string(fr >> 20) + " MiB free)");
    Job j(n, g, std::max<i64>(nnz, 1), k, val64);
    CK(cudaMemcpyAsync(j.D.at<i64>(j.L.ptr), dp, 8 * (n + 1), cudaMemcpyDeviceToDevice, c.s));
    sel<1>(ptr, p64, idx, i64x, val, val64, n, G, dmap, dp, j.D.at<uint16_t>(j.L.idx), j.raw(), df);
    CK(cudaStreamSynchronize(c.s));
    T.reset();
    if (prof)
        std::fprintf(stderr, "  gpu select   %8.2f ms (device input: nnz %lld of %lld)\n", 1e3 * (secs() - t0),
                     (long long)nnz, (long long)(pe[1] - pe[0]));
    run(j, nullptr, 0, nullptr, nullptr, nullptr, out, false, nnz);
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

EXPORT int epg_pca_dev(int64_t n, int64_t G, int64_t nnz, const void* ptr, int ptr64, const void* idx, int idx64,
                       const void* val, int val64, const uint8_t* keep, int k, int64_t min_nnz, int64_t max_bytes,
                       void* (*alloc)(void*, int64_t), void* actx, float* out, char* err, int errlen) {
    try {
        pca_dev(n, G, nnz, ptr, ptr64, idx, idx64, val, val64, keep, k, min_nnz, max_bytes, alloc, actx, out);
        return 0;
    } catch (const Skip& e) {
        std::snprintf(err, errlen, "%s", e.what());
        cudaGetLastError();
        return 5;
    } catch (const Unsorted& e) {
        std::snprintf(err, errlen, "%s", e.what());
        return 4;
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

EXPORT void epg_lapack(void* dsyevd, void* ssyevd, void* dpotrf) {
    host_syevd = (Syevd)dsyevd, host_ssyevd = (Ssyevd)ssyevd, host_potrf = (Potrf)dpotrf;
}

EXPORT void* epg_open(int64_t n, int64_t g, int64_t nnz, int k, int val64, int* rc, char* err, int errlen) {
    try {
        check(n, g, k);
        auto* j = new Job(n, g, std::max<int64_t>(nnz, 1), k, val64);
        *rc = 0;
        return j;
    } catch (const NoRoom& e) {
        std::snprintf(err, errlen, "%s", e.what());
        *rc = 2;
    } catch (const std::exception& e) {
        std::snprintf(err, errlen, "%s", e.what());
        cudaGetLastError();
        *rc = 1;
    }
    return nullptr;
}

EXPORT void epg_put(void* h, int64_t dst, const uint16_t* idx, const void* val, int64_t len) {
    auto* j = (Job*)h;
    try {
        if (dst < 0 || dst + len > j->nnz) throw Fail("epg_put: past the room for entries");
        j->put(dst, idx, val, len);
    } catch (const std::exception& e) {
        static std::mutex m;
        std::lock_guard<std::mutex> l(m);
        if (j->err.empty()) j->err = e.what();
    }
}

EXPORT void epg_put_slot(void* h, int64_t dst, const uint16_t* idx, const void* val, int64_t len, int slot) {
    auto* j = (Job*)h;
    try {
        if (dst < 0 || dst + len > j->nnz || slot < 0) throw Fail("epg_put_slot: past the room for entries");
        const cudaEvent_t e = j->slot(slot);
        j->put(dst, idx, val, len);
        CK(cudaEventRecord(e, ctx().h));
    } catch (const std::exception& e) {
        static std::mutex m;
        std::lock_guard<std::mutex> l(m);
        if (j->err.empty()) j->err = e.what();
    }
}

EXPORT void epg_slot_wait(void* h, int slot) {
    auto* j = (Job*)h;
    try {
        CK(cudaEventSynchronize(j->slot(slot)));  // never recorded: returns at once
    } catch (const std::exception& e) {
        static std::mutex m;
        std::lock_guard<std::mutex> l(m);
        if (j->err.empty()) j->err = e.what();
    }
}

EXPORT int epg_run(void* h, const int64_t* ptr, int64_t nruns, const int64_t* runs, const uint16_t* idx,
                   const void* val, float* out, int bounce, char* err, int errlen) {
    try {
        auto* j = (Job*)h;
        const Pin pa(ptr, 8 * (j->n + 1));
        run(*j, ptr, nruns, runs, idx, val, out, bounce);
        return 0;
    } catch (const NoRoom& e) {  // a fallback's cuSOLVER or workspace (Work::get); out untouched: the caller's CPU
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

EXPORT void epg_on_rows(void (*f)(void* ctx, int64_t r0, int64_t r1), void* ctx) {
    rows_f = f, rows_ctx = ctx;
}

EXPORT void epg_close(void* h) {
    try {
        // the copies epg_put queued, before their device memory is freed and K1's staging area taken back (K1 may have
        // thrown with copies in flight, and run() not called)
        cudaStreamSynchronize(ctx().h);
        delete (Job*)h;
    } catch (...) {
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
    return p.major >= 7 ? (int64_t)p.totalGlobalMem : 0;  // Volta on (0.1.6 dropped Pascal: no SASS for it)
}

// What pca() allocates, plus HEADROOM (top of file) for what CUDA takes during the call.
EXPORT int64_t epg_bytes(int64_t n, int64_t g, int64_t nnz, int k, int val64) {
    // cuSOLVER's workspace only where every call takes it (Work, sure()); a fallback's otherwise
    const i64 base = Bufs(n, g, nnz, k, val64).off + HEADROOM;
    if (base > 0.8 * epg_device_memory())  // too big for the card whatever the workspace: no CUDA context for it
        return base;
    try {
        Ctx& c = ctx();
        if (!sure(c, k + EXTRA)) return base;
        return base + Work{(int)g, k + EXTRA, nullptr, nullptr, nullptr, nullptr}.size(sol(c));
    } catch (const std::exception&) {  // no context (no device, fork()ed child) or no cuSOLVER: epg_ready, Job say why
        cudaGetLastError();
        return base + 8 * (1 + 6 * g + 2 * g * g);  // twice LAPACK's ssyevd lwork bound
    }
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
