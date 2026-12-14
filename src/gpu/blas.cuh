// The GPU engine's dense linear algebra without cuBLAS (round 12): GEMM (fp32 and fp64, column-major as BLAS, strided
// batches, split-K), the lower tiles of A A^T (SYRK's work), and X <- X L^-T (TRSM right, lower, transposed, non-unit).
// cuBLAS cost a process's first GPU call ~30 ms of dlopen, ~11 ms of cublasCreate and, on Ada, ~60 ms of lazy kernel
// loads (round 12 notes 2-3); these kernels load with the engine. Every sum runs in a fixed order (split-K partials
// added in order, in fp64): the same bits on every run on one GPU model.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace kb {
typedef long long i64;

struct Strd {  // a strided batch: item z at A + z sA, B + z sB, C + z sC
    i64 sA = 0, sB = 0, sC = 0;
};
struct Ws {  // split-K partials (S M N entries); none: no split
    void* p = nullptr;
    i64 bytes = 0;
};

template <class T>
struct Vec;  // 16 bytes of T
template <>
struct Vec<float> {
    typedef float4 V;
    static constexpr int W = 4;
    __device__ static void put(const V& v, float* x) { x[0] = v.x, x[1] = v.y, x[2] = v.z, x[3] = v.w; }
    __device__ static V make(const float* x) { return make_float4(x[0], x[1], x[2], x[3]); }
};
template <>
struct Vec<double> {
    typedef double2 V;
    static constexpr int W = 2;
    __device__ static void put(const V& v, double* x) { x[0] = v.x, x[1] = v.y; }
    __device__ static V make(const double* x) { return make_double2(x[0], x[1]); }
};

// GEMM: C = alpha op(A) op(B) + beta C, op(A) M x K (TA 0: A[m + k lda], 1: A[k + m lda]), op(B) K x N (TB 0:
// B[k + n ldb], 1: B[n + k ldb]). With W = 16 bytes / sizeof(T) (4 for fp32, 2 for fp64): a block computes BM x BN, a
// thread 2W x 2W as 2 x 2 blocks of W x W (rows ty W + {0, BM / 2}, cols tx W + {0, BN / 2}: 16-byte shared-memory
// reads without bank conflicts); tiles of BK along K through registers into a second shared buffer while the first
// is used. vec: 16-byte global loads along the contiguous dimension (aligned A, B; lda, ldb, strides multiples of W;
// scalar at the edges). TRI: block x is a lower tile pair (I >= J) of a square C (BM == BN, grid y 1): SYRK's tiles;
// the diagonal tiles are written whole. Split-K (S > 1): block z also indexes a K range of KS (a multiple of BK); the
// partials go to W (M x N each, ld M).
template <class T, int N>
struct alignas(sizeof(T) * N) Arr {  // N T read from shared memory as one access
    T x[N];
};

template <class T, int TA, int TB, int BM, int BN, int BK, bool TRI, int RW>
#ifndef KB_WARPS
#define KB_WARPS 0  // micro only: resident warps per SM asked of ptxas (0: its choice)
#endif
__global__ void __launch_bounds__((BM / (2 * RW)) * (BN / (2 * RW)),
                                  KB_WARPS ? KB_WARPS * 32 / ((BM / (2 * RW)) * (BN / (2 * RW))) : 1)
    sg(int M, int N, int K, T alpha, const T* A, int lda, const T* B, int ldb, T beta, T* C, int ldc, Strd bt, int S,
       int KS, T* W, bool vec) {
    typedef typename Vec<T>::V V;
    constexpr int VW = Vec<T>::W, TT = 2 * RW, NX = BN / TT, NT = NX * (BM / TT);
    // vectors of a tile; fewer than the threads: threads tid < that many load one
    constexpr int VA = BM * BK / VW, VB = BN * BK / VW, LA = VA > NT ? VA / NT : 1, LB = VB > NT ? VB / NT : 1;
    static_assert((VA % NT == 0 || NT % VA == 0) && (VB % NT == 0 || NT % VB == 0), "tile");
    static_assert(!TRI || BM == BN, "TRI: square tiles");
    __shared__ __align__(16) T As[2][BK][BM], Bs[2][BK][BN];
    const int tid = threadIdx.x, tx = tid % NX, ty = tid / NX;
    const bool ua = VA >= NT || tid < VA, ub = VB >= NT || tid < VB;  // loads A / B
    int z = blockIdx.z, sk = 0;
    if (S > 1) sk = z % S, z /= S;
    A += z * bt.sA, B += z * bt.sB, C += z * bt.sC;
    int bi = blockIdx.x, bj = blockIdx.y;
    if (TRI) {  // x = I (I + 1) / 2 + J
        int I = (int)((sqrtf(8.f * bi + 1.f) - 1.f) * 0.5f);
        while (I * (I + 1) / 2 > bi) --I;
        while ((I + 1) * (I + 2) / 2 <= bi) ++I;
        bj = bi - I * (I + 1) / 2, bi = I;
    }
    const int m0 = bi * BM, n0 = bj * BN;
    const int k0 = S > 1 ? sk * KS : 0, k1 = S > 1 ? min(K, k0 + KS) : K;
    V ra[LA], rb[LB];
    // Load slots: vector q of a tile with R rows (C0: contiguous along its rows, else along K) sits at element
    // tid + q NT; NT is a multiple of the vectors per column (C0) or per row (else), so slot q is slot 0 moved by q
    // NT / that many columns (C0) or rows: one pointer (the range's first tile), its step, the rows left from slot 0's
    // first row and slot 0's K offset in the tile. A tile only adds its offset (round 12 candidate F: the same loads,
    // fewer instructions and registers)
    struct Slot {
        const T* p;
        i64 step;
        int n, k, dq;  // dq: rows (not C0) or K (C0) between slots
    };
    auto slot = [&](const T* P, int ldp, bool C0, int R, int r0, int Rmax) {
        Slot o;
        int r;
        if (C0)
            r = (tid % (R / VW)) * VW, o.k = tid / (R / VW), o.dq = NT / (R / VW);
        else
            o.k = (tid % (BK / VW)) * VW, r = tid / (BK / VW), o.dq = NT / (BK / VW);
        o.n = Rmax - (r0 + r);
        o.p = C0 ? P + (r0 + r) + (i64)(k0 + o.k) * ldp : P + (k0 + o.k) + (i64)(r0 + r) * ldp;
        o.step = (i64)o.dq * ldp;
        return o;
    };
    static_assert(NT % (BM / VW) == 0 && NT % (BK / VW) == 0 && (TB == 1 ? NT % (BN / VW) == 0 : true), "slots");
    const Slot sa = slot(A, lda, TA == 0, BM, m0, M), sb = slot(B, ldb, TB == 1, BN, n0, N);
    // vector q of slot s; tail: the tile reaches past k1 (only a range's last tile can)
    auto ldv = [&](const Slot& o, i64 off, int q, bool C0, int kt, bool tail, V& v) {
        const T* p = o.p + off + q * o.step;
        const int n = C0 ? o.n : o.n - q * o.dq, k = C0 ? o.k + q * o.dq : o.k;
        T x[VW];
        if (C0) {
            const int m = tail && kt + k >= k1 ? 0 : n;
            if (vec && m >= VW) {
                v = *(const V*)p;
                return;
            }
            for (int i = 0; i < VW; ++i) x[i] = i < m ? p[i] : T(0);
        } else {
            if (n > 0 && vec && !(tail && kt + k + VW > k1)) {
                v = *(const V*)p;
                return;
            }
            for (int i = 0; i < VW; ++i) x[i] = n > 0 && (!tail || kt + k + i < k1) ? p[i] : T(0);
        }
        v = Vec<T>::make(x);
    };
    // fast: the block's rows and columns all inside C, 16-byte loads: a tile short of a range's end only checks
    const bool fast = vec && m0 + BM <= M && n0 + BN <= N;
    auto load = [&](int kt) {
        const bool tail = kt + BK > k1;
        const i64 oa = (i64)(kt - k0) * (TA == 0 ? lda : 1), ob = (i64)(kt - k0) * (TB == 1 ? ldb : 1);
        if (fast && !tail) {
            if (ua)
#pragma unroll
                for (int q = 0; q < LA; ++q) ra[q] = *(const V*)(sa.p + oa + q * sa.step);
            if (ub)
#pragma unroll
                for (int q = 0; q < LB; ++q) rb[q] = *(const V*)(sb.p + ob + q * sb.step);
            return;
        }
        if (ua)
#pragma unroll
            for (int q = 0; q < LA; ++q) ldv(sa, oa, q, TA == 0, kt, tail, ra[q]);
        if (ub)
#pragma unroll
            for (int q = 0; q < LB; ++q) ldv(sb, ob, q, TB == 1, kt, tail, rb[q]);
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int q = 0; q < LA && ua; ++q) {
            const int e = tid + q * NT;
            if (TA == 0) {
                const int r = (e % (BM / VW)) * VW, k = e / (BM / VW);
                *(V*)&As[buf][k][r] = ra[q];
            } else {
                const int k = (e % (BK / VW)) * VW, r = e / (BK / VW);
                T x[VW];
                Vec<T>::put(ra[q], x);
#pragma unroll
                for (int i = 0; i < VW; ++i) As[buf][k + i][r] = x[i];
            }
        }
#pragma unroll
        for (int q = 0; q < LB && ub; ++q) {
            const int e = tid + q * NT;
            if (TB == 1) {
                const int r = (e % (BN / VW)) * VW, k = e / (BN / VW);
                *(V*)&Bs[buf][k][r] = rb[q];
            } else {
                const int k = (e % (BK / VW)) * VW, r = e / (BK / VW);
                T x[VW];
                Vec<T>::put(rb[q], x);
#pragma unroll
                for (int i = 0; i < VW; ++i) Bs[buf][k + i][r] = x[i];
            }
        }
    };
    T acc[TT][TT] = {};
    load(k0);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int kt = k0; kt < k1; kt += BK) {
        const bool more = kt + BK < k1;
        if (more) load(kt + BK);
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            typedef Arr<T, RW> AR;
            AR a0 = *(const AR*)&As[buf][kk][ty * RW], a1 = *(const AR*)&As[buf][kk][BM / 2 + ty * RW];
            AR b0 = *(const AR*)&Bs[buf][kk][tx * RW], b1 = *(const AR*)&Bs[buf][kk][BN / 2 + tx * RW];
            T a[TT], b[TT];
#pragma unroll
            for (int i = 0; i < RW; ++i) a[i] = a0.x[i], a[RW + i] = a1.x[i], b[i] = b0.x[i], b[RW + i] = b1.x[i];
#pragma unroll
            for (int i = 0; i < TT; ++i)
#pragma unroll
                for (int j = 0; j < TT; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        if (more) {
            store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        const int n = n0 + (j < RW ? tx * RW + j : BN / 2 + tx * RW + j - RW);
        if (n >= N) continue;
#pragma unroll
        for (int i = 0; i < TT; ++i) {
            const int m = m0 + (i < RW ? ty * RW + i : BM / 2 + ty * RW + i - RW);
            if (m >= M) continue;
            if (S > 1)
                W[(i64)sk * M * N + m + (i64)n * M] = acc[i][j];
            else {
                T* c = C + m + (i64)n * ldc;
                *c = beta == T(0) ? alpha * acc[i][j] : fma(alpha, acc[i][j], beta * *c);
            }
        }
    }
}

// C = alpha (sum of the S partials, in order, in fp64) + beta C
template <class T>
__global__ void ksum(int M, int N, int S, const T* __restrict__ W, T alpha, T beta, T* __restrict__ C, int ldc) {
    const i64 mn = (i64)M * N;
    for (i64 e = blockIdx.x * (i64)blockDim.x + threadIdx.x; e < mn; e += (i64)gridDim.x * blockDim.x) {
        double s = 0;
        for (int q = 0; q < S; ++q) s += (double)W[q * mn + e];
        T* c = C + e % M + (e / M) * (i64)ldc;
        *c = beta == T(0) ? alpha * (T)s : fma(alpha, (T)s, beta * *c);
    }
}

// The inverses of L's diagonal 32 x 32 blocks (the last padded with the identity) into D (32 x 32 each, column-major):
// a warp a block, lane j column j by forward substitution.
template <class T>
__global__ void trinv(int N, const T* __restrict__ L, int ldl, T* __restrict__ D) {
    __shared__ T Ls[32][33];
    const int j = threadIdx.x, j0 = 32 * blockIdx.x;
    for (int t = 0; t < 32; ++t)  // lane j loads row j: coalesced along the column
        Ls[j][t] = j0 + j < N && j0 + t < N ? L[j0 + j + (i64)(j0 + t) * ldl] : T(j == t);
    __syncwarp();
    T x[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        T a = T(i == j);
#pragma unroll
        for (int t = 0; t < i; ++t)
            if (t >= j) a = fma(-Ls[i][t], x[t], a);
        x[i] = i < j ? T(0) : a / Ls[i][i];
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) D[blockIdx.x * 1024 + i + 32 * j] = x[i];
}

// X (M x N, ld ldx) <- X L^-T, L lower non-unit (N x N, ld ldl), by 32-column blocks: Y = X_b - X_<b L_b,<b^T (the
// columns before, solved already), then X_b = Y D_b^T (D: trinv). A block takes R rows (SM: staged in shared memory,
// else read and written in place), warp w and lane c rows w, w + 8, .. and column c of the block: L and D read along
// their columns, X and Y broadcast.
template <class T, bool SM>
__global__ void __launch_bounds__(256)
    trsm_b(int M, int N, const T* __restrict__ L, int ldl, const T* __restrict__ D, T* __restrict__ X, int ldx, int R) {
    extern __shared__ __align__(16) unsigned char kb_sm[];
    T* Xs = (T*)kb_sm;                     // R x (N + 1), SM only
    T* Ys = Xs + (SM ? R * (N + 1) : 0);  // R x 33
    const int c = threadIdx.x & 31, w = threadIdx.x >> 5, r0 = blockIdx.x * R;
    auto x = [&](int r, int j) -> T& { return SM ? Xs[r * (N + 1) + j] : X[r0 + r + (i64)j * ldx]; };
    if (SM) {
        for (int e = threadIdx.x; e < R * N; e += blockDim.x) {
            const int r = e % R, j = e / R;
            Xs[r * (N + 1) + j] = r0 + r < M ? X[r0 + r + (i64)j * ldx] : T(0);
        }
        __syncthreads();
    }
    const int rows = SM ? R : min(R, M - r0);  // R <= 32: up to 4 rows a warp, each L and D entry read once for them
    for (int j0 = 0; j0 < N; j0 += 32) {
        const bool on = j0 + c < N;
        T a[4] = {};
        if (on)
            for (int t = 0; t < j0; ++t) {
                const T l = L[j0 + c + (i64)t * ldl];
#pragma unroll
                for (int q = 0; q < 4; ++q)
                    if (w + 8 * q < rows) a[q] = fma(x(w + 8 * q, t), l, a[q]);
            }
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (w + 8 * q < rows) Ys[(w + 8 * q) * 33 + c] = on ? x(w + 8 * q, j0 + c) - a[q] : T(0);
        __syncthreads();
        const T* Db = D + (j0 / 32) * 1024;
#pragma unroll
        for (int q = 0; q < 4; ++q) a[q] = 0;
#pragma unroll 8
        for (int t = 0; t < 32; ++t) {  // D_b lower: its zeros past t = c add nothing
            const T d = Db[c + 32 * t];
#pragma unroll
            for (int q = 0; q < 4; ++q)
                if (w + 8 * q < rows) a[q] = fma(Ys[(w + 8 * q) * 33 + t], d, a[q]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (on && w + 8 * q < rows) x(w + 8 * q, j0 + c) = a[q];
        __syncthreads();
    }
    if (SM)
        for (int e = threadIdx.x; e < R * N; e += blockDim.x) {
            const int r = e % R, j = e / R;
            if (r0 + r < M) X[r0 + r + (i64)j * ldx] = Xs[r * (N + 1) + j];
        }
}

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// The split for K: the S that minimises waves x a range's length, ceil(tiles S / slots) (K / S + KC), slots = the
// GPU's SMs x the kernel's resident blocks per SM; ranges of at most KMAX (accuracy: each entry's fp32 FMA chain is a
// range long, the ranges summed in fp64) and at least KMIN, the partials (S M N entries) within ws; ties to the
// smaller S. A function of the shape and the GPU (its SMs, the kernel's occupancy there). Candidates D and E took S
// for ~512 blocks whatever the GPU, at most a quarter of the inputs' entries in partials ((M + N) K / 4): C Q's geomean
// time 1.04-1.41x the best S of 1..24 on A30 MIG / 2080 Ti / L40S / H100, this rule 1.03-1.11x (round 12 tblas12;
// the quarter cap alone cost H100 1.31x). Without KMAX (candidate G) A30 took S 1 for g 2000 b 132: chains of 2000,
// and two accuracy cases (bladder1, osp_median k 50) left Chebyshev for ssyevdx.
constexpr int KMIN = 64, KMAX = 512, KC = 64;
inline int split(i64 tiles, int M, int N, int K, i64 esz, const Ws& ws, i64 slots) {
    if (!ws.p) return 1;
    const i64 smax = std::min<i64>({K / KMIN, ws.bytes / ((i64)M * N * esz), 256});
    if (smax <= 1) return 1;
    const i64 lo = std::min<i64>(smax, (K + KMAX - 1) / KMAX);
    int S = (int)lo;
    double best = 0;
    for (i64 q = lo; q <= smax; ++q) {
        const double t = (double)((tiles * q + slots - 1) / slots) * ((double)K / q + KC);
        if (q == lo || t < best) best = t, S = (int)q;
    }
    return S;
}

// slots: SMs x resident blocks per SM of kernel f with nt threads on the current device, cached per device (f's)
template <class F>
i64 slots(F f, int nt, std::atomic<int>* cache) {
    int d = 0;
    ck(cudaGetDevice(&d), "device");
    int v = d < 16 ? cache[d].load(std::memory_order_relaxed) : 0;
    if (!v) {
        int sms = 0, occ = 0;
        ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d), "SMs");
        ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, nt, 0), "occupancy");
        v = std::max(sms * occ, 1);
        if (d < 16) cache[d].store(v, std::memory_order_relaxed);
    }
    return v;
}

#ifdef KB_SPLIT_HOOK
extern int (*kb_split_hook)(i64 tiles, int M, int N, int K, int esz);  // micro only: overrides the split
#endif

template <class T, int TA, int TB, int BM, int BN, int BK, bool TRI = false, int RW = Vec<T>::W>
void gl(cudaStream_t s, int M, int N, int K, T alpha, const T* A, int lda, const T* B, int ldb, T beta, T* C,
        int ldc, int batch, Strd bt, const Ws& ws) {
    constexpr int VW = Vec<T>::W, TT = 2 * RW;
    const bool vec = !(((uintptr_t)A | (uintptr_t)B) & 15) && !((lda | ldb) % VW) && !((bt.sA | bt.sB) % VW);
    const i64 tm = (M + BM - 1) / BM, tn = (N + BN - 1) / BN, tiles = TRI ? tm * (tm + 1) / 2 : tm * tn;
    static std::atomic<int> cache[16];
    const auto f = sg<T, TA, TB, BM, BN, BK, TRI, RW>;
    int S = batch == 1 && !TRI ? split(tiles, M, N, K, sizeof(T), ws, slots(f, (BM / TT) * (BN / TT), cache)) : 1;
#ifdef KB_SPLIT_HOOK
    if (kb_split_hook && batch == 1 && !TRI) S = kb_split_hook(tiles, M, N, K, sizeof(T));  // micro only
#endif
    int KS = K;
    if (S > 1) KS = ((K + S - 1) / S + BK - 1) / BK * BK, S = (K + KS - 1) / KS;
    const dim3 grid((unsigned)(TRI ? tiles : tm), TRI ? 1 : (unsigned)tn, batch * S);
    f<<<grid, (BM / TT) * (BN / TT), 0, s>>>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, bt, S, KS, (T*)ws.p, vec);
    if (S > 1) ksum<T><<<256, 256, 0, s>>>(M, N, S, (const T*)ws.p, alpha, beta, C, ldc);
    ck(cudaGetLastError(), "gemm");
}
template <int TA, int TB, int BM, int BN, int BK, bool TRI = false, int RW = 4>
void sgl(cudaStream_t s, int M, int N, int K, float alpha, const float* A, int lda, const float* B, int ldb,
         float beta, float* C, int ldc, int batch, Strd bt, const Ws& ws) {
    gl<float, TA, TB, BM, BN, BK, TRI, RW>(s, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, batch, bt, ws);
}

// sm_70 (Volta) on the current device, cached per device
inline bool volta() {
    static std::atomic<int> cache[16];
    int d = 0;
    ck(cudaGetDevice(&d), "device");
    int v = d < 16 ? cache[d].load(std::memory_order_relaxed) : 0;
    if (!v) {
        int ma = 0, mi = 0;
        ck(cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d), "cc");
        ck(cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d), "cc");
        v = ma == 7 && mi == 0 ? 1 : 2;
        if (d < 16) cache[d].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// fp32 GEMM, column-major as cublasSgemm(StridedBatched); ws: split-K partials (unused for batches)
inline void sgemm(cudaStream_t s, int ta, int tb, int M, int N, int K, float alpha, const float* A, int lda,
                  const float* B, int ldb, float beta, float* C, int ldc, const Ws& ws = {}, int batch = 1,
                  Strd bt = {}) {
    if (!ta && !tb && volta())  // N,N on V100: 4 x 4 a thread, 256 threads (round 13 cq1: C Q g 3000 b 52 / 92 / 132
        // 121 / 184 / 274 us against 0.1.12's 150 / 185 / 311; slower on Turing, Ada)
        sgl<0, 0, 128, 32, 16, false, 2>(s, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, batch, bt, ws);
    else if (!ta && !tb) {  // N,N (C Q, Q Z): 32 or 64 columns a block, whichever pads N less (64 on a tie)
        if ((N + 31) / 32 * 32 < (N + 63) / 64 * 64)
            sgl<0, 0, 128, 32, 8>(s, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, batch, bt, ws);
        else
            sgl<0, 0, 128, 64, 8>(s, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, batch, bt, ws);
    }
    else if (ta && !tb) sgl<1, 0, 64, 64, 16>(s, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, batch, bt, ws);
    else if (!ta && tb) sgl<0, 1, 128, 128, 8>(s, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, batch, bt, ws);
    else throw std::runtime_error("sgemm: T,T");
}

// The lower 64 x 64 tiles of C (n x n, ldc) = A A^T, A n x K (lda); batch by strides (items A + z sA, C + z sC). No
// split, so each entry is one FMA chain in k order whatever the tiles: 64 x 64 gives 128 x 128's bits (round 12
// tblas14, the engine's launches, D 1024: H100 338 against 368 us, 2080 Ti 924 / 1370, A30 MIG 5364 / 5866, V100 1145
// / 1238; V100 D 512 562 / 495 the one loss)
inline void ssyrk_lt(cudaStream_t s, int n, int K, const float* A, int lda, float* C, int ldc, int batch, i64 sA,
                     i64 sC) {
    sgl<0, 1, 64, 64, 8, true>(s, n, n, K, 1.f, A, lda, A, lda, 0.f, C, ldc, batch, Strd{sA, sA, sC}, Ws{});
}

// fp64 GEMM, column-major as cublasDgemm (N,N and T,N), 32 x 32 tiles: Rayleigh-Ritz's p x p x g and g x p x p
// (p = k + 16) wasted up to 3/4 of 64 x 64 tiles (p 66: 128 x 128); 32 x 32 was faster on every shape and GPU of
// round 12's tblas13 (T,N g 3000 p 66 at the best S: L40S 49 against 88 us, cuBLAS 91; 2080 Ti 144 / 220, cuBLAS 260)
inline void dgemm(cudaStream_t s, int ta, int tb, int M, int N, int K, double alpha, const double* A, int lda,
                  const double* B, int ldb, double beta, double* C, int ldc, const Ws& ws = {}) {
    if (!ta && !tb) gl<double, 0, 0, 32, 32, 8>(s, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, 1, {}, ws);
    else if (ta && !tb) gl<double, 1, 0, 32, 32, 8>(s, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, 1, {}, ws);
    else throw std::runtime_error("dgemm: only N,N and T,N");
}

// X (M x N, ldx) <- X L^-T as cublas?trsm(RIGHT, LOWER, T, NON_UNIT, alpha 1); ws holds the diagonal blocks'
// inverses. smax: a block's shared memory (sharedMemPerBlockOptin): 32 rows a block where they fit, down to 8, else in
// place
template <class T>
void trsm(cudaStream_t s, int M, int N, const T* L, int ldl, T* X, int ldx, int smax, const Ws& ws) {
    const int nb = (N + 31) / 32;
    if (ws.bytes < (i64)nb * 1024 * (i64)sizeof(T)) throw std::runtime_error("trsm: no workspace");
    T* D = (T*)ws.p;
    trinv<T><<<nb, 32, 0, s>>>(N, L, ldl, D);
    auto smem = [&](int R) { return (i64)R * (N + 1 + 33) * (i64)sizeof(T); };
    int R = 32;
    while (R > 8 && smem(R) > smax) R /= 2;
    if (smem(R) <= smax) {
        if (smem(R) > 48 * 1024)
            ck(cudaFuncSetAttribute(trsm_b<T, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem(R)),
               "trsm smem");
        trsm_b<T, true><<<(unsigned)((M + R - 1) / R), 256, smem(R), s>>>(M, N, L, ldl, D, X, ldx, R);
    } else {
        R = 32;
        trsm_b<T, false><<<(unsigned)((M + R - 1) / R), 256, (i64)R * 33 * sizeof(T), s>>>(M, N, L, ldl, D, X, ldx, R);
    }
    ck(cudaGetLastError(), "trsm");
}
}  // namespace kb
