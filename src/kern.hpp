// The sparse kernels of the CPU engine (DESIGN v2 §4.2), one source for both value types T: float (pca) and double
// (pcs). Thread-count invariance: every output element comes from one fixed sequence of operations, whichever thread
// runs it. Rows of X V are independent; X^T W is summed per fixed row chunk (make_chunks: a function of the data and
// B only) into the chunk's own accumulator, and the chunks are added in chunk order in fp64. No atomics, no
// reductions whose order depends on the schedule.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sys/mman.h>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <array>
#include <immintrin.h>

#include "eca_pca.h"
#include "pool.hpp"

namespace kern {
using i64 = int64_t;

// 64-byte aligned, not zeroed. A 64 B row of V or Y that straddles two cache lines costs 20-40% per operator
// application (cpu.md §5.4, numpy's 16 B alignment).
struct Free {
    bool own = true;  // false: memory K1 was lent (the GPU route's page-locked staging area)
    void operator()(void* p) const {
        if (own) std::free(p);
    }
};
template <class T>
using Arr = std::unique_ptr<T[], Free>;
// Blocks of 32 MiB and more, which glibc maps afresh on every call (its mmap threshold stops at 32 MiB): transparent
// huge pages, where the kernel gives them on request (THP "madvise" mode, as on Sherlock). Otherwise the first write
// of every 4 KiB faults: Lymph's 214 MB staging area on every call, 1.7 GB at 1M rows. Not for a K1 staging area
// with a gene mask (hp false): each block writes only the start of its part (the HVGs' entries, often 5-10%), and a
// huge page there held 2 MB per block for ~0.1-0.4 MB written (eca-olap 2026-12-08: the peak above the copy's). Those
// get 4 KiB pages, also where THP is "always".
inline void* huge(void* p, size_t bytes, bool hp = true) {
    if (p && bytes >= ((size_t)32 << 20)) {
        const uintptr_t a = ((uintptr_t)p + 4095) / 4096 * 4096, b = ((uintptr_t)p + bytes) / 4096 * 4096;
        madvise((void*)a, b - a, hp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    }
    return p;
}
template <class T>
Arr<T> alloc(i64 m, bool hp = true) {
    const size_t bytes = ((size_t)std::max<i64>(m, 1) * sizeof(T) + 63) / 64 * 64;
    void* p = huge(std::aligned_alloc(64, bytes), bytes, hp);
    if (!p) throw std::bad_alloc();
    return Arr<T>((T*)p);
}

// The block width of the kernels: the column indices of X are byte offsets into a g x BW row-major block of T.
constexpr int BW = 16;
// The offsets fit 16 bits as offset / 8 (f32: g <= 8192, every HVG input): Xh 6 instead of 8 B per entry, read with
// a scale-8 address, no shift.
inline bool use16(i64 g, size_t t) { return (g - 1) * BW * (i64)t / 8 <= 65535; }

// The matrix the operator applies: Xh, n x g CSR (values T), with mu its column means (fp64, the implicit centre:
// Xc = Xh - 1 mu^T). s2 = sum over rows of nnz_r^2. Row r has ptr[r + 1] - ptr[r] entries (ptr: their prefix sums,
// nnz = ptr[n]) at idx / val + beg[r]: K1 leaves them where it selected them, in a staging area laid out like the
// input (borrow-verdicts #5: compacting it cost 14-27% of K1, its page faults included). Gene j as the byte offset
// j BW sizeof(T) of its row in a g x BW block (no shift or sign extension per entry: X V -11%, cpu.md §2.5): i16 holds
// offset / 8 when use16(g), else idx the offset; the other is null.
template <class T>
struct Csr {
    i64 n = 0, g = 0, nnz = 0, s2 = 0;
    Arr<i64> ptr, beg;
    Arr<int32_t> idx;
    Arr<uint16_t> i16;
    Arr<T> val;
    Arr<double> mu;
    Arr<i64> cnt;  // nonzeros per column
};

// The GPU route (pca_gpu). stage(nnz_in, bytes, esz, maxblk), before the select pass, may lend page-locked memory for
// the staging area (null: K1 allocates it; esz: bytes per staged value; maxblk: the most input entries of a K1 block).
// If it sets put, each K1 block's selected entries go to put(staging offset, entries) as soon as the block is done
// (the GPU engine copies them while K1 selects the rest). If it sets slot instead, there is no staging area: each K1
// block selects into slot() (page-locked room for maxblk entries: u16 gene numbers, values at vo bytes), and the
// blocks go back in order with sput(slot, compact offset, entries; 0 if the block is invalid), each once it and every
// block before it are done (a block done early keeps its slot until then). take(nnz), once nnz is known, says whether
// the GPU takes the call: then K1 stops there and leaves the selected
// entries as they are (raw values, u16 gene numbers) for the GPU engine, which computes the statistics and Xh itself;
// X has n, g, nnz and ptr, the staging area is described here.
struct Hook {
    std::function<void*(i64 nnz_in, i64 bytes, int esz, i64 maxblk)> stage;
    std::function<void(i64 at, i64 len)> put;
    std::function<char*()> slot;
    std::function<void(char* slot, i64 at, i64 len)> sput;
    i64 vo = 0;
    std::function<bool(i64 nnz)> take;
    // filled when the GPU takes the call
    const uint16_t* idx = nullptr;  // gene numbers, laid out like the input
    const void* val = nullptr;      // the input's values (float, or double when val64), laid out alike
    bool val64 = false, lent = false;
    std::vector<i64> runs;  // per K1 block: (staging offset, compact offset, entries)
    std::unique_ptr<char[], Free> hold[2];  // the staging arrays when K1 allocated them
};

// f(ix, S): the byte offset of entry p is (uint32_t)ix[p] * S
template <class T, class F>
void with_idx(const Csr<T>& X, F&& f) {
    if (X.i16) f(X.i16.get(), std::integral_constant<i64, 8>());
    else f(X.idx.get(), std::integral_constant<i64, 1>());
}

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

// Row chunks of X^T W (borrow-verdicts #6), from ptr (the row lengths), g and B only. Their number: m = the runs of
// 256 rows that hold about max(2^18, 8 g B) nonzeros (cpu.md §2.1), rounded up to 1, 2, 4 or a multiple of 12, which
// 2, 3, 4, 6 and 12 threads share evenly (a count of 3 or 5 left 2 threads a round with one chunk). The boundaries
// split nnz + 1.2 rows into equal parts (merge-spmv's cost of a row; measured 1.96 ns a row against 1.66 an entry).
// Chunk a is rows [b[a], b[a + 1]).
struct Chunks {
    std::vector<i64> b;
    i64 count() const { return (i64)b.size() - 1; }
    i64 lo(i64 a) const { return b[a]; }
};
inline Chunks make_chunks(i64 n, i64 g, const i64* ptr, int B) {
    const i64 R = 256, runs = std::max<i64>(1, (n + R - 1) / R), nnz = ptr[n];
    const double d = n > 0 ? (double)nnz / n : 0, want = d > 0 ? std::max<i64>(1 << 18, 8 * g * B) / (R * d) : runs;
    const i64 rows = R * std::clamp<i64>(std::llround(std::min<double>(want, runs)), 1, runs);
    const i64 m = (n + rows - 1) / rows, nc = m <= 2 ? m : m <= 4 ? 4 : (m + 11) / 12 * 12;
    Chunks C{std::vector<i64>(nc + 1, n)};
    C.b[0] = 0;
    const double row = 1.2, total = (double)nnz + row * n;
    for (i64 a = 1; a < nc; ++a) {  // the first row r with ptr[r] + row r >= a / nc of the total
        i64 lo = 0, hi = n;
        while (lo < hi) {
            const i64 r = (lo + hi) / 2;
            if ((double)ptr[r] + row * r < total * a / nc) lo = r + 1;
            else hi = r;
        }
        C.b[a] = lo;
    }
    return C;
}

// K2. Y (n x B) = Xh V - 1 t^T with t = mu^T V (fp64, rounded to T). Each row is one sum in the order of its entries,
// as U independent FMA chains (U = 4 hides the FMA latency) added at the end.
template <class T, int B, int U = 4>
void xv(const Csr<T>& X, const T* V, T* Y, Pool& pool) {
    static_assert(B == BW, "the column offsets are into blocks of BW columns");
    using vec = typename Vec<T, B>::v;
    constexpr int NV = Vec<T, B>::NV;
    double s[B] = {};
    for (i64 j = 0; j < X.g; ++j)
        for (int c = 0; c < B; ++c) s[c] += X.mu[j] * (double)V[j * B + c];
    alignas(64) T t[B];
    for (int c = 0; c < B; ++c) t[c] = (T)s[c];
    const i64 R = 256;
    with_idx(X, [&](const auto* ix, auto S) {
        pool.run((X.n + R - 1) / R, [&](i64 a) {
            const vec* tt = (const vec*)t;
            for (i64 r = a * R; r < std::min(X.n, a * R + R); ++r) {
                vec acc[U][NV];
                for (int u = 0; u < U; ++u)
                    for (int q = 0; q < NV; ++q) acc[u][q] = vec{};
                i64 p = X.beg[r];
                const i64 e = p + X.ptr[r + 1] - X.ptr[r];
                for (; p + U <= e; p += U)
#pragma GCC unroll 8
                    for (int u = 0; u < U; ++u) {
                        const T x = X.val[p + u];
                        const vec* v = (const vec*)((const char*)V + (uint32_t)ix[p + u] * S);
                        for (int q = 0; q < NV; ++q) acc[u][q] += x * v[q];
                    }
                for (; p < e; ++p) {
                    const T x = X.val[p];
                    const vec* v = (const vec*)((const char*)V + (uint32_t)ix[p] * S);
                    for (int q = 0; q < NV; ++q) acc[0][q] += x * v[q];
                }
                for (int u = 1; u < U; ++u)
                    for (int q = 0; q < NV; ++q) acc[0][q] += acc[u][q];
                vec* y = (vec*)(Y + r * B);
                for (int q = 0; q < NV; ++q) y[q] = acc[0][q] - tt[q];
            }
        });
    });
}

// K3. Z (g x B, fp64) = Xc^T W = Xh^T W - mu (1^T W). Chunk a scatters its rows into its own g x B accumulator in T
// (part + a g B) and sums its rows of W in fp64 (ps + a B); then every gene adds the chunks in chunk order in fp64.
// part: C.count() * g * B, ps: C.count() * B, both scratch.
template <class T, int B>
void xtw(const Csr<T>& X, const Chunks& C, const T* W, T* part, double* ps, double* Z, Pool& pool) {
    static_assert(B == BW, "the column offsets are into blocks of BW columns");
    using vec = typename Vec<T, B>::v;
    constexpr int NV = Vec<T, B>::NV;
    const i64 g = X.g, nc = C.count();
    with_idx(X, [&](const auto* ix, auto S) {
        pool.run(nc, [&](i64 a) {
            T* acc = part + a * g * B;
            std::memset(acc, 0, sizeof(T) * g * B);
            double s[B] = {};
            for (i64 r = C.lo(a); r < C.lo(a + 1); ++r) {
                const vec* w = (const vec*)(W + r * B);
                vec wr[NV];
                for (int q = 0; q < NV; ++q) wr[q] = w[q];
                for (int c = 0; c < B; ++c) s[c] += (double)W[r * B + c];
                for (i64 p = X.beg[r], e = p + X.ptr[r + 1] - X.ptr[r]; p < e; ++p) {
                    const T x = X.val[p];
                    vec* z = (vec*)((char*)acc + (uint32_t)ix[p] * S);
                    for (int q = 0; q < NV; ++q) z[q] += x * wr[q];
                }
            }
            std::memcpy(ps + a * B, s, sizeof s);
        });
    });
    double s[B] = {};
    for (i64 a = 0; a < nc; ++a)
        for (int c = 0; c < B; ++c) s[c] += ps[a * B + c];
    // per gene block, chunk by chunk: each chunk's part of the block is contiguous (one gene at a time strode g B
    // elements between chunks: a TLB miss per read). The same sums in the same order.
    const i64 G = 64;
    pool.run((g + G - 1) / G, [&](i64 b) {
        const i64 j0 = b * G, nj = std::min(g, j0 + G) - j0;
        alignas(64) double z[G * B] = {};
        for (i64 a = 0; a < nc; ++a) {
            const T* pp = part + (a * g + j0) * B;
            for (i64 e = 0; e < nj * B; ++e) z[e] += (double)pp[e];
        }
        for (i64 j = 0; j < nj; ++j)
            for (int c = 0; c < B; ++c) Z[(j0 + j) * B + c] = z[j * B + c] - X.mu[j0 + j] * s[c];
    });
}

// Rows r[0], r[1], ... of X as a CSR of their own (copied, in that order; the same mu, so the same implicit centre):
// the operator on a row subsample.
template <class T>
Csr<T> rows(const Csr<T>& X, const std::vector<i64>& r, Pool& pool) {
    Csr<T> S;
    S.n = (i64)r.size(), S.g = X.g, S.ptr = alloc<i64>(S.n + 1), S.beg = alloc<i64>(S.n), S.mu = alloc<double>(X.g);
    S.ptr[0] = 0;
    for (i64 i = 0; i < S.n; ++i) {
        const i64 len = X.ptr[r[i] + 1] - X.ptr[r[i]];
        S.beg[i] = S.ptr[i], S.ptr[i + 1] = S.ptr[i] + len, S.s2 += len * len;
    }
    S.nnz = S.ptr[S.n];
    std::copy(X.mu.get(), X.mu.get() + X.g, S.mu.get());
    S.val = alloc<T>(S.nnz);
    if (X.i16) S.i16 = alloc<uint16_t>(S.nnz);
    else S.idx = alloc<int32_t>(S.nnz);
    const i64 R = 4096;
    pool.run((S.n + R - 1) / R, [&](i64 a) {
        for (i64 i = a * R; i < std::min(S.n, a * R + R); ++i) {
            const i64 p = X.beg[r[i]], q = S.ptr[i], len = S.ptr[i + 1] - q;
            std::memcpy(S.val.get() + q, X.val.get() + p, sizeof(T) * len);
            if (X.i16) std::memcpy(S.i16.get() + q, X.i16.get() + p, sizeof(uint16_t) * len);
            else std::memcpy(S.idx.get() + q, X.idx.get() + p, sizeof(int32_t) * len);
        }
    });
    return S;
}

// K1 throws Invalid (the binding raises ValueError) for NaN/Inf among the values used, values too large, or a
// malformed CSR.
struct Invalid : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// K1. The caller's CSR (any of int32/int64 indptr and indices, float32/float64 values; not copied) -> X = Xh.
//  - Columns: those with keep set (pca: the HVGs; pcs: all), renumbered in order. Explicit zeros are dropped, so
//    nnz, s2 and with them the plan are those of the same matrix given dense.
//  - One pass over the input: K1 blocks of rows (about 2^20 input nonzeros each) select into a staging area laid
//    out like the input, which becomes X (X.beg). The caller's X is read once (review2-speed #2: a separate
//    counting pass reads its indices twice).
//  - Values become h(x): pca clip((x - m)/sd, +-10) - clip(-m/sd, +-10) (scanpy's scale(max_value=10) less the
//    value of a zero, so Xh keeps X's pattern); pcs with scale x/sd; pcs x. m and sd (ddof 1) per gene over all n
//    cells, in fp64 by two passes over Xh in at most 64 row superblocks added in order. sd = 1 for a constant gene,
//    decided exactly (no nonzero; or n nonzeros, all equal), never by a threshold (DESIGN v2 §1.3).
//  - A gene with n nonzeros (dense anyway) is centred explicitly: pca clip((x - m)/sd, +-10), pcs (x - m)/sd, pcs
//    without scale x - m; a constant one takes m = its value, so it becomes exactly 0. Then the implicit centre of
//    such a gene is about 0, and a nearly constant float64 gene (sd a few ulps) is not cancelled against a centre
//    1e15 times its spread (review2-correctness #12; the f32 kernels, DESIGN v2 §1.3).
//  - mu: the column means of h as stored in T.
//  - Returns false (X unusable) if some row's indices are not strictly increasing: the caller sorts and sums
//    duplicates and calls again. The order of a row's entries is the order of its sums.
//  - hook (pca_gpu, if given): see Hook.
// Every result is a function of the input alone: K1 blocks only move values; the sums run over the superblocks of
// Xh, a function of its nnz.
// K1's select of one row with a gene mask, 8 entries at a time (int32 gene numbers, float values, u16 out). The row's
// checks run in the same pass (gene numbers strictly increasing and in [0, G), as the scalar loop's; the lookups
// clamped). Each 8 entries' new gene numbers are looked up in a u16 map, the kept ones moved to the front by a
// permutation, all 8 written at c (the room past c is the row's own input room) and c advanced by the kept count: the
// same entries, in the same order, as the scalar loop. Returns 0, or 1 (not increasing) or 2 (out of range), and then c
// is back where it was. The lookup is most of the cost (round 11: fullX's 300M entries, 4 threads, EPYC 7543 76 ms, 35
// with the lookup replaced by arithmetic; reading idx and val alone 30; the map's size hardly matters: int32 or u16
// alike, a bitmap slower). Two forms, by CPU (micro/k1map.cpp, fullX's shape, 4 threads, ms; round 10's int32 map by a
// gather (Intel) or 8 loads (AMD) / a gather from the u16 map / u16 lanes): Xeon 5118 116 / 114 / 130 (a gather:
// GATHER_CPU), EPYC 7502 95 / 109 / 78, EPYC 7543 77 / 75 / 60, Xeon E5-2640 v4 197 / 170 / 142 (u16 lanes).
#ifdef __AVX2__
// Intel with AVX-512 (Skylake-SP; Sapphire Rapids runs _core_v4): sel_row's gather is fast there; elsewhere
// (AMD, Broadwell) sel_row16u's scalar lookups into 16-bit lanes
inline const bool GATHER_CPU = [] {
    __builtin_cpu_init();
    return __builtin_cpu_is("intel") && __builtin_cpu_supports("avx512f");
}();
inline const std::array<std::array<int32_t, 8>, 256> LANES = [] {
    std::array<std::array<int32_t, 8>, 256> a{};
    for (int m = 0; m < 256; ++m)
        for (int i = 0, k = 0; i < 8; ++i)
            if (m >> i & 1) a[m][k++] = i;
    return a;
}();
// LANES for 16-bit lanes, as pshufb's byte control
inline const std::array<std::array<uint8_t, 16>, 256> LANES2 = [] {
    std::array<std::array<uint8_t, 16>, 256> a{};
    for (int m = 0; m < 256; ++m) {
        int k = 0;
        for (int i = 0; i < 8; ++i)
            if (m >> i & 1) a[m][2 * k] = (uint8_t)(2 * i), a[m][2 * k + 1] = (uint8_t)(2 * i + 1), ++k;
        for (; k < 8; ++k) a[m][2 * k] = a[m][2 * k + 1] = 0x80;
    }
    return a;
}();
// the row's checks for entries q.. q + 7 into inc (all lanes increasing) and ob (some lane out of range)
inline void sel_chk(const int32_t* idx, i64 q, __m256i j8, __m256i gm, __m256i& inc, __m256i& ob) {
    // each entry against the one before it; the row's first has none (its lane always passes)
    const __m256i prev = q ? _mm256_loadu_si256((const __m256i*)(idx + q - 1))
                           : _mm256_permutevar8x32_epi32(j8, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6));
    __m256i up = _mm256_cmpgt_epi32(j8, prev);
    if (!q) up = _mm256_or_si256(up, _mm256_setr_epi32(-1, 0, 0, 0, 0, 0, 0, 0));
    inc = _mm256_and_si256(inc, up);
    const __m256i z = _mm256_setzero_si256();
    ob = _mm256_or_si256(ob, _mm256_or_si256(_mm256_cmpgt_epi32(z, j8), _mm256_cmpgt_epi32(j8, gm)));
}
// a gather from the u16 map (4 bytes at 2 j, the upper 2 masked off: the map has a pad entry past G)
inline int sel_row(const int32_t* idx, const float* val, i64 L, const uint16_t* map, i64 G, uint16_t* oj, float* ox,
                   i64& c) {
    const i64 c0 = c;
    const __m256i z = _mm256_setzero_si256(), gm = _mm256_set1_epi32((int32_t)(G - 1)), neg = _mm256_set1_epi32(-1);
    __m256i inc = neg, ob = z;
    i64 q = 0;
    for (; q + 8 <= L; q += 8) {
        const __m256i j8 = _mm256_loadu_si256((const __m256i*)(idx + q));
        sel_chk(idx, q, j8, gm, inc, ob);
        const __m256i m8 = _mm256_and_si256(
            _mm256_i32gather_epi32((const int*)map, _mm256_min_epi32(_mm256_max_epi32(j8, z), gm), 2),
            _mm256_set1_epi32(0xFFFF));
        const int mk = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(m8, _mm256_set1_epi32(0xFFFF)))) & 0xFF;
        const __m256i pm = _mm256_loadu_si256((const __m256i*)LANES[mk].data());
        const __m256i mc = _mm256_permutevar8x32_epi32(m8, pm);
        _mm_storeu_si128((__m128i*)(oj + c),
                         _mm_packus_epi32(_mm256_castsi256_si128(mc), _mm256_extracti128_si256(mc, 1)));
        _mm256_storeu_ps(ox + c, _mm256_permutevar8x32_ps(_mm256_loadu_ps(val + q), pm));
        c += __builtin_popcount(mk);
    }
    int up = _mm256_movemask_epi8(inc) == -1, out = !_mm256_testz_si256(ob, ob);
    for (; q < L; ++q) {
        const int32_t j = idx[q];
        up &= q == 0 || j > idx[q - 1];
        out |= j < 0 || j >= G;
        const uint16_t m = map[j < 0 ? 0 : j >= G ? G - 1 : j];
        oj[c] = m, ox[c] = val[q];
        c += m != 0xFFFF;
    }
    if (up && !out) return 0;
    c = c0;
    return up ? 2 : 1;
}
// each of the 8 gene numbers read from idx,
// clamped by a compare and a move and looked up straight into a 16-bit lane (vpinsrw with the load folded in), the kept
// lanes moved to the front by pshufb (LANES2)
inline int sel_row16u(const int32_t* idx, const float* val, i64 L, const uint16_t* map, i64 G, uint16_t* oj,
                      float* ox, i64& c) {
    const i64 c0 = c;
    const __m256i z = _mm256_setzero_si256(), gm = _mm256_set1_epi32((int32_t)(G - 1)), neg = _mm256_set1_epi32(-1);
    const __m128i none = _mm_set1_epi16(-1);
    __m256i inc = neg, ob = z;
    const uint32_t ug = (uint32_t)G;
    auto at = [&](i64 e) -> int {
        const uint32_t u = (uint32_t)idx[e];
        return map[u < ug ? u : 0];
    };
    i64 q = 0;
    for (; q + 8 <= L; q += 8) {
        sel_chk(idx, q, _mm256_loadu_si256((const __m256i*)(idx + q)), gm, inc, ob);
        __m128i m = _mm_cvtsi32_si128(at(q));
        m = _mm_insert_epi16(m, at(q + 1), 1);
        m = _mm_insert_epi16(m, at(q + 2), 2);
        m = _mm_insert_epi16(m, at(q + 3), 3);
        m = _mm_insert_epi16(m, at(q + 4), 4);
        m = _mm_insert_epi16(m, at(q + 5), 5);
        m = _mm_insert_epi16(m, at(q + 6), 6);
        m = _mm_insert_epi16(m, at(q + 7), 7);
        const int mk = ~_mm_movemask_epi8(_mm_packs_epi16(_mm_cmpeq_epi16(m, none), _mm_setzero_si128())) & 0xFF;
        _mm_storeu_si128((__m128i*)(oj + c), _mm_shuffle_epi8(m, _mm_loadu_si128((const __m128i*)LANES2[mk].data())));
        _mm256_storeu_ps(ox + c, _mm256_permutevar8x32_ps(_mm256_loadu_ps(val + q),
                                                          _mm256_loadu_si256((const __m256i*)LANES[mk].data())));
        c += __builtin_popcount(mk);
    }
    int up = _mm256_movemask_epi8(inc) == -1, out = !_mm256_testz_si256(ob, ob);
    for (; q < L; ++q) {
        const int32_t j = idx[q];
        up &= q == 0 || j > idx[q - 1];
        out |= j < 0 || j >= G;
        const int m = at(q);
        oj[c] = (uint16_t)m, ox[c] = val[q];
        c += m != 0xFFFF;
    }
    if (up && !out) return 0;
    c = c0;
    return up ? 2 : 1;
}
#endif
#ifdef __AVX512F__
// _core_v4's (Sapphire Rapids and later: Intel, so a gather from the u16 map): 16 entries at a time, the kept ones moved
// to the front by vpcompressd in registers and the gene numbers narrowed by vpmovdw; the row's last group by masked
// loads (nothing read past the row) and masked stores (nothing written past the kept entries), its lanes past the row
// counted as increasing and in range and not kept. The same entries, in the same order, and the same codes as sel_row.
// Micro (Xeon 8462Y+, 4 threads, ms): AVX2 int32 gather (0.1.10) 60.6, 16 lanes int32 60.5, 16 lanes u16 56.2; u16
// lanes by vpinsrw + vpcompressw 53.5 (needs VBMI2 and a power-of-two map: not taken).
inline int sel_row16(const int32_t* idx, const float* val, i64 L, const uint16_t* map, i64 G, uint16_t* oj, float* ox,
                     i64& c) {
    const i64 c0 = c;
    const __m512i gm = _mm512_set1_epi32((int32_t)(G - 1));
    const __m512i sh = _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    __mmask16 inc = 0xFFFF, ob = 0;
    for (i64 q = 0; q < L; q += 16) {
        const __mmask16 lm = L - q >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << (L - q)) - 1);
        const __m512i j16 = _mm512_maskz_loadu_epi32(lm, idx + q);
        // each entry against the one before it; the row's first has none (its lane always passes)
        const __m512i prev = q ? _mm512_maskz_loadu_epi32(lm, idx + q - 1) : _mm512_permutexvar_epi32(sh, j16);
        inc &= _mm512_cmpgt_epi32_mask(j16, prev) | (__mmask16)~lm | (__mmask16)(q == 0);
        ob |= _mm512_mask_cmpgt_epu32_mask(lm, j16, gm);  // < 0 or >= G
        const __m512i m16 =
            _mm512_and_si512(_mm512_i32gather_epi32(_mm512_min_epu32(j16, gm), map, 2), _mm512_set1_epi32(0xFFFF));
        const __mmask16 mk = _mm512_mask_cmpneq_epi32_mask(lm, m16, _mm512_set1_epi32(0xFFFF));
        const __m256i mj = _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(mk, m16));
        const __m512 mx = _mm512_maskz_compress_ps(mk, _mm512_maskz_loadu_ps(lm, val + q));
        const int k = __builtin_popcount(mk);
        if (lm == 0xFFFF) {  // all 16 written at c: the room past c is the row's own input room
            _mm256_storeu_si256((__m256i*)(oj + c), mj);
            _mm512_storeu_ps(ox + c, mx);
        } else {
            const __mmask16 sm = (__mmask16)((1u << k) - 1);
            _mm256_mask_storeu_epi16(oj + c, sm, mj);
            _mm512_mask_storeu_ps(ox + c, sm, mx);
        }
        c += k;
    }
    if (inc == 0xFFFF && !ob) return 0;
    c = c0;
    return inc == 0xFFFF ? 2 : 1;
}
#endif

template <class T, class P, class I, class V, class J>
bool prep(const ep::In& in, int mode, Pool& pool, Csr<T>& X, Hook* hook) {
    using S = std::conditional_t<(sizeof(V) > sizeof(T)), V, T>;  // staged values: the input's precision until h
    const P* ptr = (const P*)in.ptr;
    const I* idx = (const I*)in.idx;
    const V* val = (const V*)in.val;
    const i64 n = in.n, G = in.G;
    const int64_t* rows = in.rows;
    // ep_run_rows: X is the caller's rows[r], r < n. Row r starts at src(r) in the caller's arrays and at stg(r) in a
    // CSR of those rows alone (cum, from their lengths), which is all the rest sees: the result is that CSR's.
    std::vector<i64> cum;
    if (rows) {
        if (n < 1 || G < 1) throw Invalid("X: malformed CSR (indptr)");
        cum.resize(n + 1);
        cum[0] = 0;
        for (i64 r = 0; r < n; ++r) {
            const int64_t s = rows[r];
            if (s < 0 || s >= in.nsrc || (r && s <= rows[r - 1]))
                throw Invalid("rows: not strictly increasing row numbers of X");
            const i64 a = (i64)ptr[s], b = (i64)ptr[s + 1];
            if (a < 0 || b < a || b > in.nnz) throw Invalid("X: malformed CSR (indptr)");
            cum[r + 1] = cum[r] + (b - a);
        }
    } else {
        if (n < 1 || G < 1 || (i64)ptr[0] < 0 || (i64)ptr[n] > in.nnz) throw Invalid("X: malformed CSR (indptr)");
        for (i64 r = 0; r < n; ++r)
            if (ptr[r + 1] < ptr[r]) throw Invalid("X: malformed CSR (indptr not increasing)");
    }
    auto src = [&](i64 r) -> i64 { return rows ? (i64)ptr[rows[r]] : (i64)ptr[r]; };
    auto stg = [&](i64 r) -> i64 { return rows ? cum[r] : (i64)ptr[r] - (i64)ptr[0]; };
    std::vector<int32_t> map(G);
    i64 g = 0;
    for (i64 j = 0; j < G; ++j) map[j] = in.keep[j] ? (int32_t)g++ : -1;
    const bool ident = g == G;  // every gene kept
#ifdef __AVX2__
    // the vectorized select's map (0xFFFF: dropped; the kept genes number below 8192, use16), a pad entry past G for
    // the gathers' 4-byte reads
    std::vector<uint16_t> map16;
    if constexpr (std::is_same_v<J, uint16_t>)
        if (!ident) {
            map16.assign(G + 1, 0xFFFF);
            for (i64 j = 0; j < G; ++j)
                if (map[j] >= 0) map16[j] = (uint16_t)map[j];
        }
#endif
    if (g > INT32_MAX / (BW * (i64)sizeof(T))) throw Invalid("X: too many columns (the byte offsets need 32 bits)");

    // pass 1: select. Per row: check the indices (strictly increasing: then in range if the ends are), copy every
    // entry and advance past the kept ones (no branch on the data), then drop zeros and check the kept values.
    // One staging area with room for every input entry, block b at its input offset: one allocation (an mmap per
    // block serialises the other threads' page faults), and only what is written gets pages.
    struct Blk {
        i64 size = 0, s2 = 0;
        bool oob = false, nonfinite = false, unsorted = false;
    };
    const i64 nnz_in = stg(n), nb = std::max<i64>(1, (nnz_in + (1 << 20) - 1) >> 20);
    std::vector<i64> rb(nb + 1);
    for (i64 b = 0; b <= nb; ++b)
        rb[b] = rows ? std::lower_bound(cum.begin(), cum.end(), nnz_in * b / nb) - cum.begin()
                     : std::lower_bound(ptr, ptr + n + 1, (P)((i64)ptr[0] + nnz_in * b / nb)) - ptr;
    rb[0] = 0, rb[nb] = n;
    i64 maxblk = 0;
    for (i64 b = 0; b < nb; ++b) maxblk = std::max<i64>(maxblk, stg(rb[b + 1]) - stg(rb[b]));
    std::vector<Blk> blk(nb);
    const bool prof = std::getenv("ECA_PCA_PROFILE");
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double tk = now(), tsel = 0, tsta = 0;
    // gene numbers (then offsets) and values; in lent page-locked memory on the GPU route (u16 gene numbers only)
    Arr<J> sj;
    Arr<S> sx;
    const i64 jb = (nnz_in * (i64)sizeof(J) + 4095) / 4096 * 4096;
    char* lent = hook && sizeof(J) == 2
                     ? (char*)hook->stage(nnz_in, jb + nnz_in * (i64)sizeof(S), (int)sizeof(S), maxblk)
                     : nullptr;
    const bool ring = hook && sizeof(J) == 2 && hook->slot;
    if (lent)
        sj = Arr<J>((J*)lent, Free{false}), sx = Arr<S>((S*)(lent + jb), Free{false});
    else if (!ring)
        sj = alloc<J>(nnz_in, g == G), sx = alloc<S>(nnz_in, g == G);  // a gene mask: sparse writes, 4 KiB pages
    X.n = n, X.g = g, X.ptr = alloc<i64>(n + 1), X.beg = alloc<i64>(n);
    X.ptr[0] = 0;
    // ring: the blocks done, handed to sput in order at their compact offsets (round 10: a gene mask too, and explicit
    // zeros, need no staging area then)
    std::vector<std::pair<char*, i64>> done(ring ? nb : 0, {nullptr, 0});
    std::mutex dm;
    i64 next = 0, placed = 0;
    auto place = [&](i64 b, char* sl, i64 len) {
        std::lock_guard<std::mutex> l(dm);
        done[b] = {sl, len};
        for (; next < nb && done[next].first; ++next) {
            hook->sput(done[next].first, placed, done[next].second);
            placed += done[next].second;
        }
    };
    auto body = [&](i64 b, char* sl) {
        Blk& B = blk[b];
        const i64 lo = rb[b], hi = rb[b + 1], at = stg(lo);
        J* bj = ring ? (J*)sl : sj.get() + at;
        S* bx = ring ? (S*)(sl + hook->vo) : sx.get() + at;
        bool oob = false, nonfinite = false, unsorted = false;
        i64 s2 = 0, c = 0;
        for (i64 r = lo; r < hi; ++r) {
            const i64 q0 = src(r), q1 = q0 + (stg(r + 1) - stg(r));
            const i64 c0 = c;
#ifdef __AVX2__
            if constexpr (std::is_same_v<I, int32_t> && std::is_same_v<V, float> && std::is_same_v<S, float> &&
                          std::is_same_v<J, uint16_t>)
                if (!ident) {
#ifdef __AVX512F__
                    const int e = sel_row16(idx + q0, val + q0, q1 - q0, map16.data(), G, bj, bx, c);
#else
                    const int e = GATHER_CPU ? sel_row(idx + q0, val + q0, q1 - q0, map16.data(), G, bj, bx, c)
                                             : sel_row16u(idx + q0, val + q0, q1 - q0, map16.data(), G, bj, bx, c);
#endif
                    unsorted |= e == 1, oob |= e == 2;
                    if (e) continue;
                    goto kept;
                }
#endif
            {
            int inc = 1;  // int, not bool: the loop vectorizes (0.4 against 1.1 ns per entry)
            for (i64 q = q0 + 1; q < q1; ++q) inc &= idx[q] > idx[q - 1];
            unsorted |= !inc;
            if (!inc) continue;
            if (q1 > q0 && ((i64)idx[q0] < 0 || (i64)idx[q1 - 1] >= G)) {
                oob = true;
                continue;
            }
            if (ident) {  // map is the identity: a plain copy, which vectorizes (round 10, 150M entries on 4
                          // EPYC 7543 cores: 54 -> 18-20 ms)
                J* __restrict oj = bj + c;
                S* __restrict ox = bx + c;
                const I* __restrict ij = idx + q0;
                const V* __restrict iv = val + q0;
                for (i64 e = 0, L = q1 - q0; e < L; ++e) oj[e] = (J)ij[e], ox[e] = (S)iv[e];
                c += q1 - q0;
            } else
                for (i64 q = q0; q < q1; ++q) {
                    const int32_t m = map[idx[q]];
                    bj[c] = (J)m, bx[c] = (S)val[q];
                    c += m >= 0;
                }
            }
        kept:
            int zero = 0, bad = 0;
            for (i64 t = c0; t < c; ++t)
                zero |= bx[t] == 0, bad |= !(std::fabs(bx[t]) <= std::numeric_limits<S>::max());
            nonfinite |= bad;
            if (zero) {  // explicit zeros: rare
                i64 w = c0;
                for (i64 t = c0; t < c; ++t)
                    if (bx[t] != 0) bj[w] = bj[t], bx[w++] = bx[t];
                c = w;
            }
            X.beg[r] = at + c0, X.ptr[r + 1] = c - c0;
            s2 += (c - c0) * (c - c0);
        }
        B.size = c, B.oob = oob, B.nonfinite = nonfinite, B.unsorted = unsorted, B.s2 = s2;
        if (ring) place(b, sl, oob || nonfinite || unsorted ? 0 : c);
        else if (hook && hook->put && c && !oob && !nonfinite && !unsorted) hook->put(at, c);
    };
    if (ring) {  // a slot first, then the next block in order: the lowest block not done always has its slot (the
                 // pool's contiguous ranges, or a block claimed before its slot, let the later blocks hold them all)
        std::atomic<i64> claim{0};
        pool.run(pool.T, [&](i64) {
            for (;;) {
                char* sl = hook->slot();
                const i64 b = claim.fetch_add(1);
                if (b >= nb) return hook->sput(sl, 0, 0);  // the slot back
                body(b, sl);
            }
        });
    } else
        pool.run(nb, [&](i64 b) { body(b, nullptr); });
    bool unsorted = false;
    for (const Blk& B : blk) {
        if (B.oob) throw Invalid("X: column index out of range");
        if (B.nonfinite) throw Invalid("X has NaN or Inf");
        unsorted |= B.unsorted;
    }
    if (unsorted) return false;

    // the row lengths summed into ptr; the entries stay where they are
    std::vector<i64> off(nb + 1, 0);
    X.s2 = 0;
    for (i64 b = 0; b < nb; ++b) off[b + 1] = off[b] + blk[b].size, X.s2 += blk[b].s2;
    const i64 nnz = X.nnz = off[nb];
    pool.run(nb, [&](i64 b) {
        i64 run = off[b];
        for (i64 r = rb[b]; r < rb[b + 1]; ++r) X.ptr[r + 1] = run += X.ptr[r + 1];
    });
    tsel = now() - tk;
    if constexpr (sizeof(J) == 2)
        if (hook && hook->take(nnz)) {
            if (prof)
                std::fprintf(stderr, "  K1       select %.1f ms (nnz %lld of %lld), the rest on the GPU\n", 1e3 * tsel,
                             (long long)nnz, (long long)nnz_in);
            hook->idx = (const uint16_t*)sj.get(), hook->val = sx.get(), hook->val64 = sizeof(S) == 8;
            hook->lent = !sj.get_deleter().own;
            hook->runs.clear();
            for (i64 b = 0; b < nb; ++b)
                if (blk[b].size)
                    hook->runs.insert(hook->runs.end(), {ring ? off[b] : stg(rb[b]), off[b], blk[b].size});
            hook->hold[0].reset((char*)sj.release()), hook->hold[1].reset((char*)sx.release());
            hook->hold[0].get_deleter().own = hook->hold[1].get_deleter().own = !hook->lent;
            return true;
        }
    tk = now();

    // gene statistics: superblocks of rows (about nnz/64 entries each, at least 2^18), partials added in order
    const i64 nsb = std::clamp<i64>((nnz + (1 << 18) - 1) >> 18, 1, 64), G2 = 256;
    std::vector<i64> sr(nsb + 1);
    for (i64 b = 0; b <= nsb; ++b)
        sr[b] = std::lower_bound(X.ptr.get(), X.ptr.get() + n + 1, nnz * b / nsb) - X.ptr.get();
    sr[0] = 0, sr[nsb] = n;
    J* xi = sj.get();
    const i64 *xp = X.ptr.get(), *xb = X.beg.get();
    auto entries = [&](i64 b, auto f) {  // f(q) for the entries of superblock b, in order
        for (i64 r = sr[b]; r < sr[b + 1]; ++r)
            for (i64 q = xb[r], e = q + xp[r + 1] - xp[r]; q < e; ++q) f(q);
    };
    Arr<double> acc = alloc<double>(nsb * g);
    std::vector<double> m(g, 0.0), sd(g, 1.0), c0(g, 0.0);
    std::vector<char> full(g), big(g);
    auto genes = [&](auto f) {
        pool.run((g + G2 - 1) / G2, [&](i64 b) {
            for (i64 j = b * G2; j < std::min(g, b * G2 + G2); ++j) f(j);
        });
    };
    {
        Arr<double> lo = alloc<double>(nsb * g), hi = alloc<double>(nsb * g);
        Arr<i64> cnt = alloc<i64>(nsb * g);
        pool.run(nsb, [&](i64 b) {  // sums and counts
            double* a = acc.get() + b * g;
            i64* k = cnt.get() + b * g;
            std::fill(a, a + g, 0.0), std::fill(k, k + g, (i64)0);
            entries(b, [&](i64 q) { a[xi[q]] += (double)sx[q], ++k[xi[q]]; });
        });
        X.cnt = alloc<i64>(g);
        i64* nz = X.cnt.get();
        genes([&](i64 j) {
            double s = 0;
            i64 k = 0;
            for (i64 b = 0; b < nsb; ++b) s += acc[b * g + j], k += cnt[b * g + j];
            m[j] = s / n, nz[j] = k, full[j] = k == n;
        });
        // squared deviations; extremes of the genes with n nonzeros (constant or not), and of every gene for pcs
        // without scale (its too-large check below reads them)
        const bool all = mode == ep::PCS;
        pool.run(nsb, [&](i64 b) {
            double *a = acc.get() + b * g, *l = lo.get() + b * g, *h = hi.get() + b * g;
            std::fill(a, a + g, 0.0), std::fill(l, l + g, INFINITY), std::fill(h, h + g, -INFINITY);
            entries(b, [&](i64 q) {
                const int32_t j = xi[q];
                const double x = (double)sx[q], d = x - m[j];
                a[j] += d * d;
                if (all || full[j]) l[j] = std::min(l[j], x), h[j] = std::max(h[j], x);
            });
        });
        genes([&](i64 j) {
            double s = 0, l = INFINITY, h = -INFINITY;
            for (i64 b = 0; b < nsb; ++b)
                s += acc[b * g + j], l = std::min(l, lo[b * g + j]), h = std::max(h, hi[b * g + j]);
            s += (double)(n - nz[j]) * m[j] * m[j];
            // too large: the squares overflow fp64 (the scaled modes' sd became inf, Xh 0: zero PCs, review-r1 p1),
            // or pcs without scale holds a value its float32 scores cannot (the fp64 operator overflows from 1e77)
            big[j] = !(s <= std::numeric_limits<double>::max()) ||
                     (all && !(std::max(-l, h) <= std::numeric_limits<float>::max()));
            const bool constant = nz[j] == 0 || (full[j] && l == h);
            if (full[j] && l == h) m[j] = l;
            const double d = std::sqrt(s / (n - 1));
            // d == 0 only if the squares underflow: scanpy's std == 0 -> 1
            sd[j] = mode == ep::PCS || constant || !(d > 0) ? 1.0 : d;
            c0[j] = full[j] ? 0.0 : std::clamp(-m[j] / sd[j], -10.0, 10.0);
        });
    }
    if (std::find(big.begin(), big.end(), 1) != big.end())
        throw Invalid("X: values too large (pcs without scale: |x| > float32's max; otherwise squares > float64's)");

    tsta = now() - tk, tk = now();
    // the transform, and the column means of the stored values; the gene numbers become byte offsets. float64 input
    // to the f32 kernels: the values go to another array laid out like the staging area (only the pages written get
    // memory), and each superblock, once read, gives back the pages of its staged doubles (its rows' entries lie in
    // [beg of its first row, beg of the next superblock's), no other superblock's): the peak is 10 bytes per entry
    // (u16 offset + double), not 14. Only for a staging area of 64 MiB or more: glibc maps those afresh on every call
    // anyway, while a smaller one comes back from the heap with its pages and giving them back would make every call
    // fault them in again (scrublet_median, 23 MB of doubles: +6-20% on skx).
    const bool give_back = !std::is_same_v<S, T> && nnz_in * (i64)sizeof(S) >= (i64)64 << 20 && sx.get_deleter().own;
    Arr<T> out;
    if constexpr (!std::is_same_v<S, T>) out = alloc<T>(nnz_in, g == G);  // laid out as the staging area
    T* xv = std::is_same_v<S, T> ? (T*)sx.get() : out.get();
    pool.run(nsb, [&](i64 b) {
        double* a = acc.get() + b * g;
        std::fill(a, a + g, 0.0);
        auto h = [&](i64 j, double x) {
            return (T)(mode == ep::PCA ? std::clamp((x - m[j]) / sd[j], -10.0, 10.0) - c0[j]
                                       : (full[j] ? x - m[j] : x) / sd[j]);
        };
        entries(b, [&](i64 q) {
            const i64 j = xi[q];
            xv[q] = h(j, (double)sx[q]);
            a[j] += (double)xv[q];
            xi[q] = (J)(j * BW * (i64)sizeof(T) / (sizeof(J) == 2 ? 8 : 1));
        });
        if (give_back) {
            const uintptr_t pg = 4096, lo = (uintptr_t)(sx.get() + (sr[b] < n ? xb[sr[b]] : nnz_in)) + pg - 1,
                            hi = (uintptr_t)(sx.get() + (sr[b + 1] < n ? xb[sr[b + 1]] : nnz_in));
            if (lo / pg < hi / pg) madvise((void*)(lo / pg * pg), hi / pg * pg - lo / pg * pg, MADV_DONTNEED);
        }
    });
    X.mu = alloc<double>(g);
    genes([&](i64 j) {
        double s = 0;
        for (i64 b = 0; b < nsb; ++b) s += acc[b * g + j];
        X.mu[j] = s / n;
    });
    if (prof)
        std::fprintf(stderr, "  K1       select %.1f stats %.1f transform %.1f ms (nnz %lld of %lld)\n", 1e3 * tsel,
                     1e3 * tsta, 1e3 * (now() - tk), (long long)nnz, (long long)nnz_in);
    if constexpr (std::is_same_v<S, T>) X.val = std::move(sx);
    else X.val = std::move(out);
    if constexpr (sizeof(J) == 2) X.i16 = std::move(sj);
    else X.idx = std::move(sj);
    return true;
}

// prep for whichever index and value types the caller has
template <class T>
bool prep(const ep::In& in, int mode, Pool& pool, Csr<T>& X, Hook* hook = nullptr) {
    i64 g = 0;
    for (i64 j = 0; j < in.G; ++j) g += in.keep[j] != 0;
    auto w = [&](auto p, auto i, auto v) {
        using P = decltype(p);
        using I = decltype(i);
        using V = decltype(v);
        return use16(g, sizeof(T)) ? prep<T, P, I, V, uint16_t>(in, mode, pool, X, hook)
                                   : prep<T, P, I, V, int32_t>(in, mode, pool, X, hook);
    };
    auto v = [&](auto p, auto i) { return in.val64 ? w(p, i, double()) : w(p, i, float()); };
    if (in.ptr64) return in.idx64 ? v(int64_t(), int64_t()) : v(int64_t(), int32_t());
    return in.idx64 ? v(int32_t(), int64_t()) : v(int32_t(), int32_t());
}
}  // namespace kern
