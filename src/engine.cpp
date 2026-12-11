// The CPU engine (DESIGN v2 §4): K1 (kern::prep) -> choose() -> zeros | dense_small() (the operator materialised in
// fp64, dsyevd) | lanczos() (thick-restart block Lanczos on the implicit operator, K2 + K3) -> loadings -> sign rule
// -> scores (gene space: K2 on the loadings; cell space: the left singular vectors scaled).
// The same bits for any thread count (DESIGN v2 §1.4):
//  - Every parallel loop runs over fixed parts, a function of the shape only: the K2/K3 chunks (kern.hpp) and the
//    TILE-row tiles of the dense g-space work here. A sum over parts adds the parts' results in part order, in fp64.
//  - OpenBLAS runs single-threaded (dispatch.cpp pins it to 1 thread for the call): one call per tile, or on the
//    calling thread for the small serial steps (Cholesky, pivoted QR, the m x m eigenproblems).
//  - Every thread runs with the IEEE default MXCSR (dispatch.cpp for the caller's thread, pool.hpp for the workers).
//  - Nothing depends on the thread count or on a timing: the plan, the check schedule and every constant come from
//    the shape and the constants below.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "eca_pca.h"
#include "kern.hpp"
#include "pool.hpp"

namespace {
double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

using ep::blas;
using ep::i64;
using kern::alloc;
using kern::Arr;

constexpr int B = kern::BW;      // block width: fastest end to end, no less accurate than 32/64 (cpu.md §5.1)
constexpr double TAU = 1e-7;     // stop when max_{j<=k} ||F y_j|| / max(theta_j, rfloor theta_1) <= TAU (lanczos)
constexpr int A_MAX = 400;       // operator applications: 5.5 x the worst measured (72); then stop with a warning
// min(n, g) <= M_DENSE: the operator materialised. Measured (M1 step 6, Gold 5118 @2t, Lymph subsamples, k 30/50):
// dense 26-29 ms against Lanczos 27-43 at n = 256; Lanczos faster from n = 384 (31-45 against 48-57 ms), 2-4x at
// 512-768.
constexpr i64 M_DENSE = 256;
constexpr i64 TILE = 256;        // rows of a tile of the g-space dense work
constexpr uint64_t SEED = 12345;
// pca_gpu goes to the GPU from NNZ_GPU HVG nonzeros (DESIGN v2 §3.1). ECA_PCA_NNZ_GPU overrides it (calibration,
// tests). Calibrated on L40S + Gold 6426Y (job 54896849, warm, pca against pca_gpu, both from the HVG CSR): the GPU is
// faster from 2.9M (Lymph rows, k30, 2 threads), 1.4M or less (k50, 2 threads), 0.4M (pbmc68k rows, k30, 2 threads),
// 8.5M (Lymph k30, 4 threads; there 3M costs +25 ms at most) and 1.1M (pbmc68k k30, 4 threads). 3M sits between; it
// sends pbmc68k (4.7M nonzeros, a hard spectrum; 60,000 of its rows: 177 ms CPU against 97 ms GPU at 4 threads) to
// the GPU. One constant for every thread count.
constexpr i64 NNZ_GPU = 3000000;
i64 nnz_gpu() {
    const char* e = std::getenv("ECA_PCA_NNZ_GPU");
    return e ? (i64)std::strtod(e, nullptr) : NNZ_GPU;  // not strtoll: glibc 2.38's __isoc23_strtoll, manylinux_2_38
}
// The page-locked buffer K1 selects into for the GPU (its staging area; cudaHostAlloc: 70 ms for 286 MB on L40S, M2
// step 1), which then carries the scores back; kept for the next call and grown as needed up to PIN_MAX. A larger
// staging area stays in plain memory that the GPU engine registers for the copy (borrow-verdicts #10 (d): no more than
// ~1 GB stays page-locked). Calls are serialised (the binding's lock).
constexpr i64 PIN_MAX = (i64)1 << 30;
struct {
    void* p = nullptr;
    i64 bytes = 0;
} pinned;

uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
// Element c of the counter sequence the start block and every fresh column come from, in [-0.5, 0.5): the top 24
// bits, no libm (cpu/py/kry.py start_block).
double rnd(uint64_t c) { return (double)(splitmix(c + SEED * 0x100000001b3ull) >> 40) * 0x1.0p-24 - 0.5; }

// OpenBLAS's thread count is process-wide (scipy-openblas has no per-thread setting): dispatch.cpp pins it to 1 for
// the call, the Python lock keeps our own calls apart, but another thread may still change it (threadpoolctl), and
// multithreaded BLAS changes bits (DESIGN v2 T-3). Checked around every batch of BLAS calls: such a change fails the
// call instead of changing its result.
void blas1() {
    if (blas.get_threads() != 1)
        throw std::runtime_error("eca-pca: OpenBLAS's thread count was changed during the call (threadpoolctl in "
                                 "another thread?); no result");
}

// gemm_tiled: the dense work over the dim rows of the basis in fixed tiles of TILE rows, one single-threaded BLAS call
// per tile; a sum over rows adds the tiles' partials in tile order. Matrices are row-major dim x cols with a leading
// dimension (BLAS sees the column-major cols x dim); a block W is dim x B, contiguous.
struct Tiles {
    const i64 dim, nt;
    Pool& pool;
    std::vector<double> part;
    Tiles(i64 dim_, i64 cols, Pool& pool_)
        : dim(dim_), nt((dim_ + TILE - 1) / TILE), pool(pool_), part(nt * std::max<i64>(cols, B) * B) {}
    i64 lo(i64 t) const { return t * TILE; }
    i64 rows(i64 t) const { return std::min(dim, lo(t) + TILE) - lo(t); }
    template <class F>
    void each(F&& f) {  // f(t) for every tile, one single-threaded BLAS call each
        blas1();
        pool.run(nt, f);
        blas1();
    }
    void sum(i64 len, double* out) const {
        for (i64 e = 0; e < len; ++e) {
            double s = 0;
            for (i64 t = 0; t < nt; ++t) s += part[t * len + e];
            out[e] = s;
        }
    }
    // c (m x B, column-major) = A[:, :m]^T W
    void atw(const double* A, i64 lda, i64 m, const double* W, double* c) {
        i64 b = B;
        each([&](i64 t) {
            const i64 r = rows(t);
            const double one = 1, zero = 0;
            blas.dgemm("N", "T", &m, &b, &r, &one, A + lo(t) * lda, &lda, W + lo(t) * B, &b, &zero, &part[t * m * B],
                       &m, 1, 1);
        });
        sum(m * B, c);
    }
    // W -= A[:, :m] c
    void sub(const double* A, i64 lda, i64 m, const double* c, double* W) {
        i64 b = B;
        each([&](i64 t) {
            const i64 r = rows(t);
            const double one = 1, mone = -1;
            blas.dgemm("T", "N", &b, &r, &m, &mone, c, &m, A + lo(t) * lda, &lda, &one, W + lo(t) * B, &b, 1, 1);
        });
    }
    // O[:, :p] = A[:, :m] Y, Y m x p column-major
    void mul(const double* A, i64 lda, i64 m, const double* Y, i64 p, double* O, i64 ldo) {
        each([&](i64 t) {
            const i64 r = rows(t);
            const double one = 1, zero = 0;
            blas.dgemm("T", "N", &p, &r, &m, &one, Y, &m, A + lo(t) * lda, &lda, &zero, O + lo(t) * ldo, &ldo, 1, 1);
        });
    }
    // G (B x B, upper triangle) = W^T W
    void gram(const double* W, double* G) {
        i64 b = B;
        each([&](i64 t) {
            const i64 r = rows(t);
            const double one = 1, zero = 0;
            blas.dsyrk("U", "N", &b, &r, &one, W + lo(t) * B, &b, &zero, &part[t * B * B], &b, 1, 1);
        });
        sum(B * B, G);
    }
    // W <- W R^-1, R upper triangular
    void trsm(double* W, const double* R) {
        i64 b = B;
        each([&](i64 t) {
            const i64 r = rows(t);
            const double one = 1;
            blas.dtrsm("L", "U", "T", "N", &b, &r, &one, R, &b, W + lo(t) * B, &b, 1, 1, 1, 1);
        });
    }
};

// W -= Q Q^T W, twice (CGS2: the second pass restores orthogonality to working precision); c (m x B, column-major) =
// the coefficients of both passes. Both passes fp64: the f32 first pass (DESIGN v2 §4.2 K4) would leave its rounding
// of Q c (~6e-8 theta_1 per step) in the Lanczos relation, the size of the f32 operator's own rho floor.
void cgs2(Tiles& T, const double* Q, i64 ld, i64 m, double* W, double* c) {
    std::fill(c, c + m * B, 0.0);
    if (m == 0) return;
    std::vector<double> c2(m * B);
    for (int pass = 0; pass < 2; ++pass) {
        T.atw(Q, ld, m, W, c2.data());
        T.sub(Q, ld, m, c2.data(), W);
        for (i64 e = 0; e < m * B; ++e) c[e] += c2[e];
    }
}

// reorth: cgs2 for the Lanczos step's new block W = C Q[:, m-B:m], in two reads of Q instead of four (borrow-verdicts
// #1: irlba / CppIrlba subtract the known coupling first; the 0.717 test is Spectra's Arnoldi). First the coupling H
// already holds (hc: H's column block of the new block, rows < m - B: R^T of the last orth_block, F^T after a
// restart; zero above row lo), then the own block, then one full fp64 CGS pass, and a second only when some column
// kept less than 0.717 of its norm in the first (DGKS). The norms are serial sums on the calling thread: Tiles::gram
// ate a third of the gain. c as cgs2. Returns whether the second pass ran (never on T5's fp64 cases, measured).
bool reorth(Tiles& T, const double* Q, i64 ld, i64 m, const double* hc, double* W, double* c) {
    std::fill(c, c + m * B, 0.0);
    const i64 own = m - B;
    i64 lo = own;
    for (i64 i = 0; i < own && lo == own; ++i)
        for (int j = 0; j < B; ++j)
            if (hc[i * ld + j] != 0) {
                lo = i;
                break;
            }
    if (lo < own) {
        std::vector<double> ck((own - lo) * B);
        for (i64 i = lo; i < own; ++i)
            for (int j = 0; j < B; ++j) ck[(i - lo) + j * (own - lo)] = c[i + j * m] = hc[i * ld + j];
        T.sub(Q + lo, ld, own - lo, ck.data(), W);
    }
    std::vector<double> a(B * B), c1(m * B), n0(B), n1(B);
    auto norms = [&](std::vector<double>& s) {
        std::fill(s.begin(), s.end(), 0.0);
        for (i64 i = 0; i < T.dim; ++i)
            for (int j = 0; j < B; ++j) s[j] += W[i * B + j] * W[i * B + j];
    };
    T.atw(Q + own, ld, B, W, a.data());
    T.sub(Q + own, ld, B, a.data(), W);
    for (int j = 0; j < B; ++j)
        for (int i = 0; i < B; ++i) c[own + i + j * m] += a[i + j * B];
    norms(n0);
    for (int pass = 0;; ++pass) {
        T.atw(Q, ld, m, W, c1.data());
        T.sub(Q, ld, m, c1.data(), W);
        for (i64 e = 0; e < m * B; ++e) c[e] += c1[e];
        if (pass) return true;
        norms(n1);
        bool again = false;
        for (int j = 0; j < B; ++j) again |= n1[j] < 0.717 * 0.717 * n0[j];
        if (!again) return false;
    }
}

// orth_block: the next block (DESIGN v2 §2.6). W (dim x B), already CGS2'd against Q[:, :m], becomes orthonormal; R
// (B x B, column-major) is its coupling: W_in = W_out R. CholQR2, unless W is (nearly) rank deficient: Cholesky fails,
// its diagonal spans more than 1e6, or some column has no more than thr = eta theta_1 left (pure noise passes the
// first two tests: CholQR2 would blow it up to unit norm, review2-correctness §1.4). Then column-pivoted QR: columns
// with |R_ii| <= thr are exhausted, their row of R is 0, and a fresh column of the counter sequence (CGS2 against Q,
// then against the block) takes each one's place. Returns the number of exhausted columns. spent: a fresh column had
// nothing (1e-8 of itself) outside the basis, which then spans the space: its Ritz pairs are exact.
int orth_block(Tiles& T, const double* Q, i64 ld, i64 m, double* W, double* R, double thr, uint64_t& ctr,
               bool& spent) {
    const i64 dim = T.dim;
    std::vector<double> W0(W, W + dim * B), G(B * B), R1(B * B);
    std::fill(R, R + B * B, 0.0);
    for (int i = 0; i < B; ++i) R[i + i * B] = 1;
    bool ok = true;
    for (int pass = 0; pass < 2 && ok; ++pass) {
        T.gram(W, G.data());
        i64 b = B, info = 0;
        blas.dpotrf("U", &b, G.data(), &b, &info, 1);
        double lo = INFINITY, hi = 0;
        for (int i = 0; i < B; ++i) lo = std::min(lo, G[i + i * B]), hi = std::max(hi, G[i + i * B]);
        ok = info == 0 && lo >= 1e-6 * hi && (pass == 1 || lo > thr);
        if (!ok) break;
        for (int j = 0; j < B; ++j)
            for (int i = j + 1; i < B; ++i) G[i + j * B] = 0;  // dpotrf leaves the lower triangle as it was
        T.trsm(W, G.data());
        for (int j = 0; j < B; ++j)  // R <- G R, both upper triangular
            for (int i = 0; i <= j; ++i) {
                double s = 0;
                for (int l = i; l <= j; ++l) s += G[i + l * B] * R[l + j * B];
                R1[i + j * B] = s;
            }
        std::copy(R1.begin(), R1.end(), R);
    }
    if (ok) return 0;

    i64 n = dim, b = B, info = 0, lwork = 4096;
    std::vector<double> A(dim * B), tau(B), work(lwork), nrm(B, 0.0), cc(m * B);
    std::vector<i64> jpvt(B, 0);
    for (i64 i = 0; i < dim; ++i)
        for (int c = 0; c < B; ++c) A[i + c * dim] = W0[i * B + c];
    blas.dgeqp3(&n, &b, A.data(), &n, jpvt.data(), tau.data(), work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("dgeqp3 failed");
    int rank = 0;  // |R_ii| does not increase along the diagonal
    while (rank < B && std::fabs(A[rank + rank * dim]) > thr) ++rank;
    std::fill(R, R + B * B, 0.0);
    for (int j = 0; j < B; ++j)  // W P = Qw R, so W = Qw (R P^T)
        for (int i = 0; i <= j && i < rank; ++i) R[i + (jpvt[j] - 1) * B] = A[i + j * dim];
    blas.dorgqr(&n, &b, &b, A.data(), &n, tau.data(), work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("dorgqr failed");
    blas1();
    for (int c = 0; c < B; ++c)
        for (i64 i = 0; i < dim; ++i) {
            const double x = c < rank ? A[i + c * dim] : rnd(ctr++);
            W[i * B + c] = x, nrm[c] += x * x;
        }
    cgs2(T, Q, ld, m, W, cc.data());  // the fresh columns; the kept ones only lose rounding noise
    for (int c = 0; c < B; ++c) {
        for (int pass = 0; pass < 2; ++pass)
            for (int j = 0; j < c; ++j) {
                double d = 0;
                for (i64 i = 0; i < dim; ++i) d += W[i * B + j] * W[i * B + c];
                for (i64 i = 0; i < dim; ++i) W[i * B + c] -= d * W[i * B + j];
            }
        double s = 0;
        for (i64 i = 0; i < dim; ++i) s += W[i * B + c] * W[i * B + c];
        s = std::sqrt(s);
        if (c >= rank && s <= 1e-8 * std::sqrt(nrm[c])) spent = true;
        if (s > 0)
            for (i64 i = 0; i < dim; ++i) W[i * B + c] /= s;
    }
    return B - rank;
}

// The eigenpairs of the symmetric m x m S (column-major, overwritten by the eigenvectors), largest first: dsyevd on
// the calling thread.
void eig_desc(i64 m, double* S, double* th) {
    i64 lwork = 1 + 6 * m + 2 * m * m, liwork = 3 + 5 * m, info = 0;
    std::vector<double> work(lwork);
    std::vector<i64> iwork(liwork);
    blas1();
    blas.dsyevd("V", "U", &m, S, &m, th, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
    blas1();
    if (info != 0) throw std::runtime_error("dsyevd failed");
    std::reverse(th, th + m);
    for (i64 j = 0; j < m / 2; ++j) std::swap_ranges(S + j * m, S + j * m + m, S + (m - 1 - j) * m);
}

struct Eig {
    std::vector<double> theta;  // k, largest first (C's eigenvalues: the variances of the PCs)
    Arr<double> V;              // dim x k, row-major: the eigenvectors
    int A = 0, checks = 0, restarts = 0, dgks = 0;  // dgks: steps whose reorth took the second pass
    double r = 0;         // the residual estimate of the last check
    bool capped = false;  // stopped at A_MAX with r > TAU
    double t[5] = {};     // seconds in: the operator, reorth, orth_block, checks, restarts (ECA_PCA_PROFILE)
};

// The next check (DESIGN v2 §4.5): from the last two checks' residuals, the rate per application and the
// applications still needed to reach TAU, at least 1 and at most dmax ahead; dmax ahead while the residual does not
// fall, 2 after the first check.
int schedule(int A, const std::vector<std::pair<int, double>>& h, int dmax, double tau) {
    if (h.size() < 2) return A + std::min(dmax, 2);
    const auto [a1, r1] = h[h.size() - 2];
    const auto [a2, r2] = h.back();
    const double s = (std::log(r2) - std::log(r1)) / (a2 - a1);
    if (!(s < 0)) return A + dmax;
    return A + (int)std::clamp(std::floor((std::log(tau) - std::log(r2)) / s), 1.0, (double)dmax);
}

// Delta_max: checks at most sqrt(2 * 24 * t_eig / c_step) applications apart (DESIGN v2 §4.5), the cost model of
// §2.5 in version constants (skx, 1 thread): never timed, never the thread count.
int check_gap(i64 dim, i64 nnz, i64 m_max, i64 p) {
    static const double Ms[] = {64, 100, 150, 200, 256}, Ts[] = {0.78, 1.83, 3.87, 6.85, 11.22};  // dsyevd(m), ms
    const double m = std::clamp<double>((double)std::min<i64>(m_max, 200), 64, 256);
    int i = 0;
    while (i < 3 && m > Ms[i + 1]) ++i;
    const double f = std::log(m / Ms[i]) / std::log(Ms[i + 1] / Ms[i]);
    const double t_eig = std::exp(std::log(Ts[i]) + f * std::log(Ts[i + 1] / Ts[i]));
    // K2 + K3 at 2.42 ns/nnz; CGS2: 8 dim m B flops at 13 GFLOP/s, m the mean basis; CholQR2 0.54 ms
    const double c_step = 2.42e-6 * nnz + 8.0 * dim * 0.5 * (m_max + p) * B / 13e6 + 0.54;
    return std::max(1, (int)std::lround(std::sqrt(2 * 24 * t_eig / c_step)));
}

// lanczos: thick-restart block Lanczos (block Krylov-Schur; cpu/py/krytr.py) for the k largest eigenpairs of the
// symmetric PSD operator apply (dim x dim; apply(Q, ld, W): W (dim x B) = C Q[:, 0:B]).
//  - Start block from the counter sequence; every step: apply, reorth against the basis (the coefficients are H's new
//    column block), orth_block (its R couples the next block). A counts the applications.
//  - Checks at the restart points and as schedule() says (from A0 = ceil((k + 16) / B)): dsyevd of H_m; residual
//    estimates from the Lanczos relation C Q_m = Q_m H_m + Q_next R E^T: ||R y_j[last B rows]|| (see Stop). They do
//    not see the operator's own error (f32: rho has a floor near 1e-7, DESIGN v2 §4.5).
//  - Restart when the next block would pass m_max: keep the top p Ritz vectors, H = diag(theta_p) plus the coupling
//    R Y_p of the pending block, which comes next.
//  - Stop: residuals of the top k <= tau; the basis spans the space (spent); or A = A_MAX (capped). Pair j's residual
//    is relative to max(theta_j, rfloor theta_1): rfloor 1 on the f32 kernels (theta_1 throughout, DESIGN v2 §2.4:
//    their input is scaled, theta_k / theta_1 >= 0.02 measured); 1e-12, the fp64 zero rule, on pcs(scale=False)'s fp64,
//    where theta_k / theta_1 can be 1e-7 (one gene at 1e4 counts) and theta_1 alone passed after A = 3 with PCs 9-30
//    unconverged, then zeroed (review-r1).
//  - eta: exhausted-column threshold relative to theta_1 (f32 kernels 1e-8, DESIGN v2 §2.6; fp64 1e-13, not §2.6's
//    1e-10: with residuals against theta_j, a PC at theta_j ~ 1e-10 theta_1 is real, and 1e-10 dropped such directions
//    as exhausted and stopped with r = 0 and |cos| 0.002-0.99, review-r1's raw counts with one gene at 3e5; fp64 noise
//    stayed below 1e-13 on rank-deficient input on a 1e6 offset, fix-r1/probes/adv_rank.py); before the first check
//    theta_1 is estimated by the largest column norm of the first application.
//  - W0 (dim x B), if given, is the start block instead of the counter sequence (warm()).
template <class Apply>
Eig lanczos(Apply& apply, i64 dim, int k, i64 m_max, i64 p, double eta, double rfloor, int dmax, Pool& pool,
            double tau = TAU, const double* W0 = nullptr) {
    const i64 ld = m_max + B;
    Tiles T(dim, ld, pool);
    Arr<double> Q = alloc<double>(dim * ld), Q2 = alloc<double>(dim * ld), W = alloc<double>(dim * B);
    std::vector<double> H(ld * ld, 0.0), c(ld * B), R(B * B), S, th(ld), F(B * ld);
    std::vector<std::pair<int, double>> hist;
    auto put = [&](i64 col) {  // W -> Q[:, col:col+B]
        for (i64 i = 0; i < dim; ++i) std::memcpy(Q.get() + i * ld + col, W.get() + i * B, sizeof(double) * B);
    };
    uint64_t ctr = dim * B;  // the counters after the start block's
    bool spent = false;
    for (i64 e = 0; e < dim * B; ++e) W[e] = W0 ? W0[e] : rnd(e);
    orth_block(T, Q.get(), ld, 0, W.get(), R.data(), 0.0, ctr, spent);
    put(0);
    Eig out;
    double hat = 0;
    i64 m = 0;
    int next = (k + 16 + B - 1) / B;
    for (;;) {
        double t0 = secs(), t1;
        auto lap = [&](int i) { t1 = secs(), out.t[i] += t1 - t0, t0 = t1; };
        apply(Q.get() + m, ld, W.get());
        lap(0);
        if (++out.A == 1)
            for (int c0 = 0; c0 < B; ++c0) {
                double s = 0;
                for (i64 i = 0; i < dim; ++i) s += W[i * B + c0] * W[i * B + c0];
                hat = std::max(hat, std::sqrt(s));
            }
        m += B;
        out.dgks += reorth(T, Q.get(), ld, m, H.data() + m - B, W.get(), c.data());
        lap(1);
        for (i64 i = 0; i < m; ++i)
            for (int j = 0; j < B; ++j) H[i * ld + m - B + j] = H[(m - B + j) * ld + i] = c[i + j * m];
        const int gone = orth_block(T, Q.get(), ld, m, W.get(), R.data(), eta * hat, ctr, spent);
        put(m);
        lap(2);
        for (int i = 0; i < B; ++i)
            for (i64 j = 0; j < m; ++j) H[(m + i) * ld + j] = H[j * ld + m + i] = 0;
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < B; ++j) H[(m + i) * ld + m - B + j] = H[(m - B + j) * ld + m + i] = R[i + j * B];
        const bool restart = m + B > m_max;
        // gone == B: nothing of C Q left outside the basis, an invariant subspace: the check will stop
        if (!(restart || out.A >= next || out.A >= A_MAX || gone == B || spent)) continue;

        S.resize(m * m);
        for (i64 j = 0; j < m; ++j)
            for (i64 i = 0; i < m; ++i) S[i + j * m] = H[i * ld + j];
        eig_desc(m, S.data(), th.data());
        ++out.checks;
        double r = 0;  // theta_1 <= 0: C = 0, nothing to converge
        if (th[0] > 0) {
            hat = th[0];
            for (int j = 0; j < k; ++j) {
                double s = 0;
                for (int i = 0; i < B; ++i) {
                    double f = 0;
                    for (int l = 0; l < B; ++l) f += R[i + l * B] * S[m - B + l + j * m];
                    s += f * f;
                }
                r = std::max(r, std::sqrt(s) / std::max(th[j], rfloor * th[0]));
            }
        }
        hist.emplace_back(out.A, r);
        lap(3);
        if (r <= tau || spent || out.A >= A_MAX) {
            out.r = r, out.capped = r > tau && !spent;
            out.theta.assign(th.begin(), th.begin() + k);
            out.V = alloc<double>(dim * k);
            T.mul(Q.get(), ld, m, S.data(), k, out.V.get(), k);
            return out;
        }
        if (out.A >= next) next = schedule(out.A, hist, dmax, tau);
        if (restart) {
            T.mul(Q.get(), ld, m, S.data(), p, Q2.get(), ld);
            for (i64 i = 0; i < dim; ++i)
                std::memcpy(Q2.get() + i * ld + p, Q.get() + i * ld + m, sizeof(double) * B);
            std::swap(Q, Q2);
            for (i64 j = 0; j < p; ++j)  // F = R Y_p[last B rows]: the pending block's coupling to the kept vectors
                for (int i = 0; i < B; ++i) {
                    double f = 0;
                    for (int l = 0; l < B; ++l) f += R[i + l * B] * S[m - B + l + j * m];
                    F[i + j * B] = f;
                }
            std::fill(H.begin(), H.end(), 0.0);
            for (i64 j = 0; j < p; ++j) H[j * ld + j] = th[j];
            for (int i = 0; i < B; ++i)
                for (i64 j = 0; j < p; ++j) H[(p + i) * ld + j] = H[j * ld + p + i] = F[i + j * B];
            m = p, ++out.restarts;
            lap(4);
        }
    }
}

// dense_small: the operator materialised by ceil(dim / B) applications to unit blocks, symmetrised, dsyevd
// (DESIGN v2 §4.2 K5). In fp64: with the f32 kernels dsyevd solves their error exactly (rho to 3.8e-7, NaN on rank
// deficient input; review2-correctness #1, #2).
template <class Apply>
Eig dense_small(Apply& apply, i64 dim, int k) {
    std::vector<double> K(dim * dim), E(dim * B), W(dim * B), th(dim);
    for (i64 j0 = 0; j0 < dim; j0 += B) {
        std::fill(E.begin(), E.end(), 0.0);
        for (int c = 0; c < B && j0 + c < dim; ++c) E[(j0 + c) * B + c] = 1;
        apply(E.data(), B, W.data());
        for (int c = 0; c < B && j0 + c < dim; ++c)
            for (i64 i = 0; i < dim; ++i) K[i + (j0 + c) * dim] = W[i * B + c];
    }
    for (i64 j = 0; j < dim; ++j)
        for (i64 i = 0; i < j; ++i) K[i + j * dim] = K[j + i * dim] = 0.5 * (K[i + j * dim] + K[j + i * dim]);
    eig_desc(dim, K.data(), th.data());
    Eig e;
    e.A = (int)((dim + B - 1) / B);
    e.theta.assign(th.begin(), th.begin() + k);
    e.V = alloc<double>(dim * k);
    for (i64 i = 0; i < dim; ++i)
        for (int j = 0; j < k; ++j) e.V[i * k + j] = K[i + j * dim];
    return e;
}

// The operator, fp64 block in and out, through the kernels in T: gene space (op_gene) C = Xc^T Xc / (n - 1), dim g;
// cell space (op_cell) Xc Xc^T / (n - 1), dim n. Xc = Xh - 1 mu^T stays implicit (K2 subtracts mu^T V, K3 mu 1^T W).
template <class T>
struct Op {
    const kern::Csr<T>& X;
    Pool& pool;
    const bool cell;
    const kern::Chunks ch;
    Arr<T> V, Y, part;
    Arr<double> ps, Z;
    Op(const kern::Csr<T>& X_, bool cell_, Pool& pool_)
        : X(X_), pool(pool_), cell(cell_), ch(kern::make_chunks(X_.n, X_.g, X_.ptr.get(), B)),
          V(alloc<T>(X_.g * B)), Y(alloc<T>(X_.n * B)), part(alloc<T>(ch.count() * X_.g * B)),
          ps(alloc<double>(ch.count() * B)), Z(alloc<double>(X_.g * B)) {}
    void operator()(const double* Q, i64 ld, double* W) {
        const i64 n = X.n, g = X.g;
        const double s = 1.0 / (double)(n - 1);
        if (!cell) {
            for (i64 j = 0; j < g; ++j)
                for (int c = 0; c < B; ++c) V[j * B + c] = (T)Q[j * ld + c];
            kern::xv<T, B>(X, V.get(), Y.get(), pool);
            kern::xtw<T, B>(X, ch, Y.get(), part.get(), ps.get(), Z.get(), pool);
            for (i64 e = 0; e < g * B; ++e) W[e] = Z[e] * s;
        } else {
            for (i64 i = 0; i < n; ++i)
                for (int c = 0; c < B; ++c) Y[i * B + c] = (T)Q[i * ld + c];
            kern::xtw<T, B>(X, ch, Y.get(), part.get(), ps.get(), Z.get(), pool);
            for (i64 e = 0; e < g * B; ++e) V[e] = (T)Z[e];
            kern::xv<T, B>(X, V.get(), Y.get(), pool);
            for (i64 e = 0; e < n * B; ++e) W[e] = (double)Y[e] * s;
        }
    }
};

// Sign rule A (DESIGN v2 §1.3) on the loadings L (g x k, fp64): in each column the loading of largest magnitude
// positive, ties to the lower gene (sklearn >= 1.5, scanpy's svd_flip(u_based_decision=False)). Returns the sign each
// column was multiplied by.
std::vector<double> sign_rule(std::vector<double>& L, i64 g, int k) {
    std::vector<double> sg(k, 1.0);
    for (int j = 0; j < k; ++j) {
        i64 best = 0;
        for (i64 i = 1; i < g; ++i)
            if (std::fabs(L[i * k + j]) > std::fabs(L[best * k + j])) best = i;
        if (L[best * k + j] < 0) {
            sg[j] = -1;
            for (i64 i = 0; i < g; ++i) L[i * k + j] = -L[i * k + j];
        }
    }
    return sg;
}

// Scores (DESIGN v2 §4.6) into the caller's n x k float32. theta_j <= zero theta_1 (DESIGN v2 §2.6: below the
// kernels' resolution) gives a zero column.
//  - Gene space: the loadings L are the eigenvectors; S = Xc L by K2 in passes of B columns, L rounded to T.
//  - Cell space: the eigenvectors u_j are the left singular vectors, S = U sqrt((n - 1) theta); the loadings
//    Xc^T u_j (K3 in passes of B columns) only give the signs. Measured (M1 step 7, Lymph subsamples n 300-2000 x 2
//    seeds, k 30/50, against fp64): the re-projection S = Xc L, L = Xc^T u_j / sqrt((n - 1) theta_j), had rho
//    0.8-1.7e-7 and orth 1.1-2.0e-7; U sqrt((n - 1) theta) has rho 0.5-1.0e-7 and orth 1-3e-8, P 2.0-6.8e-7 against
//    1.7-5.0e-7. DESIGN's rule: the re-projection only if it lowers rho.
template <class T>
void scores(const kern::Csr<T>& X, const Eig& e, bool cell, double zero, int k, Pool& pool, float* out) {
    const i64 n = X.n, g = X.g, R = 256;
    std::vector<double> L(g * k, 0.0), th(k);
    for (int j = 0; j < k; ++j) th[j] = std::max(e.theta[j], 0.0);
    auto live = [&](int j) { return th[0] > 0 && th[j] > zero * th[0]; };
    auto rows = [&](auto f) {
        pool.run((n + R - 1) / R, [&](i64 a) {
            for (i64 i = a * R; i < std::min(n, a * R + R); ++i) f(i);
        });
    };
    Arr<T> Y = alloc<T>(n * B);
    if (!cell) {
        for (i64 i = 0; i < g; ++i)
            for (int j = 0; j < k; ++j) L[i * k + j] = live(j) ? e.V[i * k + j] : 0.0;
        sign_rule(L, g, k);
        Arr<T> V = alloc<T>(g * B);
        for (int j0 = 0; j0 < k; j0 += B) {
            for (i64 i = 0; i < g; ++i)
                for (int c = 0; c < B; ++c) V[i * B + c] = j0 + c < k ? (T)L[i * k + j0 + c] : (T)0;
            kern::xv<T, B>(X, V.get(), Y.get(), pool);
            rows([&](i64 i) {
                for (int c = 0; c < B && j0 + c < k; ++c) out[i * k + j0 + c] = (float)Y[i * B + c];
            });
        }
        return;
    }
    const kern::Chunks ch = kern::make_chunks(n, g, X.ptr.get(), B);
    Arr<T> part = alloc<T>(ch.count() * g * B);
    Arr<double> ps = alloc<double>(ch.count() * B), Z = alloc<double>(g * B);
    for (int j0 = 0; j0 < k; j0 += B) {
        for (i64 i = 0; i < n; ++i)
            for (int c = 0; c < B; ++c) Y[i * B + c] = j0 + c < k ? (T)e.V[i * k + j0 + c] : (T)0;
        kern::xtw<T, B>(X, ch, Y.get(), part.get(), ps.get(), Z.get(), pool);
        for (int c = 0; c < B && j0 + c < k; ++c)
            if (live(j0 + c))
                for (i64 i = 0; i < g; ++i) L[i * k + j0 + c] = Z[i * B + c];
    }
    const std::vector<double> sg = sign_rule(L, g, k);
    std::vector<double> s(k, 0.0);
    for (int j = 0; j < k; ++j)
        if (live(j)) s[j] = sg[j] * std::sqrt((double)(n - 1) * th[j]);
    rows([&](i64 i) {
        for (int j = 0; j < k; ++j) out[i * k + j] = (float)(e.V[i * k + j] * s[j]);
    });
}

// choose_algorithm (DESIGN v2 §3.1) without the GPU: the shape and version constants, never the thread count. The
// iteration runs in the smaller space; Lanczos needs room for k + B vectors, else (small dim, or k near dim) the
// operator is materialised. m_max leaves room for the block after the last: when B does not divide dim, a basis of
// dim - dim % B vectors left no room for a whole block, orth_block filled it with fresh columns and stopped as if the
// space were spent, with the Ritz pairs of a basis 1-15 short of it (test_edge, n 300, k 100: rho 2.2e-4). DESIGN's
// m_max = min(max(4k, 180), dim - dim % B) is kept when B divides dim (a full basis: exact Ritz pairs).
struct Plan {
    bool cell, dense;
    i64 dim, m_max, p;
};
Plan choose(i64 n, i64 g, int k) {
    Plan P;
    P.cell = n < g, P.dim = std::min(n, g);
    P.m_max = std::min<i64>(std::max(4 * k, 180), P.dim % B ? P.dim - P.dim % B - B : P.dim);
    P.p = std::min<i64>(k + 32, P.m_max - B);
    P.dense = P.dim <= M_DENSE || P.p < k;
    return P;
}

// warm: the start block of a gene-space solve on n >= N_WARM rows (DESIGN v2 §8 M3). The rows whose hashed number is
// 0 mod WARM_DIV (the shape only: no data, no thread count) are copied out; the same operator on them (the same mu)
// is solved to WARM_TAU for k Ritz vectors; the start block is their span mixed by counter coefficients. The full
// solve still stops at TAU: the warm start only changes where it starts. Measured (Gold 5118 @4t, 981,560 rows):
// k30 A 13 -> 11, k50 19 -> 16-17, 5-9% of the call; WARM_DIV 16 and 32, WARM_TAU 1e-3 and 1e-2, k and k + 16
// vectors all within a few % of each other: the subsample's error near the k-th eigenvalue (sampling noise / gap)
// keeps the full solve from starting much closer than that, whatever the subsample's own tolerance. Null if the
// subsample's plan is not a gene-space Lanczos.
constexpr i64 N_WARM = 250000, WARM_DIV = 16;
constexpr double WARM_TAU = 1e-3;
template <class T>
Arr<double> warm(const kern::Csr<T>& X, int k, Pool& pool, bool prof) {
    const double t0 = secs();
    std::vector<i64> r;
    for (i64 i = 0; i < X.n; ++i)
        if (splitmix(i + SEED) % WARM_DIV == 0) r.push_back(i);
    const kern::Csr<T> S = kern::rows(X, r, pool);
    const Plan P = choose(S.n, S.g, k);
    if (P.dense || P.cell) return nullptr;
    Op<T> op(S, false, pool);
    const Eig e = lanczos(op, S.g, k, P.m_max, P.p, 1e-8, 1.0, check_gap(S.g, S.nnz, P.m_max, P.p), pool, WARM_TAU);
    Arr<double> W0 = alloc<double>(S.g * B);
    for (i64 i = 0; i < S.g; ++i)
        for (int c = 0; c < B; ++c) {
            double s = 0;
            for (int j = 0; j < k; ++j) s += e.V[i * k + j] * rnd((1ull << 40) + j * B + c);
            W0[i * B + c] = s;
        }
    if (prof)
        std::fprintf(stderr, "  warm: %lld of %lld rows: A %d checks %d restarts %d r %.2e | %.1f ms\n",
                     (long long)S.n, (long long)X.n, e.A, e.checks, e.restarts, e.r, 1e3 * (secs() - t0));
    return W0;
}

// gpu: pca_gpu, and a shape the GPU engine takes. Then the GPU runs it if K1 finds nnz >= NNZ_GPU and a device with
// room for it (its total memory, and what is free now: a cupy / RMM pool of this process may hold most of it). K1
// then only selects (into the page-locked buffer when the input fits it) and the GPU engine does the rest: the gene
// statistics, Xh, the solve, the scores; its result is the call's (an error is the call's). If the device memory is
// gone by the time the GPU engine allocates it (before any work there), the call runs again on the CPU.
template <class T>
int solve(const ep::In& in, int k, int mode, const Plan& P, bool gpu, Pool& pool, float* out, char* err, int errlen) {
    const bool prof = std::getenv("ECA_PCA_PROFILE");
    double t0 = secs();
    auto mark = [&](const char* what) {
        if (prof) std::fprintf(stderr, "  %-8s %9.3f ms\n", what, 1e3 * (secs() - t0));
        t0 = secs();
    };
    kern::Csr<T> X;
    const ep::Gpu* G = nullptr;
    char busy[256] = "";
    kern::Hook hook;
    // why the GPU cannot take g genes and nnz entries, or null
    auto why = [&](i64 g, i64 nnz, bool val64) -> const char* {
        const ep::Gpu* D = nnz > 0 && nnz >= nnz_gpu() ? &ep::gpu() : nullptr;
        const i64 bytes = D && D->pca ? D->bytes(in.n, g, nnz, k, val64) : 0;
        return !D                                   ? "nnz < NNZ_GPU"
               : !D->pca                            ? D->why
               : bytes > 0.8 * D->mem               ? "not enough device memory"
               : D->ready(bytes, busy, sizeof busy) ? busy  // another process holds it, or its memory is taken
                                                    : nullptr;
    };
    // the call's device side when K1's blocks go there as they are done (epg_open .. epg_close)
    struct Job {
        const ep::Gpu* G = nullptr;
        void* h = nullptr;
        ~Job() {
            if (h) G->close(h);
        }
    } job;
    struct {  // the ring's free slots, oldest first: the one taken is the one whose copy most likely ended
        std::mutex m;  // no condition_variable: its wait is GLIBCXX_3.4.30, past manylinux_2_34
        std::deque<int> q;
    } fifo;
    const i64 gk = std::count_if(in.keep, in.keep + in.G, [](uint8_t x) { return x != 0; });  // genes kept
    const bool all = gk == in.G;
    hook.stage = [&](i64 nnz_in, i64 bytes, int esz, i64 maxblk) -> void* {  // nnz <= nnz_in: below NNZ_GPU the GPU cannot take it
        if (nnz_in < nnz_gpu()) return nullptr;
        const ep::Gpu& D = ep::gpu();
        if (D.pca && D.open && D.put_slot && !why(gk, nnz_in, esz == 8)) {
            // Each K1 block selects into a page-locked slot that goes to the device at its compact offset while K1
            // selects the rest, so there is no staging area (tiled8, 1.7 GB: K1 216 ms into fresh memory,
            // registering it 54, the copy 70, all after K1); the device has room for every input entry. With a gene
            // mask too since round 10 (before, K1 wrote a staging area laid out like the input, the selection was
            // copied into page-locked memory and then to the device). For every size since 0.1.8: warm as fast as
            // the lent staging area (L40S round8 r2, Lymph k50 56.0 / 56.1 ms median, same bits), and a process's
            // first call pins a few slots, not the whole area (Lymph: 214 MB, 60-118 ms; its GPU side 296 -> 229 ms)
            const i64 vo = (2 * maxblk + 4095) / 4096 * 4096, sb = (vo + esz * maxblk + 4095) / 4096 * 4096;
            const int ns = (int)std::min<i64>(2 * pool.T, PIN_MAX / sb);
            const i64 need = std::max<i64>(ns * sb, 4 * in.n * k);  // the scores come back through it too
            if (ns < 1) return nullptr;
            if (pinned.bytes < std::min(PIN_MAX, need)) {  // round 10: the scores too (grown only for the slots, a
                // later call's larger scores came back unbuffered: p700k after fullX4, 134 -> 151 ms on H100)
                D.host_free(pinned.p);
                const i64 b = std::min(PIN_MAX, std::max(need, 2 * pinned.bytes));
                pinned.bytes = (pinned.p = D.host_alloc(b)) ? b : 0;
            }
            if (pinned.bytes < ns * sb) return nullptr;
            int rc = 0;
            job.G = &D, job.h = D.open(in.n, gk, nnz_in, k, esz == 8, &rc, busy, sizeof busy);
            if (!job.h) return nullptr;
            for (int s = 0; s < ns; ++s) fifo.q.push_back(s);
            char* base = (char*)pinned.p;
            hook.vo = vo;
            hook.slot = [&fifo, &D, h = job.h, base, sb]() -> char* {
                int s = -1;
                while (s < 0) {  // empty only with more threads than slots (ns < T)
                    {
                        std::lock_guard<std::mutex> l(fifo.m);
                        if (!fifo.q.empty()) s = fifo.q.front(), fifo.q.pop_front();
                    }
                    if (s < 0) std::this_thread::yield();
                }
                D.slot_wait(h, s);  // its last copy done
                return base + s * sb;
            };
            hook.sput = [&fifo, &D, h = job.h, base, sb, vo, esz](char* p, i64 at, i64 len) {
                const int s = (int)((p - base) / sb);
                if (len) D.put_slot(h, at, (const uint16_t*)p, p + vo, len, s);
                std::lock_guard<std::mutex> l(fifo.m);
                fifo.q.push_back(s);
            };
            return nullptr;
        }
        if (bytes > PIN_MAX || !D.pca) return nullptr;
        if (pinned.bytes < bytes) {
            D.host_free(pinned.p);
            const i64 b = std::min(PIN_MAX, std::max(bytes, 2 * pinned.bytes));
            pinned.bytes = (pinned.p = D.host_alloc(b)) ? b : 0;
        }
        char* lent = pinned.bytes >= bytes ? (char*)pinned.p : nullptr;
        // every gene kept: nnz is nnz_in less explicit zeros, so the device takes room for nnz_in now and copies each
        // block while K1 selects the rest (L40S Lymph: the 8.8 ms copy under K1's 14 ms)
        if (lent && D.open && all && !why(in.G, nnz_in, esz == 8)) {
            int rc = 0;
            job.G = &D, job.h = D.open(in.n, in.G, nnz_in, k, esz == 8, &rc, busy, sizeof busy);
            if (job.h) {
                char* pv = lent + (2 * nnz_in + 4095) / 4096 * 4096;  // K1's layout: u16 gene numbers, then the values
                hook.put = [&D, h = job.h, lent, pv, esz](i64 at, i64 len) {
                    D.put(h, at, (const uint16_t*)lent + at, pv + at * esz, len);
                };
            }
        }
        return lent;
    };
    hook.take = [&](i64 nnz) {
        const char* w = job.h ? nullptr : why(X.g, nnz, in.val64);
        if (prof)
            std::fprintf(stderr, "  route    %s (nnz %lld%s)\n", w ? w : "gpu", (long long)nnz,
                         job.h ? ", copied during K1" : "");
        if (!w) G = &ep::gpu();
        return !w;
    };
    if (!kern::prep(in, mode, pool, X, gpu ? &hook : nullptr)) return ep::NONCANONICAL;
    mark("prep");
    if (G) {
        // A staging area too big to lend (nnz_in over PIN_MAX, e.g. all genes + an HVG mask) but a selection that fits:
        // its runs are copied into the page-locked buffer. Registering them per call instead cost 115 ms (Lymph all
        // genes: 300M entries in, 35.6M selected; 2080 Ti job 54949024), the copy about a fifth of that.
        const i64 esz = hook.val64 ? 8 : 4, nr = (i64)hook.runs.size() / 3;
        const i64 sel = hook.runs.empty() ? 0 : hook.runs[3 * nr - 2] + hook.runs[3 * nr - 1];  // compact entries
        const i64 jb = (2 * sel + 4095) / 4096 * 4096;
        if (!hook.slot && !hook.lent && jb + esz * sel <= PIN_MAX) {
            if (pinned.bytes < jb + esz * sel) {
                G->host_free(pinned.p);
                const i64 b = std::min(PIN_MAX, std::max(jb + esz * sel, 2 * pinned.bytes));
                pinned.bytes = (pinned.p = G->host_alloc(b)) ? b : 0;
            }
            if (pinned.bytes >= jb + esz * sel) {
                char *pi = (char*)pinned.p, *pv = pi + jb;
                const char *si = (const char*)hook.idx, *sv = (const char*)hook.val;
                pool.run(nr, [&](i64 q) {
                    const i64 s = hook.runs[3 * q], d = hook.runs[3 * q + 1], e = hook.runs[3 * q + 2];
                    std::memcpy(pi + 2 * d, si + 2 * s, 2 * e);
                    std::memcpy(pv + esz * d, sv + esz * s, esz * e);
                });
                for (i64 q = 0; q < nr; ++q) hook.runs[3 * q] = hook.runs[3 * q + 1];
                hook.idx = (const uint16_t*)pi, hook.val = pv, hook.lent = true;
            }
        }
        // the scores come back through the page-locked buffer when it holds them (the staging area is spent by then)
        // and are copied out here: registering the caller's array cost 8-14 ms for Lymph's (M2 job 54896847)
        const i64 ob = 4 * X.n * k;
        float* obuf = pinned.bytes >= ob ? (float*)pinned.p : nullptr;
        // out's pages faulted in by a thread of its own while the GPU works, when out is past glibc's largest mmap
        // threshold (32 MB): a fresh mapping each call, its pages not there yet (round 10, p700k k50's 140 MB: copied
        // out in 14.5 ms, 4.4 into pages already there; H100 152 -> 141 ms, L40S 171 -> 165; Lymph k50's 24.5 MB,
        // reused by malloc, its copy 0.7-0.9 ms either way, and touching it cost L40S 2 ms). Its values are written
        // after the run.
        struct Join {
            std::thread t;
            ~Join() {
                if (t.joinable()) t.join();
            }
        } touch;
        // Past 32 MB the GPU engine also hands the scores over in row chunks as it projects and copies the rest
        // (epg_on_rows), each copied out here by the pool (round 10)
        struct Rows {
            float *out, *obuf;
            i64 n, k;
            Pool* pool;
            Join* touch;
            bool used;
            static void f(void* c, int64_t r0, int64_t r1) {
                Rows& w = *(Rows*)c;
                if (w.touch->t.joinable()) w.touch->t.join();  // its zeros written before the values
                const i64 R = 4096;
                w.pool->run((r1 - r0 + R - 1) / R, [&](i64 a) {
                    const i64 lo = (r0 + a * R) * w.k, hi = std::min<i64>(r1, r0 + a * R + R) * w.k;
                    std::memcpy(w.out + lo, w.obuf + lo, sizeof(float) * (hi - lo));
                });
                w.used = true;
            }
        } rows{out, obuf, X.n, k, &pool, &touch, false};
        struct Unset {  // the hook is per call
            const ep::Gpu* G;
            ~Unset() {
                if (G) G->on_rows(nullptr, nullptr);
            }
        } unset{nullptr};
        auto start = [&] {  // just before the run
            if (obuf && 4 * X.n * k > (32 << 20)) {
                try {
                    touch.t = std::thread([out, n = X.n * k] {
                        for (i64 i = 0; i < n; i += 1024) ((volatile float*)out)[i] = 0;
                    });
                } catch (const std::system_error&) {  // no thread: the copy faults them in
                }
                if (G->on_rows) G->on_rows(&Rows::f, &rows), unset.G = G;
            }
        };
        int rc;
        if (job.h) {  // the blocks are on the device at their staging offsets: again those whose compact offset differs
            std::vector<i64> re;
            for (size_t q = 0; q < hook.runs.size(); q += 3)
                if (hook.runs[q] != hook.runs[q + 1]) re.insert(re.end(), hook.runs.begin() + q, hook.runs.begin() + q + 3);
            start();
            rc = G->run(job.h, X.ptr.get(), (i64)re.size() / 3, re.data(), hook.idx, hook.val, obuf ? obuf : out,
                        obuf != nullptr, err, errlen);
            G->close(job.h), job.h = nullptr;
        } else {
            start();
            rc = G->pca(X.n, X.g, X.ptr.get(), (i64)hook.runs.size() / 3, hook.runs.data(), hook.idx, hook.val,
                        hook.val64, hook.lent, k, obuf ? obuf : out, obuf != nullptr, err, errlen);
        }
        if (rc == 0) blas1();  // the GPU engine's small eigenproblems and Choleskys ran in OpenBLAS (epg_lapack)
        if (touch.t.joinable()) touch.t.join();
        if (obuf) mark("gpu");  // the run; "out": the copy out of the page-locked buffer
        if (unset.G) G->on_rows(nullptr, nullptr), unset.G = nullptr;
        if (rc == 0 && obuf && !rows.used) {
            const i64 R = 4096;
            pool.run((X.n + R - 1) / R, [&](i64 a) {
                const i64 lo = a * R * k, hi = std::min(X.n, a * R + R) * k;
                std::memcpy(out + lo, obuf + lo, sizeof(float) * (hi - lo));
            });
        }
        mark(obuf ? "out" : "gpu");
        if (rc == 2) {  // the device memory went elsewhere after the check; nothing ran on the GPU, the CPU writes out
            if (prof) std::fprintf(stderr, "  route    %s: again on the CPU\n", err);
            X = {}, hook = {};
            return solve<T>(in, k, mode, P, false, pool, out, err, errlen);
        }
        return rc == 3 ? ep::VALUE : rc ? ep::RUNTIME : ep::OK;
    }
    if (X.nnz == 0) {  // no HVG count in any cell: no direction to report
        std::fill(out, out + X.n * k, 0.0f);
        return ep::OK;
    }
    constexpr bool f32 = sizeof(T) == 4;
    Arr<double> W0;
    // f32 kernels only: pcs(scale=False)'s fp64 route (residuals against theta_j down to 1e-12 theta_1) was not
    // measured with a warm start and keeps 0.1.1's cold one
    if (f32 && !P.dense && !P.cell && X.n >= N_WARM) W0 = warm(X, k, pool, prof);
    Op<T> op(X, P.cell, pool);
    Eig e = P.dense ? dense_small(op, P.dim, k)
                    : lanczos(op, P.dim, k, P.m_max, P.p, f32 ? 1e-8 : 1e-13, f32 ? 1.0 : 1e-12,
                              check_gap(P.dim, X.nnz, P.m_max, P.p), pool, TAU, W0.get());
    mark("solve");
    scores(X, e, P.cell, f32 ? 1e-6 : 1e-12, k, pool, out);
    mark("scores");
    if (prof)
        std::fprintf(stderr,
                     "  %s %s dim %lld k %d: A %d checks %d restarts %d r %.2e theta1 %.6e | ms: op %.1f reorth %.1f "
                     "orth %.1f checks %.1f restarts %.1f | dgks %d\n",
                     P.dense ? "dense" : "lanczos", P.cell ? "cell" : "gene", (long long)P.dim, k, e.A, e.checks,
                     e.restarts, e.r, e.theta[0], 1e3 * e.t[0], 1e3 * e.t[1], 1e3 * e.t[2], 1e3 * e.t[3],
                     1e3 * e.t[4], e.dgks);
    if (e.capped) {
        std::snprintf(err, errlen, "eca-pca: stopped after %d operator applications with residual %.2e (> %.0e)",
                      e.A, e.r, TAU);
        return ep::WARN;
    }
    return ep::OK;
}
}  // namespace

int ep::run(const ep::In& in, int k, int mode, int threads, float* out, char* err, int errlen) try {
    i64 g = 0;
    for (i64 j = 0; j < in.G; ++j) g += in.keep[j] != 0;
    if (k < 1 || k > std::min(in.n - 1, g)) {
        std::snprintf(err, errlen, "n_comps=%d needs 1 <= n_comps <= min(cells - 1, genes)", k);
        return ep::VALUE;
    }
    const Plan P = choose(in.n, g, k);
    // pca_gpu may go to the GPU when the CPU plan is Lanczos (f32 K1, the values the GPU takes; a dense plan, min(n, g)
    // <= 256, is cheap on the CPU) and the engine takes the shape: the shape decides, never the thread count
    const bool gpu = mode == ep::PCA_GPU && !P.dense && 2 * (k + EPG_EXTRA) <= g && g <= EPG_G_MAX;
    if (in.dev) {  // X in device memory: the GPU engine selects there (the same route and entries), else the CPU
        const ep::Gpu* D = gpu ? &ep::gpu() : nullptr;
        int rc = 5;
        if (D && D->pca && D->pca_dev)
            rc = D->pca_dev(in.n, in.G, in.nnz, in.ptr, in.ptr64, in.idx, in.idx64, in.val, in.val64, in.keep, k,
                            nnz_gpu(), (i64)(0.8 * D->mem), in.alloc, in.actx, out, err, errlen);
        else
            std::snprintf(err, errlen, "%s", !gpu ? "shape" : D && D->why ? D->why : "no epg_pca_dev");
        if (std::getenv("ECA_PCA_PROFILE"))
            std::fprintf(stderr, "  route    %s (device input)\n", rc == 2 || rc == 5 ? err : "gpu");
        if (rc == 0) blas1();  // as on the host route: the small eigenproblems ran in OpenBLAS
        return rc == 0 ? ep::OK : rc == 2 || rc == 5 ? ep::CPU : rc == 3 ? ep::VALUE : rc == 4 ? ep::NONCANONICAL
                                                                                             : ep::RUNTIME;
    }
    Pool pool(threads);
    if (mode == ep::PCA_GPU) mode = ep::PCA;
    // pca and pcs(scale=True): the f32 kernels for Lanczos, fp64 to materialise the operator (DESIGN v2 §4.2). pcs
    // without scale: fp64 throughout, its spectrum is the input's (review-r1: one gene at 1e4 counts puts theta_9-30
    // below the f32 zero rule, 1e-6 theta_1; fp64 kernels, residual against theta_1, still gave |cos| 0.01-0.95).
    return P.dense || mode == ep::PCS ? solve<double>(in, k, mode, P, false, pool, out, err, errlen)
                                      : solve<float>(in, k, mode, P, gpu, pool, out, err, errlen);
} catch (const kern::Invalid& e) {
    std::snprintf(err, errlen, "%s", e.what());
    return ep::VALUE;
} catch (const std::bad_alloc&) {
    std::snprintf(err, errlen, "out of memory");
    return ep::RUNTIME;
} catch (const std::exception& e) {
    std::snprintf(err, errlen, "%s", e.what());
    return ep::RUNTIME;
}
