"""The solver of src/engine.cpp (DESIGN v2 §8 steps 4-5): lanczos() with gemm_tiled CGS2 and orth_block on dense
symmetric C of known spectrum. The basis stays orthonormal to 1e-12; rank 40/60/100/120 (k = 30/50; rank 40 < k = 50)
gives no NaN and the exact eigenvalues, zeros past the rank, once the basis holds the range (exhausted columns
replaced, DESIGN v2 §2.6); a flat spectrum with m_max = dim stops on basis exhaustion with the exact eigenvalues; the
same bits on 1/2/4/8 threads. eca_pca.pca on every route against the fp64 SVD, signs included, also with several K3
chunks. Needs build/libhooks.so (tools/build-dev.sh)."""

import ctypes
import hashlib
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _lib():
    L = ctypes.CDLL(os.path.join(ROOT, "build", "libhooks.so"))
    L.ep_init.restype = ctypes.c_char_p
    assert L.ep_init() is None
    P, I, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    L.t_lanczos.argtypes = [I64, P, I, I64, I, P, P, P, P, ctypes.c_char_p, I]
    return L


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _solve(L, C, k, threads=1, nnz_model=10**6):
    dim = C.shape[0]
    C = np.ascontiguousarray(C)
    th, V, info, res = (
        np.empty(k),
        np.empty((dim, k)),
        np.empty(4, np.int64),
        np.empty(1),
    )
    err = ctypes.create_string_buffer(256)
    assert (
        L.t_lanczos(
            dim,
            _p(C),
            k,
            nnz_model,
            threads,
            _p(th),
            _p(V),
            _p(info),
            _p(res),
            err,
            256,
        )
        == 0
    ), err.value
    return th, V, info, float(res[0])


def _sym(lam, seed):
    """U diag(lam) U^T with U orthogonal from a seeded generator (numpy QR: the input only, any bits will do)"""
    U, _ = np.linalg.qr(
        np.random.default_rng(seed).standard_normal((lam.size, lam.size))
    )
    return (U * lam) @ U.T


def _orth(V):
    return float(np.abs(V.T @ V - np.eye(V.shape[1])).max())


def test_full_rank_converges_orthonormal():
    L = _lib()
    dim = 600
    lam = 100.0 * 0.97 ** np.arange(
        dim
    )  # a decaying spectrum: Lanczos converges before the space is spent
    C = _sym(lam, 0)
    for k in (10, 30, 50):
        th, V, info, res = _solve(L, C, k)
        e_th = float(np.abs(th - lam[:k]).max() / lam[0])
        print(
            f"    dim {dim} k {k}: A {info[0]} checks {info[1]} restarts {info[2]} res {res:.1e} "
            f"theta err {e_th:.1e} |V^T V - I| {_orth(V):.1e}"
        )
        assert not info[3] and res <= 1e-7 and e_th <= 1e-12 and _orth(V) <= 1e-12, (
            k,
            info,
            res,
            e_th,
        )


def test_rank_deficient_exact():
    L = _lib()
    dim = 300
    for rank in (40, 60, 100, 120):
        lam = np.zeros(dim)
        lam[:rank] = 10.0 * 0.98 ** np.arange(rank)
        C = _sym(lam, rank)
        for k in (30, 50):
            th, V, info, res = _solve(L, C, k)
            e_th = float(np.abs(th - lam[:k]).max() / lam[0])
            print(
                f"    rank {rank} k {k}: A {info[0]} checks {info[1]} restarts {info[2]} res {res:.1e} "
                f"theta err {e_th:.1e} |V^T V - I| {_orth(V):.1e}"
            )
            assert np.isfinite(th).all() and np.isfinite(V).all(), (rank, k)
            assert e_th <= 1e-12 and _orth(V) <= 1e-12 and not info[3], (
                rank,
                k,
                e_th,
                info,
            )
            # the range (rank vectors) fits in ceil(rank / 16) + 1 applications; a check stops the next one
            assert info[0] <= -(-rank // 16) + 3, (rank, k, info)


def test_basis_exhaustion_flat_spectrum():
    L = _lib()
    dim, k = (
        192,
        50,
    )  # m_max = min(4k, dim) = dim: the basis fills the space after 12 applications
    lam = 1.0 + np.random.default_rng(3).random(dim)
    C = _sym(lam, 4)
    th, V, info, res = _solve(L, C, k)
    lam = np.sort(lam)[::-1]
    e_th = float(np.abs(th - lam[:k]).max() / lam[0])
    print(
        f"    flat dim {dim} k {k}: A {info[0]} restarts {info[2]} theta err {e_th:.1e} |V^T V - I| {_orth(V):.1e}"
    )
    assert info[0] == 12 and info[2] == 0 and e_th <= 1e-12 and _orth(V) <= 1e-12, (
        info,
        e_th,
    )


def test_threads_same_bits():
    L = _lib()
    dim = 1000  # 4 tiles of 256 rows
    C = _sym(50.0 * 0.95 ** np.arange(dim), 5)
    for k in (30, 50):
        h = {
            hashlib.sha256(
                np.concatenate([a.ravel() for a in _solve(L, C, k, T)[:2]]).tobytes()
            ).hexdigest()
            for T in (1, 2, 4, 8)
        }
        assert len(h) == 1, (k, "bits differ across 1/2/4/8 threads")


def _lognorm_counts(n, g, seed):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, 6, n)
    rate = rng.gamma(0.4, 1.0, (6, g)) * 3
    C = rng.poisson(rate[groups]).astype(np.float64)
    C = C / np.maximum(C.sum(1, keepdims=True), 1) * 1e4
    return np.log1p(C)


def _scaled(X):
    """scanpy's scale(max_value=10) in fp64, dense"""
    m = X.mean(0)
    sd = X.std(0, ddof=1)
    sd[sd == 0] = 1
    return np.clip((X - m) / sd, -10, 10)


def _procrustes(S, R):
    u, _, vt = np.linalg.svd(S.T @ R)
    return float(np.linalg.norm(S @ (u @ vt) - R) / np.linalg.norm(R))


def _rule_a(S, Z):
    """Sign rule A (DESIGN v2 §1.3) on the output's own loadings W = Zc^T S: in every nonzero column the loading of
    largest magnitude is positive. Columns whose two largest |loadings| are within 1e-5 (a tie at f32 resolution) are
    not judged. Returns (columns judged, columns breaking the rule)."""
    W = (Z - Z.mean(0)).T @ S.astype(np.float64)
    judged, bad = 0, []
    for j in range(W.shape[1]):
        a = np.abs(W[:, j])
        i2, i1 = np.argsort(a)[-2:]
        if a[i1] - a[i2] > 1e-5 * a[i1]:
            judged += 1
            if W[i1, j] < 0:
                bad.append(j)
    return judged, bad


def _signed_ref(Z):
    """the fp64 SVD scores U s of Zc with rule A applied to the loadings (rows of Vt), and the eigenvalues s^2"""
    U, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    sg = np.sign(Vt[np.arange(len(s)), np.abs(Vt).argmax(1)])
    return U * (s * sg), s**2


def _chunks(X):
    """K3's chunk boundaries of the CSR X (make_chunks, B = 16)"""
    L = ctypes.CDLL(os.path.join(ROOT, "build", "libhooks.so"))
    L.t_chunks.restype = ctypes.c_int64
    L.t_chunks.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    ptr, b = np.ascontiguousarray(X.indptr, np.int64), np.zeros(4096, np.int64)
    return b[: L.t_chunks(X.shape[0], X.shape[1], _p(ptr), _p(b), b.size) + 1]


def test_routes_match_svd():
    """eca_pca.pca on every route of choose() (dense / Lanczos, cell / gene space) against the fp64 SVD of the
    scaled matrix: Procrustes error <= 1e-5 (the R2 gate's floor); signed: every column follows rule A on its own
    loadings, and every column whose eigenvalue is 1e-3 lambda_1 or more from its neighbours matches the SVD's with
    rule A, sign included (cos >= 0.999), so the routes agree in sign (torchdr's two routes used two sign rules and
    its tests aligned signs first, borrow-verdicts #8); the same bits on 1/2/4/8 threads. Shapes 4-6 have several K3
    chunks with boundaries off the 256-row runs, and a last K2 run of 64-184 rows; the last has n >= 250,000, where the
    gene-space solve starts from a row subsample's subspace (engine.cpp warm())."""
    import scipy.sparse as sp

    import eca_pca

    shapes = [(200, 600, "dense, cell"), (300, 600, "Lanczos, cell"), (1000, 200, "dense, gene"),
              (1000, 400, "Lanczos, gene"), (600, 3000, "Lanczos, cell"), (3000, 400, "Lanczos, gene"),
              (8000, 400, "Lanczos, gene"), (250000, 300, "Lanczos, gene, warm start")]
    for i, (n, g, route) in enumerate(shapes):
        X = sp.csr_matrix(_lognorm_counts(n, g, n + g))
        Z = _scaled(X.toarray())
        R, lam = _signed_ref(Z)
        ch = _chunks(X)
        if 4 <= i <= 6:  # several chunks, boundaries off the 256-row runs
            assert len(ch) > 2 and (ch[1:-1] % 256).all(), ch
        for k in (10, 30):
            S1 = eca_pca.pca(X, np.ones(g, bool), k, num_threads=1)
            for T in (2, 4, 8):  # the same bits (several tiles and chunks: n, g > 256)
                assert np.array_equal(eca_pca.pca(X, np.ones(g, bool), k, num_threads=T), S1), (route, k, T)
            S = S1.astype(np.float64)
            e = _procrustes(S, R[:, :k])
            judged, bad = _rule_a(S, Z)
            d = lam[:k] - lam[1 : k + 1]  # the gaps to the neighbours below, then above
            sep = np.flatnonzero(np.minimum(d, np.r_[np.inf, d[:-1]]) >= 1e-3 * lam[0])
            cos = (S[:, sep] * R[:, sep]).sum(0) / np.linalg.norm(S[:, sep], axis=0) / np.linalg.norm(R[:, sep], axis=0)
            print(f"    {route} n {n} g {g} k {k} ({len(ch) - 1} chunks): Procrustes {e:.1e}; rule A on {judged} "
                  f"columns, broken on {bad}; signed cos >= {cos.min():.6f} on the {len(sep)} separated columns")
            assert np.isfinite(S).all() and e <= 1e-5, (route, k, e)
            assert judged == k and not bad and (cos >= 0.999).all(), (route, k, judged, bad, cos)


def test_rank_below_k_gives_zero_columns():
    """cells without counts make rank(Xc) = r < k (DESIGN v2 §2.6): no NaN, the columns past r exactly 0, the first r
    the SVD's (dense and cell-space Lanczos routes)"""
    import scipy.sparse as sp

    import eca_pca

    for n, r, k in ((60, 35, 50), (400, 20, 30)):
        X = _lognorm_counts(n, 500, n)
        X[r:] = 0
        Z = _scaled(X)
        U, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        S = eca_pca.pca(sp.csr_matrix(X), np.ones(500, bool), k).astype(np.float64)
        e = _procrustes(S[:, :r], U[:, :r] * s[:r])
        judged, bad = _rule_a(S[:, :r], Z)
        print(f"    n {n} rank {r} k {k}: Procrustes of the first {r} {e:.1e}, rule A on {judged}, broken on {bad}; "
              f"max |S| past them {np.abs(S[:, r:]).max()}")
        assert np.isfinite(S).all() and not S[:, r:].any() and e <= 1e-5, (n, r, k, e)
        assert judged == r and not bad, (n, r, k, judged, bad)
