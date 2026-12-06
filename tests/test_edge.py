"""Edge cases of the API (DESIGN v2 §1.3, §7.1), on synthetic inputs: every index/value type and input format gives
the same bits; non-canonical rows (duplicates, out of order) and explicit zeros give those of the same matrix dense;
empty cells; no signal (all-zero or all-constant HVGs) gives exact zeros; the n_comps bounds; sizes around M_DENSE and
the clamped Krylov sizes; rank < k on each route (no NaN, the columns past the rank exactly 0, the first r through
R2, at most twice the applications of a full-rank input); zero-variance genes; repeated eigenvalues; rank 60/100/120;
2,001 genes; pcs(scale=False) of raw counts whose spectrum spans 1e7-1e10; values from 1e-30 to 1e160; pcs of constant
and nearly constant float64 genes. Accuracy is R2 (tests/acc/spec.py) against the fp64 SVD."""

import os
import re
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "acc"))
import spec  # noqa: E402

import eca_pca  # noqa: E402

RANKDEF = {
    "dense": (60, 35, 300, 50),
    "cell": (400, 20, 3000, 30),
    "gene": (5000, 20, 400, 30),
}  # n, r, g, k


def lognorm(n, g, seed, groups=6):
    """log-normalised Poisson counts of `groups` cell types: a decaying spectrum like real data"""
    rng = np.random.default_rng(seed)
    grp = rng.integers(0, groups, n)
    C = rng.poisson((rng.gamma(0.4, 1.0, (groups, g)) * 3)[grp]).astype(np.float64)
    return np.log1p(C / np.maximum(C.sum(1, keepdims=True), 1) * 1e4).astype(np.float32)


def wide(mean, seed=3):
    """raw counts (float32) of 8 cell types, 4000 cells x 500 genes, gene 0 at `mean` counts per cell (MALAT1-like,
    review-r1 p7b): unscaled, theta_30 / theta_1 is 1.3e-7 at a mean of 1e4, 1.4e-10 at 3e5"""
    rng = np.random.default_rng(seed)
    n, g = 4000, 500
    grp = rng.integers(0, 8, n)
    mu = rng.gamma(0.5, 2.0, (8, g))
    mu[:, 0] = mean * (1 + 0.5 * np.arange(8) / 8)
    lib = rng.lognormal(0, 0.3, n)[:, None]
    return sp.csr_matrix(rng.poisson(mu[grp] * lib).astype(np.float32))


def rank_deficient(route=None):
    """rank < k inputs (DESIGN v2 §7.1): of n cells only the first r have counts, so the centred rank is r < k; dense
    (n 60, r 35, k 50), cell space (n 400, r 20, k 30), gene space (n 5000, r 20, k 30). No route: the table."""
    if route is None:
        return RANKDEF
    n, r, g, _ = RANKDEF[route]
    D = np.zeros((n, g), np.float32)
    D[:r] = lognorm(r, g, n)
    return sp.csr_matrix(D)


def profiled(f):
    """f() with ECA_PCA_PROFILE on: (result, operator applications A)"""
    os.environ["ECA_PCA_PROFILE"] = "1"
    with tempfile.TemporaryFile() as tf:
        old = os.dup(2)
        os.dup2(tf.fileno(), 2)
        try:
            out = f()
        finally:
            os.dup2(old, 2)
            os.close(old)
            del os.environ["ECA_PCA_PROFILE"]
        tf.seek(0)
        log = tf.read().decode()
    return out, int(re.search(r" A (\d+) ", log)[1])


def check(S, X, entry, knn=True, r=None):
    """R2 of S (its first r columns) against the fp64 SVD of the operator of X"""
    A, mu = spec.operator(X, entry)
    r = S.shape[1] if r is None else r
    lam, Sref = spec.reference(A, mu, r)
    m = spec.measure(S[:, :r], A, mu, lam, Sref, knn=knn)
    assert m["R2"], m
    return m


def pca(X, k, T=4):
    return eca_pca.pca(X, np.ones(X.shape[1], bool), k, num_threads=T)


def test_types_and_formats_give_the_same_bits():
    X = sp.csr_matrix(lognorm(3000, 500, 0))
    for f in (pca, lambda X, k: eca_pca.pcs(X, k, scale=True, num_threads=4)):
        want = f(X, 20)
        for pt in (np.int32, np.int64):
            for it in (np.int32, np.int64):
                for vt in (np.float32, np.float64):
                    Y = sp.csr_matrix(
                        (X.data.astype(vt), X.indices.astype(it), X.indptr.astype(pt)),
                        shape=X.shape,
                    )
                    assert np.array_equal(f(Y, 20), want), (pt, it, vt)
        for Y in (
            X.tocsc(),
            X.tocoo(),
            X.toarray(),
            sp.csr_array(X),
            X.toarray().astype(np.float64),
        ):
            assert np.array_equal(f(Y, 20), want), type(Y)
    C = sp.random(2000, 300, density=0.1, format="csr", random_state=0)
    C.data = np.ceil(C.data * 10)  # counts: int64 values become float64
    want = eca_pca.pcs(C, 10, num_threads=4)
    assert np.array_equal(eca_pca.pcs(C.astype(np.int64), 10, num_threads=4), want)


def test_python_boundary_forms():
    # review-r1 p2: each failed with an unrelated error in 0.1.0
    X = sp.csr_matrix(lognorm(500, 300, 2))
    want, want_pcs = pca(X, 10), eca_pca.pcs(X, 10, num_threads=4)
    D = X.toarray()
    assert np.array_equal(
        eca_pca.pcs(D.tolist(), 10, num_threads=4), want_pcs
    )  # read X.shape before converting
    H = D.astype(np.float16)  # numpy-only dtypes become float64
    assert np.array_equal(pca(H, 10), pca(H.astype(np.float32), 10))
    Y = X.copy()  # big-endian arrays
    Y.indices, Y.indptr, Y.data = (
        Y.indices.astype(">i4"),
        Y.indptr.astype(">i4"),
        Y.data.astype(">f4"),
    )
    assert np.array_equal(pca(Y, 10), want)

    class Csr:  # CSR by duck typing (no copy(), no sum_duplicates()), row 0 out of order
        format = "csr"

        def __init__(s, X):
            s.shape, s.indices, s.data, s.indptr = (
                X.shape,
                X.indices.copy(),
                X.data.copy(),
                X.indptr.copy(),
            )

    d = Csr(X)
    d.indices[[0, 1]], d.data[[0, 1]] = d.indices[[1, 0]], d.data[[1, 0]]
    before = d.indices.copy()
    assert np.array_equal(pca(d, 10), want) and np.array_equal(d.indices, before)
    for bad in (D[0], D[None]):
        try:
            eca_pca.pcs(bad, 1)
            raise AssertionError("accepted")
        except ValueError as e:
            assert "2-D" in str(e), e


def test_noncanonical_rows_and_explicit_zeros():
    X = sp.csr_matrix(lognorm(2000, 400, 1))
    want = pca(X.toarray(), 20)
    assert np.array_equal(pca(X, 20), want)
    Y = X.copy()  # the first two entries of every row with >= 2 swapped
    for r in range(X.shape[0]):
        q = Y.indptr[r]
        if Y.indptr[r + 1] - q >= 2:
            Y.indices[[q, q + 1]], Y.data[[q, q + 1]] = (
                Y.indices[[q + 1, q]],
                Y.data[[q + 1, q]],
            )
    before = Y.indices.copy()
    assert np.array_equal(pca(Y, 20), want) and np.array_equal(Y.indices, before)
    # a duplicate: the entry split in two halves (the matrix it stands for is X)
    q = X.indptr[7]
    D = sp.csr_matrix(
        (
            np.insert(X.data, q, 0),
            np.insert(X.indices, q, X.indices[q]),
            X.indptr + (np.arange(X.shape[0] + 1) > 7),
        ),
        shape=X.shape,
    )
    D.data[q] = D.data[q + 1] = X.data[q] / 2
    assert np.array_equal(pca(D, 20), pca(D.toarray(), 20))
    Z = X.copy()
    Z.data[::5] = 0  # explicit zeros: as if absent
    E = Z.copy()
    E.eliminate_zeros()
    assert np.array_equal(pca(Z, 20), pca(E, 20))


def test_empty_cells_and_no_signal():
    D = lognorm(1000, 300, 2)
    D[::3] = 0  # a third of the cells without counts
    S = pca(sp.csr_matrix(D), 20)
    assert np.isfinite(S).all()
    check(S.astype(np.float64), sp.csr_matrix(D), "pca", knn=False)
    for n, g in ((100, 300), (1000, 300), (300, 1000)):  # dense, gene space, cell space
        assert not pca(
            sp.csr_matrix((n, g), dtype=np.float32), 10
        ).any()  # no HVG count at all: zeros
        C = np.full(
            (n, g), 0.25, np.float32
        )  # every HVG constant and in every cell: no signal, zeros
        assert (
            not pca(sp.csr_matrix(C), 10).any()
            and not eca_pca.pcs(C, 10, scale=True).any()
        ), (n, g)


def test_n_comps_bounds():
    for n, g in ((50, 300), (300, 40)):
        X = sp.csr_matrix(lognorm(n, g, 3))
        k = min(n - 1, g)
        S = pca(X, k)
        assert S.shape == (n, k) and np.isfinite(S).all()
        for bad in (0, k + 1):
            try:
                pca(X, bad)
                raise AssertionError(f"n_comps={bad} accepted")
            except ValueError:
                pass
    try:
        eca_pca.pca(X, np.ones(g + 1, bool), 5)
        raise AssertionError("a wrong hvg length accepted")
    except ValueError:
        pass


def test_sizes_around_m_dense_and_clamped_krylov_sizes():
    for n in (100, 256, 257, 300, 512, 640):
        X = sp.csr_matrix(lognorm(n, 3000, n))
        for k in (30, 50):
            m = check(pca(X, k), X, "pca")
            print(
                f"    n {n} k {k}: P {m['P']:.1e} rho {m['rho']:.1e} kNN {m['knn']:.4f}"
            )
    X = sp.csr_matrix(lognorm(300, 3000, 9))
    for k in (100, 280):  # m_max clamped to 288 and p to 272; k 280 > p: materialised
        m = check(pca(X, k), X, "pca")
        print(f"    n 300 k {k}: P {m['P']:.1e} rho {m['rho']:.1e} kNN {m['knn']:.4f}")


def test_rank_below_k_on_every_route():
    for route, (n, r, g, k) in RANKDEF.items():
        X = rank_deficient(route)
        S, a = profiled(lambda: pca(X, k))
        full = sp.csr_matrix(lognorm(n, g, n))
        _, a_full = profiled(lambda: pca(full, k))
        assert np.isfinite(S).all() and not S[:, r:].any(), route
        m = check(S, X, "pca", knn=False, r=r)  # identical empty cells: kNN15 has ties
        print(
            f"    {route}: n {n} rank {r} k {k}: first {r} P {m['P']:.1e} rho {m['rho']:.1e}, past them 0; "
            f"A {a} (full rank {a_full})"
        )
        assert a <= 2 * a_full, (route, a, a_full)


def test_zero_variance_genes_repeated_eigenvalues_low_rank_odd_g():
    D = lognorm(4000, 2000, 4)
    D[:, np.random.default_rng(0).choice(2000, 329, replace=False)] = (
        0  # 329 genes never seen (Parse)
    )
    X = sp.csr_matrix(D)
    check(pca(X, 30), X, "pca")
    rng = np.random.default_rng(5)
    n, g = 3000, 400
    U = np.linalg.qr(rng.standard_normal((n, g)))[0]
    V = np.linalg.qr(rng.standard_normal((g, g)))[0]
    s = np.r_[
        [40.0] * 3, [20.0] * 4, [10.0] * 5, 5 * 0.97 ** np.arange(g - 12)
    ]  # repeated singular values
    X = sp.csr_matrix(((U * s) @ V.T).astype(np.float32))
    m = check(eca_pca.pcs(X, 12, num_threads=4), X, "pcs")
    print(
        f"    repeated eigenvalues (3, 4, 5 times), k 12: P {m['P']:.1e} rho {m['rho']:.1e}"
    )
    for rank in (60, 100, 120):
        X = sp.csr_matrix(
            ((U[:, :rank] * (10 * 0.95 ** np.arange(rank))) @ V[:, :rank].T).astype(
                np.float32
            )
        )
        m = check(eca_pca.pcs(X, 50, num_threads=4), X, "pcs")
        print(f"    rank {rank}, k 50: P {m['P']:.1e} rho {m['rho']:.1e}")
    X = sp.csr_matrix(lognorm(5000, 2001, 6))
    m = check(pca(X, 50), X, "pca")
    print(f"    2,001 genes, k 50: P {m['P']:.1e} rho {m['rho']:.1e}")


def test_pcs_unscaled_wide_spectrum():
    # review-r1: at 1e4, 0.1.0 (f32 kernels, every residual against theta_1) stopped after A = 3 and zeroed PCs 9-30;
    # at 3e5, fp64 kernels with eta 1e-10 dropped PCs 9-30 as exhausted (|cos| 0.002-0.99, no warning). 0.0.2: |cos|
    # >= 0.991 at 1e4, 26 of 30 >= 0.997 at 3e5.
    for mean in (1e4, 3e5):
        X = wide(mean)
        S, a = profiled(lambda: eca_pca.pcs(X, 30, num_threads=4))
        m = check(S, X, "pcs")
        A, mu = spec.operator(X, "pcs")
        lam, R = spec.reference(A, mu, 30)
        cos = np.abs((S * R).sum(0)) / (
            np.linalg.norm(S, axis=0) * np.linalg.norm(R, axis=0)
        )
        print(
            f"    gene 0 at {mean:.0e}: theta_30/theta_1 {lam[29] / lam[0]:.1e}, A {a}, theta {m['theta']:.1e} "
            f"rho {m['rho']:.1e}, min |cos| {cos.min():.6f}"
        )
        assert cos.min() >= 0.999, cos


def test_magnitudes():
    # review-r1 p1: pcs(scale=False) of finite input gave 'dsyevd failed' at 1e18 and zeros at 1e-30 or 1e19 (the f32
    # kernels squared the values), and every entry zeros at 1e160 (fp64 squares overflowed). Now: the scores of c X are
    # c times those of X while they fit float32; past float64's squares (or float32's max without scale) a ValueError.
    D = lognorm(3000, 300, 0).astype(np.float64)
    S1 = eca_pca.pcs(sp.csr_matrix(D), 10, num_threads=4)
    for c in (1e-30, 1e18, 1e30):
        for dt in (np.float32, np.float64):
            S = eca_pca.pcs(
                sp.csr_matrix((D * c).astype(dt)), 10, num_threads=4
            ).astype(np.float64)
            assert np.abs(S - c * S1).max() <= 1e-5 * c * np.abs(S1).max(), (c, dt)
    X = sp.csr_matrix(D * 1e160)
    for f in (
        lambda: pca(X, 10),
        lambda: eca_pca.pcs(X, 10),
        lambda: eca_pca.pcs(X, 10, scale=True),
    ):
        try:
            f()
            raise AssertionError("accepted")
        except ValueError as e:
            assert "too large" in str(e), e
    # past float32's max, squares still finite, in a gene with zeros: M3's K1 keeps extremes only for genes nonzero in
    # every cell, except for pcs without scale, whose too-large check reads them (merge of 0.1.1 into m3)
    j = np.flatnonzero((D == 0).any(0))[0]
    D2 = D.copy()
    D2[np.flatnonzero(D2[:, j])[0], j] = 1e40
    try:
        eca_pca.pcs(sp.csr_matrix(D2), 10, num_threads=4)
        raise AssertionError("accepted")
    except ValueError as e:
        assert "too large" in str(e), e


def test_pcs_constant_and_nearly_constant_float64_genes():
    rng = np.random.default_rng(7)
    D = lognorm(3000, 300, 7).astype(np.float64)
    D[:, 0] = 0.1  # constant in every cell: scale 1, centred to exactly 0
    D[:, 1] = 1 + 1e-9 * rng.standard_normal(
        3000
    )  # implicitly centred, x / sd ~ 1e9 would cancel in f32
    D[:, 2] = 1e8 + rng.standard_normal(3000)  # a large mean
    X = sp.csr_matrix(D)
    for scale in (True, False):
        S = eca_pca.pcs(X, 20, scale=scale, num_threads=4)
        m = check(S, X, "pcs_scale" if scale else "pcs")
        print(
            f"    scale={scale}: P {m['P']:.1e} rho {m['rho']:.1e} kNN {m['knn']:.4f}"
        )
    # sd a few hundred ulps: the scale itself is only known to ~1e-3 (the fp64 mean's rounding), no reference to
    # compare with; but no blow-up: every gene has unit variance, so no score exceeds sqrt((n - 1) g)
    D[:, 1] = 1 + 1e-13 * rng.standard_normal(3000)
    S = eca_pca.pcs(sp.csr_matrix(D), 20, scale=True, num_threads=4)
    assert np.isfinite(S).all() and np.abs(S).max() < np.sqrt(2999 * 300), np.abs(
        S
    ).max()
