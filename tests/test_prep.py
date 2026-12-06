"""K1, prep() in src/kern.hpp (DESIGN v2 §8 step 3), against fp64: pca's h within 1 ulp (float32) of 0.0.2's
clipped_scaled computed in fp64, pcs(scale=True)'s within 1e-12; the HVG columns selected from the full X; explicit
zeros dropped; constant genes scaled by 1, genes in every cell centred explicitly; NaN/Inf and malformed input
refused; a row out of order reported (the caller sorts); the same bits on 1/2/4/8 threads and for every index and
value type.
Needs build/libhooks.so (tools/build-dev.sh) and the datasets in $ECA_PCA_DATA (Lymph_Node: $ECA_PCA_LYMPH20K)."""

import ctypes
import hashlib
import os

import numpy as np
import scipy.sparse as sp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.environ.get(
    "ECA_PCA_DATA", "/scratch/users/chensj16/eca-pca-dev/determinism-accuracy/data"
)
LYMPH20K = os.environ.get(
    "ECA_PCA_LYMPH20K", "/scratch/users/chensj16/eca-pca-dev/build-deploy/data"
)
PCA, PCS_SCALE, PCS = 0, 1, 2
OK, VALUE, NONCANONICAL = 0, 2, 3


def _lib():
    L = ctypes.CDLL(os.path.join(ROOT, "build", "libhooks.so"))
    P, I, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    L.t_prep.argtypes = [
        I64,
        I64,
        I64,
        P,
        I,
        P,
        I,
        P,
        I,
        P,
        I,
        I,
        P,
        P,
        P,
        P,
        I64,
        P,
        P,
        P,
        I,
    ]
    return L


L = _lib()


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def prep(X, keep, mode, threads=4):
    """(status, Xh as CSR, mu, s2, seconds, error) for the raw arrays of X, which are passed as they are."""
    n, G = X.shape
    keep = np.ascontiguousarray(keep, np.uint8)
    g = int(keep.sum())
    T = np.float32 if mode == PCA else np.float64
    ptr, idx, val = X.indptr, X.indices, X.data
    optr, oidx, oval = (
        np.empty(n + 1, np.int64),
        np.empty(max(len(idx), 1), np.int32),
        np.empty(max(len(idx), 1), T),
    )
    mu, info, secs, err = (
        np.empty(max(g, 1)),
        np.zeros(3, np.int64),
        np.zeros(1),
        ctypes.create_string_buffer(256),
    )
    rc = L.t_prep(
        n,
        G,
        len(idx),
        _p(ptr),
        ptr.itemsize == 8,
        _p(idx),
        idx.itemsize == 8,
        _p(val),
        val.itemsize == 8,
        _p(keep),
        mode,
        threads,
        _p(optr),
        _p(oidx),
        _p(oval),
        _p(mu),
        len(oidx),
        _p(info),
        _p(secs),
        err,
        256,
    )
    if rc != OK:
        return rc, None, None, None, None, err.value.decode()
    nnz = int(info[0])
    H = sp.csr_matrix((oval[:nnz].copy(), oidx[:nnz].copy(), optr), shape=(n, g))
    return rc, H, mu[:g].copy(), int(info[1]), float(secs[0]), ""


def _stats(X):
    """fp64 column mean and sd (ddof 1) the way 0.0.2's clipped_scaled computes them (E[x^2] - mean^2)."""
    X = sp.csr_matrix(X, dtype=np.float64)
    n = X.shape[0]
    mean = np.asarray(X.mean(axis=0)).ravel()
    var = (np.asarray(X.multiply(X).mean(axis=0)).ravel() - mean**2) * n / (n - 1)
    sd = np.sqrt(np.maximum(var, 0))
    sd[sd == 0] = 1
    return mean, sd


def clipped_scaled64(X):
    """eca_pca 0.0.2's clipped_scaled without its final float32 rounding: the fp64 reference of pca's Xh."""
    X = sp.csr_matrix(X, dtype=np.float64)
    X.eliminate_zeros()
    mean, sd = _stats(X)
    zero = np.clip(-mean / sd, -10, 10)
    z = np.clip((X.data - mean[X.indices]) / sd[X.indices], -10, 10)
    return sp.csr_matrix((z - zero[X.indices], X.indices, X.indptr), shape=X.shape)


def _ulps(H, R):
    """max |H - R| in float32 ulps of R, H and R with the same pattern."""
    assert np.array_equal(H.indptr, R.indptr) and np.array_equal(H.indices, R.indices)
    return float(
        (
            np.abs(H.data.astype(np.float64) - R.data)
            / np.spacing(np.abs(R.data).astype(np.float32))
        ).max()
    )


def _digest(*arrays):
    return hashlib.sha256(
        b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)
    ).hexdigest()


def _mu_err(H, mu):
    """mu against the fp64 column means of the stored values (what the operator centres by)"""
    return float(
        np.abs(mu - np.asarray(H.astype(np.float64).mean(axis=0)).ravel()).max()
    )


def test_pca_selects_the_hvgs_of_the_full_x():
    X = sp.load_npz(f"{LYMPH20K}/lymph20k_full.npz").tocsr()
    hvg = np.load(f"{LYMPH20K}/hvg.npy").astype(bool)
    R = clipped_scaled64(X[:, hvg])
    R.sort_indices()
    digests = set()
    for T in (1, 2, 4, 8):
        rc, H, mu, s2, secs, err = prep(X, hvg, PCA, T)
        assert rc == OK, err
        digests.add(_digest(H.indptr, H.indices, H.data, mu, [s2]))
        print(
            f"    Lymph 20k rows x {X.shape[1]} genes ({X.nnz} nnz) -> {hvg.sum()} HVGs ({H.nnz} nnz), "
            f"T={T}: {secs * 1e3:.1f} ms"
        )
    assert len(digests) == 1, "bits differ across 1/2/4/8 threads"
    u, e = _ulps(H, R), _mu_err(H, mu)
    rn = np.diff(R.indptr).astype(np.int64)
    print(
        f"    max {u:.3f} ulp from fp64, mu err {e:.1e}, s2 {s2} (ref {int((rn * rn).sum())})"
    )
    assert H.nnz == R.nnz and s2 == int((rn * rn).sum()) and u <= 1 and e <= 1e-12


def _load(name):
    """{name}_X.npz; bladder0_wide: bladder0's genes spread over 5 g columns (past 8,192: K1's int32 offsets)"""
    if name.endswith("_wide"):
        X = _load(name[:-5])
        return sp.csr_matrix((X.data, X.indices * 5, X.indptr), shape=(X.shape[0], 5 * X.shape[1]))
    return sp.load_npz(f"{DATA}/{name}_X.npz").tocsr()


def test_pca_and_pcs_values_on_the_four_datasets():
    for name in ("bladder0", "bladder1", "pbmc68k", "lymph", "bladder0_wide"):
        X = _load(name)
        keep = np.ones(X.shape[1], bool)
        rc, H, mu, s2, secs, err = prep(X, keep, PCA)
        assert rc == OK, err
        u, e = _ulps(H, clipped_scaled64(X)), _mu_err(H, mu)
        # pcs(scale=True): x / sd, float64
        rc, Hs, mus, _, secs_s, err = prep(X, keep, PCS_SCALE)
        assert rc == OK, err
        _, sd = _stats(X)
        X64 = sp.csr_matrix(X, dtype=np.float64)
        ref = X64.data / sd[X64.indices]
        rel = float(np.abs(Hs.data - ref).max() / np.abs(ref).max())
        rc, Hp, mup, _, _, err = prep(X, keep, PCS)
        assert rc == OK, err
        same = np.array_equal(Hp.data, X64.data) and np.allclose(
            mup, np.asarray(X64.mean(axis=0)).ravel(), 0, 1e-12
        )
        print(
            f"    {name} {X.shape}: pca max {u:.3f} ulp, mu err {e:.1e} ({secs * 1e3:.1f} ms); "
            f"pcs scale rel {rel:.1e} ({secs_s * 1e3:.1f} ms); pcs x kept: {same}"
        )
        assert u <= 1 and e <= 1e-12 and rel <= 1e-12 and same, name


def test_index_and_value_types_give_the_same_xh():
    X = sp.load_npz(f"{DATA}/bladder0_X.npz").tocsr()
    keep = np.zeros(X.shape[1], bool)
    keep[::3] = True
    for mode in (PCA, PCS_SCALE):
        digests = set()
        for pt in (np.int32, np.int64):
            for it in (np.int32, np.int64):
                for vt in (np.float32, np.float64):
                    Y = sp.csr_matrix(
                        (X.data.astype(vt), X.indices.astype(it), X.indptr.astype(pt)),
                        shape=X.shape,
                    )
                    rc, H, mu, s2, _, err = prep(Y, keep, mode)
                    assert rc == OK, err
                    digests.add(_digest(H.indptr, H.indices, H.data, mu, [s2]))
        assert len(digests) == 1, (mode, len(digests))


def test_explicit_zeros_are_dropped():
    X = sp.load_npz(f"{DATA}/bladder0_X.npz").tocsr()
    keep = np.ones(X.shape[1], bool)
    Z = X.copy()
    Z.data[::7] = 0  # explicit zeros: the same matrix as Z with them eliminated
    E = Z.copy()
    E.eliminate_zeros()
    a, b = prep(Z, keep, PCA), prep(E, keep, PCA)
    assert a[0] == b[0] == OK and a[1].nnz == E.nnz < Z.nnz and a[3] == b[3]
    assert _digest(a[1].indptr, a[1].indices, a[1].data, a[2]) == _digest(
        b[1].indptr, b[1].indices, b[1].data, b[2]
    )


def test_constant_genes_keep_scale_one():
    n = 1000
    rng = np.random.default_rng(0)
    D = np.zeros((n, 5))
    D[:, 0] = (
        0.1  # constant, every cell: sd = 1 (a tiny fp64 sd from rounding would blow it up)
    )
    D[:, 2] = rng.random(n) + 0.5  # an ordinary gene, every cell
    D[:, 3] = 0.1
    D[0, 3] = 0  # all but one cell: not constant
    D[::2, 4] = 2.5  # half the cells
    X = sp.csr_matrix(D)
    keep = np.ones(5, bool)
    for mode in (PCA, PCS_SCALE, PCS):
        rc, H, mu, _, _, err = prep(X, keep, mode)
        assert rc == OK, err
        h = H.toarray()
        # genes in every cell are centred explicitly (DESIGN v2 §1.3): the constant one is exactly 0, mean and all
        assert np.all(h[:, 0] == 0) and mu[0] == 0 and np.all(h[:, 1] == 0), (mode, h[:3, 0], mu[0])
        x = D[:, 2]
        want = (x - x.mean()) / (x.std(ddof=1) if mode != PCS else 1)
        tol = 1e-6 if mode == PCA else 1e-12
        assert np.abs(h[:, 2] - want).max() <= tol * np.abs(want).max(), mode
        assert abs(mu[2]) <= tol * np.abs(want).max(), (mode, mu[2])
        sd3 = D[:, 3].std(ddof=1)
        want = {
            PCS_SCALE: 0.1 / sd3,
            PCS: 0.1,
            PCA: np.clip((0.1 - D[:, 3].mean()) / sd3, -10, 10)
            - np.clip(-D[:, 3].mean() / sd3, -10, 10),
        }[mode]
        assert abs(h[1, 3] - want) <= 1e-6 * abs(want), (mode, h[1, 3], want)


def test_bad_input_is_refused_and_unsorted_rows_reported():
    X = sp.load_npz(f"{DATA}/bladder0_X.npz").tocsr()
    keep = np.zeros(X.shape[1], bool)
    keep[::2] = True
    j_used, j_unused = (
        X.indices[X.indices % 2 == 0][0],
        X.indices[X.indices % 2 == 1][0],
    )
    for j, want in (
        (j_used, VALUE),
        (j_unused, OK),
    ):  # NaN where it is used: refused; where it is not: ignored
        Y = X.copy()
        Y.data[np.flatnonzero(Y.indices == j)[0]] = np.nan
        assert prep(Y, keep, PCA)[0] == want, (j, want)
    Y = X.copy()
    Y.data[5] = np.inf
    keep_all = np.ones(X.shape[1], bool)
    assert prep(Y, keep_all, PCS_SCALE)[0] == VALUE
    for q, j in ((X.indptr[1] - 1, X.shape[1]), (X.indptr[1], -1)):  # out of range at either end of a sorted row
        Y = X.copy()
        Y.indices[q] = j
        assert prep(Y, keep_all, PCA)[0] == VALUE, (q, j)
    Y = X.copy()
    Y.indptr = Y.indptr.copy()
    Y.indptr[5] = Y.indptr[6] + 1  # not increasing
    assert prep(Y, keep_all, PCA)[0] == VALUE
    r = int(np.argmax(np.diff(X.indptr) > 2))
    for how in (
        "swap",
        "dup",
    ):  # a row out of order, a duplicate: the caller has to sort and sum
        Y = X.copy()
        q = Y.indptr[r]
        if how == "swap":
            Y.indices[q], Y.indices[q + 1] = Y.indices[q + 1], Y.indices[q]
        else:
            Y.indices[q + 1] = Y.indices[q]
        assert prep(Y, keep_all, PCA)[0] == NONCANONICAL, how


def test_package_sorts_a_row_out_of_order_and_refuses_nan():
    import eca_pca

    X = sp.load_npz(f"{DATA}/bladder0_X.npz").tocsr()
    keep = np.zeros(X.shape[1], bool)
    keep[::2] = True
    want = eca_pca.pca(X, keep, 10, num_threads=4)
    Y = X.copy()
    r = int(np.argmax(np.diff(X.indptr) > 2))
    q = Y.indptr[r]
    Y.indices[[q, q + 1]], Y.data[[q, q + 1]] = Y.indices[[q + 1, q]], Y.data[[q + 1, q]]
    before = Y.indices.copy()
    assert np.array_equal(eca_pca.pca(Y, keep, 10, num_threads=4), want)
    assert np.array_equal(Y.indices, before)  # the caller's X is left as it was
    Y = X.copy()
    Y.data[np.flatnonzero(Y.indices % 2 == 0)[0]] = np.nan
    try:
        eca_pca.pca(Y, keep, 10)
        raise AssertionError("NaN accepted")
    except ValueError as e:
        assert "NaN" in str(e), e
