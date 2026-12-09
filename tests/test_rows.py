"""ep_run_rows, the C entry eca-olap calls (dlsym on _core): rows of the caller's CSR give the bits of ep_run on a CSR of
those rows (eca_pca on X[rows]) for any thread count, every index / value type and route (dense, cell and gene space;
pca, pcs, pca_gpu), and read only those rows: NaN values and out-of-range indices in the other rows change nothing.
Row numbers not strictly increasing or out of range are a ValueError's rc. Synthetic data (low rank + noise, over 2^20
nonzeros so that K1 has several blocks)."""

import ctypes as C

import numpy as np
import scipy.sparse as sp

import eca_pca

OK, VALUE = 0, 2
MODE = {"pca": 0, "pcs_scale": 1, "pca_gpu": 3}


def _entry():
    f = C.CDLL(eca_pca._core.__file__).ep_run_rows  # the module's own copy, as eca-olap's dlopen sees it
    f.restype = C.c_int
    f.argtypes = [C.c_int64, C.c_int64, C.c_int64, C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_void_p, C.c_int,
                  C.c_void_p, C.c_void_p, C.c_int64, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_char_p, C.c_int]
    return f


def _rows(X, keep, rows, k, mode, threads):
    f, err = _entry(), C.create_string_buffer(512)
    n_rows = X.shape[0] if rows is None else len(rows)
    out = np.full((n_rows, k), np.nan, np.float32)
    keep = np.ascontiguousarray(keep, np.uint8)
    rc = f(X.shape[0], X.shape[1], X.data.size, X.indptr.ctypes.data, X.indptr.dtype == np.int64, X.indices.ctypes.data,
           X.indices.dtype == np.int64, X.data.ctypes.data, X.data.dtype == np.float64, keep.ctypes.data,
           None if rows is None else rows.ctypes.data, n_rows, k, MODE[mode], threads, out.ctypes.data, err, 512)
    return rc, out, err.value.decode()


def _ref(X, keep, k, mode):
    if mode == "pcs_scale":
        return eca_pca.pcs(X, k, scale=True, num_threads=4)
    return getattr(eca_pca, mode)(X, keep, k, num_threads=4)


def _data(n=24000, G=600, seed=0):
    r = np.random.default_rng(seed)
    i, j = np.nonzero(r.random((n, G)) < 0.12)
    U, V = r.standard_normal((n, 8)), r.standard_normal((G, 8))
    x = np.log1p(np.abs(3 * r.standard_normal(i.size) + (U[i] * V[j]).sum(1))) + 0.01
    return sp.csr_matrix((x, (i, j)), shape=(n, G)), r


def test_rows_give_the_copys_bits():
    M, r = _data()
    hvg = np.zeros(M.shape[1], bool)
    hvg[r.choice(M.shape[1], 300, replace=False)] = True
    every = np.ones(M.shape[1], bool)
    half = np.sort(r.choice(M.shape[0], M.shape[0] // 2, replace=False))
    types = ((np.int32, np.int32, np.float32), (np.int64, np.int64, np.float64), (np.int64, np.int32, np.float32))
    for rows, keep, k, mode in ((half, hvg, 20, "pca"), (half, every, 30, "pca"), (half[:400], hvg, 10, "pca"),
                                (half[:200], hvg, 10, "pca"), (half, every, 15, "pcs_scale"), (half, hvg, 20, "pca_gpu"),
                                (np.arange(0, M.shape[0], 7), hvg, 30, "pca")):
        for p, i, v in types:
            X = sp.csr_matrix((M.data.astype(v), M.indices.astype(i), M.indptr.astype(p)), shape=M.shape)
            ref = _ref(sp.csr_matrix(X[rows]), keep, k, mode)  # the copy
            for t in (1, 3, 8):
                rc, out, err = _rows(X, keep, rows.astype(np.int64), k, mode, t)
                assert rc == OK, (rc, err)
                assert np.array_equal(out, ref), (mode, k, len(rows), p, i, v, t)
    rc, out, err = _rows(M, hvg, None, 20, "pca", 4)  # rows NULL: every row, as ep_run
    assert rc == OK and np.array_equal(out, eca_pca.pca(M, hvg, 20, num_threads=4)), err


def test_only_the_rows_are_read():
    M, r = _data(seed=1)
    hvg = np.zeros(M.shape[1], bool)
    hvg[::2] = True
    rows = np.sort(r.choice(M.shape[0], 5000, replace=False)).astype(np.int64)
    ref = eca_pca.pca(M[rows], hvg, 20, num_threads=4)
    X = M.copy()
    other = np.setdiff1d(np.arange(M.shape[0]), rows)
    for q in other[::3]:  # rows not asked for: NaN values ...
        X.data[X.indptr[q]:X.indptr[q + 1]] = np.nan
    for q in other[1::3]:  # ... or indices past G (still increasing)
        X.indices[X.indptr[q]:X.indptr[q + 1]] += M.shape[1]
    rc, out, err = _rows(X, hvg, rows, 20, "pca", 4)
    assert rc == OK and np.array_equal(out, ref), err
    for q, what in ((other[0], "NaN"), (other[1], "out of range")):  # asked for: checked
        rc, _, err = _rows(X, hvg, np.sort(np.append(rows, q)), 20, "pca", 4)
        assert rc == VALUE and what in err, (rc, err)


def test_bad_rows():
    M, _ = _data(n=3000, seed=2)
    keep = np.ones(M.shape[1], bool)
    for rows in ([5, 3, 9], [1, 1, 2], [0, 3000], [-1, 4]):
        rc, _, err = _rows(M, keep, np.array(rows, np.int64), 1, "pca", 2)
        assert rc == VALUE and "rows" in err, (rows, rc, err)


def test_version_and_header():
    import os
    import re

    f = C.CDLL(eca_pca._core.__file__).eca_pca_version
    f.restype = C.c_char_p
    h = open(os.path.join(os.path.dirname(eca_pca.__file__), "eca_pca_capi.h")).read()
    assert f().decode() == eca_pca.__version__ == re.search(r'#define ECA_PCA_VERSION "([^"]+)"', h).group(1)


def test_library_without_python():
    """libeca_pca.so (or _v4, as the module this process imported): the engine without the binding, the same bits"""
    import os

    name = "libeca_pca_v4.so" if eca_pca._core.__name__.endswith("_v4") else "libeca_pca.so"
    L = C.CDLL(os.path.join(os.path.dirname(eca_pca.__file__), name))
    L.ep_init.restype = L.eca_pca_version.restype = C.c_char_p
    assert L.ep_init() is None and L.eca_pca_version().decode() == eca_pca.__version__
    f = L.ep_run_rows
    f.restype = C.c_int
    f.argtypes = _entry().argtypes
    M, r = _data(n=6000, seed=3)
    hvg = np.zeros(M.shape[1], bool)
    hvg[::3] = True
    rows = np.sort(r.choice(M.shape[0], 2500, replace=False)).astype(np.int64)
    out, err, kp = np.empty((rows.size, 20), np.float32), C.create_string_buffer(256), hvg.astype(np.uint8)
    rc = f(M.shape[0], M.shape[1], M.data.size, M.indptr.ctypes.data, 0, M.indices.ctypes.data, 0, M.data.ctypes.data,
           1, kp.ctypes.data, rows.ctypes.data, rows.size, 20, 0, 3, out.ctypes.data, err, 256)
    assert rc == 0 and np.array_equal(out, eca_pca.pca(M[rows], hvg, 20, num_threads=4)), err.value
