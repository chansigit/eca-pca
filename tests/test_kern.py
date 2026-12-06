"""K2 (X V) and K3 (X^T W) of src/kern.hpp against fp64 (DESIGN v2 §8 step 2): per-column relative error <= 5e-7 in
float32 on bladder0, bladder1, pbmc68k and Lymph_Node (the Xh that 0.0.2's clipped_scaled gives), and the same bits on
1/2/4/8 threads. Needs build/libhooks.so (tools/build-dev.sh) and the datasets in $ECA_PCA_DATA."""

import ctypes
import hashlib
import os

import numpy as np
import scipy.sparse as sp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.environ.get("ECA_PCA_DATA", "/scratch/users/chensj16/eca-pca-dev/determinism-accuracy/data")
NAMES = ("bladder0", "bladder1", "pbmc68k", "lymph")


def _lib():
    L = ctypes.CDLL(os.path.join(ROOT, "build", "libhooks.so"))
    P, I = ctypes.c_void_p, ctypes.c_int
    L.t_op.argtypes = [I, ctypes.c_int64, ctypes.c_int64] + [P] * 8 + [I, I, P]
    return L


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _op(L, Xh, mu, V, W, dtype, threads, reps=1):
    n, g = Xh.shape
    ptr = np.ascontiguousarray(Xh.indptr, np.int64)
    idx = np.ascontiguousarray(Xh.indices, np.int32)
    val = np.ascontiguousarray(Xh.data, dtype)
    V, W = np.ascontiguousarray(V, dtype), np.ascontiguousarray(W, dtype)
    Y, Z, secs = np.empty((n, 16), dtype), np.empty((g, 16)), np.empty(2)
    L.t_op(dtype == np.float64, n, g, *map(_p, (ptr, idx, val, mu, V, W, Y, Z)), threads, reps, _p(secs))
    return Y, Z, secs


def _relerr(A, R):
    return float((np.linalg.norm(A - R, axis=0) / np.linalg.norm(R, axis=0)).max())


def _load(name):
    if name == "bladder0_wide":  # its genes spread over 5 g columns: past 8,192 genes, the int32 offsets (kern::use16)
        X = _load("bladder0")
        return sp.csr_matrix((X.data, X.indices * 5, X.indptr), shape=(X.shape[0], 5 * X.shape[1]))
    return sp.load_npz(f"{DATA}/{name}_Xh.npz").tocsr()


def test_operator_kernels():
    L = _lib()
    for name in NAMES + ("bladder0_wide",):
        Xh = _load(name)
        n, g = Xh.shape
        X64 = Xh.astype(np.float64)
        mu = np.asarray(X64.mean(axis=0)).ravel()
        V = np.random.default_rng(7).random((g, 16)) - 0.5
        Y64 = np.asarray(X64 @ V) - mu @ V  # Xc V
        Z64 = np.asarray(X64.T @ Y64) - np.outer(mu, Y64.sum(0))  # Xc^T Y
        for dtype, gate in ((np.float32, 5e-7), (np.float64, 1e-13)):
            hashes = set()
            for T in (1, 2, 4, 8):
                Y, Z, secs = _op(L, Xh, mu, V, Y64, dtype, T, reps=3 if name == "lymph" else 1)
                hashes.add(hashlib.sha256(Y.tobytes() + Z.tobytes()).hexdigest())
                ey, ez = _relerr(Y.astype(np.float64), Y64), _relerr(Z, Z64)
                print(f"    {name} {np.dtype(dtype).name} T={T}: relerr X.V {ey:.2e} X^T.W {ez:.2e}; "
                      f"{secs[0] / Xh.nnz * 1e9:.2f} / {secs[1] / Xh.nnz * 1e9:.2f} ns/nnz", flush=True)
                assert ey <= gate and ez <= gate, (name, dtype, T, ey, ez)
            assert len(hashes) == 1, (name, dtype, "bits differ across 1/2/4/8 threads")
