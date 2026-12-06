"""The solver of src/engine.cpp (DESIGN v2 §8 steps 4-5): lanczos() with gemm_tiled CGS2 and orth_block on dense
symmetric C of known spectrum. The basis stays orthonormal to 1e-12; rank 40/60/100/120 (k = 30/50; rank 40 < k = 50)
gives no NaN and the exact eigenvalues, zeros past the rank, once the basis holds the range (exhausted columns
replaced, DESIGN v2 §2.6); a flat spectrum with m_max = dim stops on basis exhaustion with the exact eigenvalues; the
same bits on 1/2/4/8 threads. Needs build/libhooks.so (tools/build-dev.sh)."""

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
