"""T1 (DESIGN v2 §1.5): the same bits for any thread count, on every route. One new process per T in
{1, 2, 3, 4, 7, 8, 16}, with OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS=T as eca-rsi's pool sets them and its affinity cut to
T of our CPUs (16 oversubscribes on purpose: bits only); each computes every case and prints a digest per case, and
all must equal T = 1's. Cases: Lymph rows n = 100 (dense), 500 (cell space), 20,000 (gene space) and pbmc68k k50
(thick restarts) through pca; the three rank < k inputs of test_edge (dense, cell, gene); pcs(scale=True) and
pcs(scale=False) of a float64 matrix; pcs(scale=False) of test_edge's wide spectrum; the full Lymph X (20,000 rows, K1
selects the HVGs) through pca, pca_gpu and pcs; k 10/30/50.
T1-FTZ: a caller running with FTZ|DAZ gets the same bits and its MXCSR back. T1-race: another thread changing
OpenBLAS's thread count (threadpoolctl) during calls gives the same bits or a RuntimeError, never other bits.
Data: $ECA_PCA_DATA, $ECA_PCA_LYMPH20K (as test_prep); skipped without them."""

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.environ.get("ECA_PCA_DATA", "/scratch/users/chensj16/eca-pca-dev/determinism-accuracy/data")
LYMPH20K = os.environ.get("ECA_PCA_LYMPH20K", "/scratch/users/chensj16/eca-pca-dev/build-deploy/data")


def _have_data():
    return os.path.exists(f"{DATA}/lymph_X.npz") and os.path.exists(f"{LYMPH20K}/lymph20k_full.npz")


def _rows(X, n, seed=0):
    return X[np.sort(np.random.default_rng(seed).choice(X.shape[0], n, replace=False))]


def _cases(T):
    """(name, thunk) for every case, on T threads"""
    from test_edge import rank_deficient, wide

    import eca_pca

    L = sp.load_npz(f"{DATA}/lymph_X.npz").tocsr()
    P = sp.load_npz(f"{DATA}/pbmc68k_X.npz").tocsr()
    F = sp.load_npz(f"{LYMPH20K}/lymph20k_full.npz").tocsr()
    hvg = np.load(f"{LYMPH20K}/hvg.npy").astype(bool)

    def pca(X, k, keep=None, f=eca_pca.pca):
        return f(X, np.ones(X.shape[1], bool) if keep is None else keep, k, num_threads=T)

    out = []
    for n in (100, 500, 20000):
        X = _rows(L, n)
        out += [(f"lymph n{n} pca k{k}", lambda X=X, k=k: pca(X, k)) for k in (10, 30, 50)]
    out.append(("pbmc68k pca k50", lambda: pca(P, 50)))
    for route, (_, _, _, k) in rank_deficient().items():
        X = rank_deficient(route)
        out.append((f"rank<k {route}", lambda X=X, k=k: pca(X, k)))
    P64 = _rows(P, 8000).astype(np.float64)
    out += [(f"pcs scale float64 k{k}", lambda k=k: eca_pca.pcs(P64, k, scale=True, num_threads=T)) for k in (10, 30, 50)]
    W = wide(1e4)  # pcs without scale: the fp64 Lanczos route
    out += [("pcs float64 k30", lambda: eca_pca.pcs(P64, 30, num_threads=T)),
            ("pcs wide k30", lambda: eca_pca.pcs(W, 30, num_threads=T))]
    for k in (10, 30, 50):
        out += [
            (f"full X pca k{k}", lambda k=k: pca(F, k, hvg)),
            (f"full X pca_gpu k{k}", lambda k=k: pca(F, k, hvg, eca_pca.pca_gpu)),
            (f"full X[:, hvg] pcs k{k}", lambda k=k: eca_pca.pcs(F[:, hvg], k, scale=True, num_threads=T)),
        ]
    return out


def _child(T):
    digests = {}
    for name, f in _cases(T):
        S = f()
        assert S.dtype == np.float32 and S.flags.c_contiguous and np.isfinite(S).all(), name
        digests[name] = hashlib.sha256(S.tobytes()).hexdigest()[:16]
    print(json.dumps(digests))


def test_thread_counts_give_the_same_bits():
    if not _have_data():
        print("    skipped: no data")
        return
    mine = sorted(os.sched_getaffinity(0))
    got = {}
    for T in (1, 2, 3, 4, 7, 8, 16):
        cpus = mine[: min(T, len(mine))]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        env.update({v: str(T) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")})
        t = time.perf_counter()
        r = subprocess.run([sys.executable, __file__, str(T)], env=env, capture_output=True, text=True,
                           preexec_fn=lambda cpus=cpus: os.sched_setaffinity(0, cpus))
        assert r.returncode == 0, r.stderr[-3000:]
        got[T] = json.loads(r.stdout.splitlines()[-1])
        diff = [c for c in got[1] if got[T][c] != got[1][c]]
        print(f"    T={T} on {len(cpus)} CPUs: {len(got[T])} cases, {time.perf_counter() - t:.1f} s, differ from T=1: {diff}")
    assert all(got[T] == got[1] for T in got)


def _lib():
    L = ctypes.CDLL(os.path.join(HERE, "..", "build", "libhooks.so"))
    L.t_mxcsr.restype = ctypes.c_uint
    L.t_mxcsr.argtypes = [ctypes.c_int]
    return L


def test_ftz_caller_gets_the_same_bits_and_its_mxcsr_back():
    import eca_pca

    if not _have_data():
        print("    skipped: no data")
        return
    X = _rows(sp.load_npz(f"{DATA}/lymph_X.npz").tocsr(), 5000)
    hvg = np.ones(X.shape[1], bool)
    want = [eca_pca.pca(X, hvg, 30, num_threads=4), eca_pca.pca(X[:200], hvg, 30, num_threads=4)]
    L = _lib()
    old = L.t_mxcsr(0x9FC0)  # FTZ | DAZ, all exceptions masked
    try:
        got = [eca_pca.pca(X, hvg, 30, num_threads=4), eca_pca.pca(X[:200], hvg, 30, num_threads=4)]
        after = L.t_mxcsr(-1)
    finally:
        L.t_mxcsr(old)
    print(f"    MXCSR before 0x{old:x}, set 0x9fc0, after the calls 0x{after:x}")
    assert after == 0x9FC0 and all(np.array_equal(a, b) for a, b in zip(got, want))


def test_blas_thread_race_fails_or_keeps_the_bits():
    from threadpoolctl import threadpool_limits

    import eca_pca

    if not _have_data():
        print("    skipped: no data")
        return
    X = _rows(sp.load_npz(f"{DATA}/lymph_X.npz").tocsr(), 5000)
    hvg = np.ones(X.shape[1], bool)
    want = eca_pca.pca(X, hvg, 30, num_threads=4)
    stop = threading.Event()

    def toggle():
        while not stop.is_set():
            with threadpool_limits(4, user_api="blas"):
                time.sleep(0.0005)
            time.sleep(0.0005)

    th = threading.Thread(target=toggle)
    th.start()
    same = failed = 0
    try:
        for _ in range(30):
            try:
                same += np.array_equal(eca_pca.pca(X, hvg, 30, num_threads=4), want)
            except RuntimeError as e:
                assert "thread count" in str(e), e
                failed += 1
    finally:
        stop.set()
        th.join()
    print(f"    30 calls while another thread toggles OpenBLAS to 4 threads: {same} same bits, {failed} RuntimeError")
    assert same + failed == 30


if __name__ == "__main__":
    _child(int(sys.argv[1]))
