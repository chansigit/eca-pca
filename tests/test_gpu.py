"""The GPU route of pca_gpu (DESIGN v2 §5, §7.1 GPU), forced onto the GPU for small inputs by ECA_PCA_NNZ_GPU=1:
against the fp64 SVD with signs (rule A), the same bits for num_threads 1/2/4/8 and run to run, rank < k + 16, no
signal. Without a usable GPU the route falls back to the CPU, and then pca_gpu must give pca's bits; with a GPU device
present (/dev/nvidiactl) and the route still on the CPU, the tests fail. Always: import eca_pca and calls that stay on
the CPU do not load CUDA."""

import hashlib
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_edge import check, rank_deficient  # noqa: E402
from test_solver import _lognorm_counts, _procrustes, _rule_a, _scaled, _signed_ref  # noqa: E402

import eca_pca  # noqa: E402


def _routed(f, **env):
    """f() with ECA_PCA_PROFILE on and env set for the call: (result, the route pca_gpu took, "none" if no route)"""
    old = {k: os.environ.get(k) for k in ("ECA_PCA_PROFILE", *env)}
    os.environ.update(ECA_PCA_PROFILE="1", **env)
    with tempfile.TemporaryFile() as tf:
        fd = os.dup(2)
        os.dup2(tf.fileno(), 2)
        try:
            out = f()
        finally:
            os.dup2(fd, 2)
            os.close(fd)
            for k, v in old.items():
                if v is None:
                    del os.environ[k]
                else:
                    os.environ[k] = v
        tf.seek(0)
        log = tf.read().decode()
    m = re.search(r"route +(.*) \((?:nnz|device input)", log)
    return out, m[1] if m else "none"


def _forced(f):
    """f() with the GPU threshold at 1 nonzero: (result, the route it took)"""
    return _routed(f, ECA_PCA_NNZ_GPU="1")


def _pca_gpu(X, k, T=4):
    return eca_pca.pca_gpu(X, np.ones(X.shape[1], bool), k, num_threads=T)


def _on_gpu(route):
    """True if the call ran on the GPU; False (and a message) if it fell back where no GPU is usable"""
    if route == "gpu":
        return True
    assert not os.path.exists("/dev/nvidiactl"), (
        f"a GPU is present, pca_gpu stayed on the CPU: {route}"
    )
    print(f"    no GPU ({route}): pca_gpu is pca")
    return False


def test_import_and_cpu_calls_do_not_load_cuda():
    code = (
        "import numpy as np, scipy.sparse as sp, eca_pca\n"
        "X = sp.random(3000, 400, density=0.05, format='csr', random_state=0, dtype=np.float32)\n"
        "eca_pca.pca_gpu(X, np.ones(400, bool), 10); eca_pca.pca(X, np.ones(400, bool), 10)\n"
        "m = open('/proc/self/maps').read()\n"
        "bad = [s for s in ('libcuda', 'libcublas', 'libcusolver', 'libeca_pca_gpu') if s in m]\n"
        "assert not bad, bad\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env={**os.environ, "ECA_PCA_NNZ_GPU": "10000000"},
    )


def test_no_driver_loads_no_cuda():
    """without NVIDIA device nodes, a call routed to the GPU stays on the CPU without loading ~1 GB of CUDA libraries
    (verify-020 minor: +0.8-2.8 s per process)"""
    if os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/dxg"):
        return
    code = (
        "import numpy as np, scipy.sparse as sp, eca_pca\n"
        "X = sp.random(3000, 400, density=0.05, format='csr', random_state=0, dtype=np.float32)\n"
        "h = np.ones(400, bool)\n"
        "assert np.array_equal(eca_pca.pca_gpu(X, h, 10), eca_pca.pca(X, h, 10))\n"
        "m = open('/proc/self/maps').read()\n"
        "bad = [s for s in ('libcuda', 'libcublas', 'libcusolver', 'libeca_pca_gpu') if s in m]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "ECA_PCA_NNZ_GPU": "1", "ECA_PCA_PROFILE": "1"},
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "route    no NVIDIA driver" in r.stderr, r.stderr[-2000:]


def test_gpu_matches_svd():
    """the GPU route on two gene-space shapes, k 10 / 30: Procrustes <= 1e-5 against the fp64 SVD, rule A on every
    column, separated columns the SVD's with their signs (cos >= 0.999, as test_routes_match_svd); the same bits for
    num_threads 1/2/4/8 and three runs"""
    for n, g in ((3000, 400), (8000, 400)):
        X = sp.csr_matrix(_lognorm_counts(n, g, n + g))
        Z = _scaled(X.toarray())
        R, lam = _signed_ref(Z)
        for k in (10, 30):
            S1, route = _forced(lambda: _pca_gpu(X, k, 1))
            if not _on_gpu(route):
                assert np.array_equal(
                    S1, eca_pca.pca(X, np.ones(g, bool), k, num_threads=1)
                )
                continue
            for T in (2, 4, 8, 8, 8):
                assert np.array_equal(_forced(lambda: _pca_gpu(X, k, T))[0], S1), (
                    n,
                    k,
                    T,
                )
            S = S1.astype(np.float64)
            e = _procrustes(S, R[:, :k])
            judged, bad = _rule_a(S, Z)
            d = lam[:k] - lam[1 : k + 1]
            sep = np.flatnonzero(np.minimum(d, np.r_[np.inf, d[:-1]]) >= 1e-3 * lam[0])
            cos = (
                (S[:, sep] * R[:, sep]).sum(0)
                / np.linalg.norm(S[:, sep], axis=0)
                / np.linalg.norm(R[:, sep], axis=0)
            )
            print(
                f"    gpu n {n} g {g} k {k}: Procrustes {e:.1e}; rule A on {judged}, broken on {bad}; signed cos >= "
                f"{cos.min():.6f} on the {len(sep)} separated columns"
            )
            assert np.isfinite(S).all() and e <= 1e-5, (n, k, e)
            assert judged == k and not bad and (cos >= 0.999).all(), (
                n,
                k,
                judged,
                bad,
                cos,
            )


def test_gpu_rank_below_k_and_no_signal():
    """rank 20 < k = 30 < k + 16 (test_edge's gene-space input): no NaN, the columns past the rank 0, the first 20
    through R2; all-zero HVGs give zeros"""
    n, r, g, k = rank_deficient()["gene"]
    X = rank_deficient("gene")
    S, route = _forced(lambda: _pca_gpu(X, k))
    if _on_gpu(route):
        assert np.isfinite(S).all() and not S[:, r:].any()
        check(S, X, "pca", knn=False, r=r)  # identical empty cells: kNN15 has ties (as test_edge)
    else:
        assert np.array_equal(S, eca_pca.pca(X, np.ones(g, bool), k, num_threads=4))
    Z = sp.csr_matrix((5000, 400), dtype=np.float32)
    assert not _forced(lambda: _pca_gpu(Z, 30))[0].any()



def test_cusolver_only_for_fallbacks():
    """cuSOLVER (and its cuSPARSE, nvJitLink) is loaded only by a call that falls back to it (0.1.8: ~300 ms of a
    fresh container's first call): a full-rank call maps none of it (Volta excepted: its Choleskys are cuSOLVER's), a
    rank 20 < k + 16 call takes ssyevdx and then maps it, and its result is test_gpu_rank_below_k_and_no_signal's"""
    if not os.path.exists("/dev/nvidiactl"):
        return
    n, r, g, k = rank_deficient()["gene"]
    code = (
        "import os, sys, numpy as np, scipy.sparse as sp, eca_pca\n"
        f"sys.path.insert(0, {HERE!r})\n"
        "from test_edge import rank_deficient\n"
        "from test_solver import _lognorm_counts\n"
        "maps = lambda: 'libcusolver' in open('/proc/self/maps').read()\n"
        "X = sp.csr_matrix(_lognorm_counts(8000, 400, 8400))\n"
        "eca_pca.pca_gpu(X, np.ones(400, bool), 10, num_threads=4)\n"
        "print('full rank:', maps(), flush=True)\n"
        f"S = eca_pca.pca_gpu(rank_deficient('gene'), np.ones({g}, bool), {k}, num_threads=4)\n"
        f"print('rank deficient:', maps(), np.isfinite(S).all() and not S[:, {r}:].any(), flush=True)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "ECA_PCA_NNZ_GPU": "1", "ECA_PCA_PROFILE": "1"},
    )
    assert res.returncode == 0, res.stderr[-3000:]
    if "route    gpu" not in res.stderr:  # exclusive-process GPU held by this process (the suite): run it alone
        print("    the child could not have the GPU: not checked here")
        return
    cc = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.split()
    volta = bool(cc) and cc[0].startswith("7.0")
    print(f"    {res.stdout.strip()} (Volta: {volta})")
    assert ("full rank: True" if volta else "full rank: False") in res.stdout, res.stdout
    assert "rank deficient: True True" in res.stdout, res.stdout
    assert "ssyevdx" in res.stderr, res.stderr[-3000:]

def test_gpu_held_by_another_process():
    """a child process while this one holds the GPU: in exclusive-process mode (Sherlock's GPUs) the child cannot get
    the device and runs on the CPU with pca's bits; otherwise it runs on the GPU with this process's bits. Never an
    error (job 54896849: test_threads' children raised "CUDA-capable device(s) is/are busy or unavailable")."""
    X = sp.csr_matrix(_lognorm_counts(3000, 400, 1))
    S, route = _forced(lambda: _pca_gpu(X, 10))
    if not _on_gpu(route):
        return
    code = (
        "import hashlib, os, sys, numpy as np, scipy.sparse as sp, eca_pca\n"
        f"sys.path.insert(0, {HERE!r})\n"
        "from test_solver import _lognorm_counts\n"
        "X = sp.csr_matrix(_lognorm_counts(3000, 400, 1)); h = np.ones(400, bool)\n"
        "c = eca_pca.pca(X, h, 10, num_threads=4)\n"
        "os.environ['ECA_PCA_NNZ_GPU'] = '1'\n"
        "g = eca_pca.pca_gpu(X, h, 10, num_threads=4)\n"
        "print(hashlib.sha256(g.tobytes()).hexdigest(), hashlib.sha256(c.tobytes()).hexdigest())\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "ECA_PCA_PROFILE": "1"})
    assert r.returncode == 0, r.stderr[-2000:]
    g, c = r.stdout.split()
    print(f"    child: {re.search(r'route +(.*) [(]nnz', r.stderr)[1]}")
    assert g in (hashlib.sha256(S.tobytes()).hexdigest(), c), (g, c)


def test_forked_child_runs_on_the_cpu():
    """a fork()ed child of a process that used the GPU (multiprocessing's default start method on Linux) cannot use
    CUDA: its pca_gpu runs on the CPU with pca's bits instead of raising (verify-m2 job 54903692: RuntimeError
    "cudaMalloc(...): initialization error"; 0.1.0 returned a result)"""
    X = sp.csr_matrix(_lognorm_counts(3000, 400, 1))
    if not _on_gpu(_forced(lambda: _pca_gpu(X, 10))[1]):
        return
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            S, route = _forced(lambda: _pca_gpu(X, 10))
            msg = f"{hashlib.sha256(S.tobytes()).hexdigest()} {route}"
        except BaseException as e:
            msg = f"raised {e!r}"
        os.write(w, msg.encode())
        os._exit(0)
    os.close(w)
    with os.fdopen(r) as f:
        msg = f.read()
    os.waitpid(pid, 0)
    print(f"    child: {msg}")
    c = hashlib.sha256(eca_pca.pca(X, np.ones(400, bool), 10, num_threads=4).tobytes()).hexdigest()
    assert msg.startswith(c) and "fork" in msg, (msg, c)


def test_device_memory_held_in_this_process():
    """most of the device memory held by a cupy pool of this process (ECA-RSI's GPU worker runs rapids-singlecell and
    harmony with cupy / RMM pools next to pca_gpu): pca_gpu runs on the CPU with pca's bits instead of raising out of
    memory; once the pool lets the memory go, on the GPU again with the bits it had before (verify-m2 minor 3). In this
    process: in exclusive-process mode a child could not use the device at all."""
    X = sp.csr_matrix(_lognorm_counts(3000, 2000, 2))
    A, ra = _forced(lambda: _pca_gpu(X, 30))
    if not _on_gpu(ra):
        return
    import cupy as cp

    pool = cp.get_default_memory_pool()
    held, free = [], cp.cuda.runtime.memGetInfo()[0]
    try:
        while free >= 64 << 20:
            held.append(cp.empty(min(free - (32 << 20), 1 << 30), cp.uint8))
            free = cp.cuda.runtime.memGetInfo()[0]
        del held  # the arrays are gone, the pool keeps their memory
        B, rb = _forced(lambda: _pca_gpu(X, 30))
    finally:
        held = None
        pool.free_all_blocks()
    C, rc = _forced(lambda: _pca_gpu(X, 30))
    print(f"    {free >> 20} MiB left free: {rb}; released: {rc}")
    assert rb.startswith("not enough free device memory"), rb
    assert np.array_equal(B, eca_pca.pca(X, np.ones(2000, bool), 30, num_threads=4))
    assert rc == "gpu" and np.array_equal(C, A), rc


def test_device_input():
    """X as cupy's CSR in device memory (rapids-singlecell's layout): the bits of pca_gpu on the host copy, as a cupy
    array, with an HVG mask (numpy or cupy), float32 or float64 values, explicit zeros, rows out of order (summed by
    the caller); below NNZ_GPU the CPU's bits, as a cupy array; NaN raises ValueError"""
    if not os.path.exists("/dev/nvidiactl"):
        return
    import cupy as cp
    import cupyx.scipy.sparse as csp

    X = sp.csr_matrix(_lognorm_counts(3000, 400, 7), dtype=np.float32)
    X.data[::9] = 0  # explicit zeros: dropped on both routes
    h = np.ones(400, bool)
    h[::3] = False
    k = 20
    for Xh in (X, X.astype(np.float64)):
        A, ra = _forced(lambda: eca_pca.pca_gpu(Xh, h, k, num_threads=4))
        assert _on_gpu(ra)
        B, rb = _forced(lambda: eca_pca.pca_gpu(csp.csr_matrix(Xh), cp.asarray(h), k))
        assert rb == "gpu" and isinstance(B, cp.ndarray) and B.dtype == np.float32, (rb, type(B))
        assert np.array_equal(B.get(), A), Xh.dtype
    ind, dat = X.indices.copy(), X.data.copy()
    for r in range(0, X.shape[0], 7):  # every 7th row reversed
        a, b = X.indptr[r], X.indptr[r + 1]
        ind[a:b], dat[a:b] = ind[a:b][::-1], dat[a:b][::-1]
    U = csp.csr_matrix((cp.asarray(dat), cp.asarray(ind), cp.asarray(X.indptr)), shape=X.shape)
    A = _forced(lambda: eca_pca.pca_gpu(X, h, k))[0]
    assert np.array_equal(_forced(lambda: eca_pca.pca_gpu(U, h, k))[0].get(), A)
    C, rc = _routed(lambda: eca_pca.pca_gpu(csp.csr_matrix(X), h, k, num_threads=4), ECA_PCA_NNZ_GPU="3000000")
    assert rc == "nnz < NNZ_GPU" and isinstance(C, cp.ndarray), rc
    assert np.array_equal(C.get(), eca_pca.pca(X, h, k, num_threads=4))
    # the device memory held by cupy's pool (rapids-singlecell's state after its own steps): the engine takes its memory
    # from that pool, so the call stays on the GPU, with the same bits
    pool, held = cp.get_default_memory_pool(), []
    Xd = csp.csr_matrix(X)
    try:
        free = cp.cuda.runtime.memGetInfo()[0]
        while free >= 64 << 20:
            held.append(cp.empty(min(free - (32 << 20), 1 << 30), cp.uint8))
            free = cp.cuda.runtime.memGetInfo()[0]
        held = None  # cached in the pool, not free
        D, rd = _forced(lambda: eca_pca.pca_gpu(Xd, h, k))
    finally:
        held = None
        pool.free_all_blocks()
    print(f"    device input, {free >> 20} MiB free outside cupy's pool: {rd}")
    assert rd == "gpu" and np.array_equal(D.get(), A), rd
    Xn = X.copy()
    Xn.data[5] = np.nan
    try:
        _forced(lambda: eca_pca.pca_gpu(csp.csr_matrix(Xn), h, k))
        raise AssertionError("NaN accepted")
    except ValueError as e:
        assert "NaN" in str(e), e
