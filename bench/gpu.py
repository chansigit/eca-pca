"""pca_gpu through the package, on a GPU node (DESIGN v2 §8 M2 exit table). Warm times: median (and min) of 5 after
one warm-up call; the phases (ECA_PCA_PROFILE) from one more call. Threads: $T (default 8).
  speed CASE K [TILE]  pca_gpu and pca end to end. CASE: a $ECA_PCA_REFS case, or "full" (the Lymph_Node X, 42,128
                       genes, K1 selects its 3,000 HVGs); TILE stacks the rows TILE times (lymph x 8 = 981,560 rows)
  det CASE K           5 runs identical, num_threads 1/2/4/8 identical; the sha256 (and the CPU route's)
  cold CASE K          this new process: import eca_pca, first pca_gpu, warm pca_gpu; CUDA not loaded by the import
  calib CASE K T..     NNZ_GPU: row subsets of CASE, pca (CPU) against pca_gpu sent to the GPU, at each T"""

import hashlib
import os
import statistics
import sys
import time

import numpy as np
import scipy.sparse as sp

REFS = os.environ.get("ECA_PCA_REFS", "/scratch/users/chensj16/eca-pca-dev/m1/refs")
FULL = (
    "/scratch/groups/lei/chensj16/eca/pool/requests/Lymph_Node-ts-202610-3ed3854f20cb7889f84e.compute-"
    "f6dc2cafd724fd60/9c57385bc8154b2ea4c6359a22f90d05/outputs/integrated.h5ad"
)
T = int(os.environ.get("T", "8"))


def load(name, tile=1):
    if name == "full":
        import h5py

        with h5py.File(FULL, "r") as f:
            g = f["X"]
            X = sp.csr_matrix(
                (g["data"][:], g["indices"][:], g["indptr"][:]),
                shape=tuple(g.attrs["shape"]),
            )
            hvg = f["var"]["highly_variable"][:].astype(bool)
    else:
        z = np.load(f"{REFS}/{name}.npz")
        X = sp.csr_matrix(
            (z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])
        )
        hvg = np.ones(X.shape[1], bool)
    if tile > 1:
        X = sp.vstack([X] * tile, format="csr")
    return X, hvg


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def timed(f, reps=5):
    f()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        S = f()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts), min(ts), S


def profiled(f):
    os.environ["ECA_PCA_PROFILE"] = "1"
    f()
    sys.stderr.flush()
    del os.environ["ECA_PCA_PROFILE"]


def speed(name, k, tile=1):
    X, hvg = load(name, tile)
    import eca_pca

    res = []
    for f in (eca_pca.pca_gpu, eca_pca.pca):
        med, mn, S = timed(lambda: f(X, hvg, k, num_threads=T))
        res.append(
            f"{f.__name__} median {1e3 * med:.1f} ms (min {1e3 * mn:.1f}, sha {sha(S)})"
        )
    print(
        f"speed {name} x{tile} n {X.shape[0]} G {X.shape[1]} nnz {X.nnz} k{k} T{T}: "
        + ", ".join(res),
        flush=True,
    )
    profiled(lambda: eca_pca.pca_gpu(X, hvg, k, num_threads=T))


def det(name, k):
    X, hvg = load(name)
    import eca_pca

    outs = [eca_pca.pca_gpu(X, hvg, k, num_threads=4) for _ in range(5)]
    same = all(np.array_equal(outs[0], o) for o in outs[1:])
    th = {t: sha(eca_pca.pca_gpu(X, hvg, k, num_threads=t)) for t in (1, 2, 4, 8)}
    cpu = sha(eca_pca.pca(X, hvg, k, num_threads=4))
    print(
        f"det {name} k{k}: 5 runs identical {same}; threads {th}; sha {sha(outs[0])} (CPU route {cpu})",
        flush=True,
    )


def cold(name, k):
    X, hvg = load(name)
    t = time.perf_counter()
    import eca_pca

    t_import = time.perf_counter() - t
    maps = open("/proc/self/maps").read()
    cuda = [
        s
        for s in ("libcuda", "libcublas", "libcusolver", "libeca_pca_gpu")
        if s in maps
    ]
    t = time.perf_counter()
    S = eca_pca.pca_gpu(X, hvg, k, num_threads=T)
    t_first = time.perf_counter() - t
    t = time.perf_counter()
    eca_pca.pca_gpu(X, hvg, k, num_threads=T)
    t_warm = time.perf_counter() - t
    print(
        f"cold {name} k{k} T{T}: import {1e3 * t_import:.1f} ms (CUDA loaded by it: {cuda}), first call "
        f"{1e3 * t_first:.1f} ms, warm {1e3 * t_warm:.1f} ms: first - warm = {1e3 * (t_first - t_warm):.1f} ms; "
        f"sha {sha(S)}",
        flush=True,
    )


def calib(name, k, threads):
    L, hvg = load(name)
    import eca_pca

    rng = np.random.default_rng(0)
    for n in (5000, 10000, 14000, 17000, 20000, 25000, 30000, 40000, 60000):
        if n > L.shape[0]:
            break
        X = L[np.sort(rng.choice(L.shape[0], n, replace=False))]
        for t in threads:
            cpu = timed(lambda: eca_pca.pca(X, hvg, k, num_threads=t))
            os.environ["ECA_PCA_NNZ_GPU"] = "1"
            gpu = timed(lambda: eca_pca.pca_gpu(X, hvg, k, num_threads=t))
            del os.environ["ECA_PCA_NNZ_GPU"]
            print(
                f"calib {name} n {n} nnz {X.nnz} k{k} T{t}: cpu {1e3 * cpu[0]:.1f} ms, gpu {1e3 * gpu[0]:.1f} ms, "
                f"gpu/cpu {gpu[0] / cpu[0]:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    what, a = sys.argv[1], sys.argv[2:]
    if what == "speed":
        speed(a[0], int(a[1]), int(a[2]) if len(a) > 2 else 1)
    elif what == "det":
        det(a[0], int(a[1]))
    elif what == "cold":
        cold(a[0], int(a[1]))
    elif what == "calib":
        calib(a[0], int(a[1]), [int(t) for t in a[2:]])
