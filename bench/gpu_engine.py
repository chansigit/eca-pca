"""Standalone check of libeca_pca_gpu.so through ctypes (epg_pca2): the GPU engine on a case's raw X with every gene
kept (one run: what K1's selection hands over), the gene statistics and Xh on the GPU.
  acc [CASE ...]        R2 and R1 (tests/acc/spec.py, against 0.0.2's baseline_002.json) on the pca cases
  det CASE K            5 runs identical; prints the sha256 (thread counts: the package's vcheck det)
  speed CASE K [TILE]   warm time, median of 5 after one warm-up, with the input in pageable and in pinned host memory
                        (epg_host_alloc, lent: as K1 stages it); TILE stacks X TILE times (Lymph x 8 = 981,560 rows)
  cold CASE K           a new process: dlopen, first call, warm call (data before the dlopen)
Needs build/libeca_pca_gpu.so (tools/build-gpu.sh), $ECA_PCA_REFS.
ECA_PCA_PROFILE=1 prints the engine's phases."""

import ctypes
import hashlib
import json
import os
import statistics
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "tests"), os.path.join(ROOT, "tests", "acc")]
import spec  # noqa: E402

REFS = os.environ.get("ECA_PCA_REFS", "/scratch/users/chensj16/eca-pca-dev/m1/refs")
P, I64 = ctypes.c_void_p, ctypes.c_int64
_L = None


def lib():
    global _L
    if _L is None:
        _L = ctypes.CDLL(os.environ.get("ECA_PCA_GPU_LIB", os.path.join(ROOT, "build", "libeca_pca_gpu.so")))
        i = ctypes.c_int
        _L.epg_pca2.argtypes = [I64, I64, P, I64, P, P, P, i, i, i, P, i, ctypes.c_char_p, i]
        _L.epg_host_alloc.restype, _L.epg_host_alloc.argtypes = P, [I64]
        _L.epg_host_free.argtypes = [P]
        _L.epg_device_memory.restype = I64
        _L.epg_bytes.restype, _L.epg_bytes.argtypes = I64, [I64, I64, I64, ctypes.c_int, ctypes.c_int]
    return _L


def xh(name):
    """the case's X, and what K1's selection hands the GPU with every gene kept: int64 ptr, u16 idx, the raw values"""
    z = np.load(f"{REFS}/{name}.npz")
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    return z, X, (np.ascontiguousarray(X.indptr, np.int64), X.indices.astype(np.uint16), np.ascontiguousarray(X.data))


def run(arrs, n, g, k, lent=False):
    ptr, idx, val = arrs
    runs = np.array([0, 0, len(idx)], np.int64)  # one block: staging offset, compact offset, entries
    out = np.empty((n, k), np.float32)
    err = ctypes.create_string_buffer(256)
    rc = lib().epg_pca2(n, g, ptr.ctypes.data, 1, runs.ctypes.data, idx.ctypes.data, val.ctypes.data,
                        val.dtype == np.float64, lent, k, out.ctypes.data, 0, err, 256)
    if rc:
        raise RuntimeError(f"rc {rc}: {err.value.decode()}")
    return out


def pinned(a, keep):
    """a copy of a in page-locked memory from epg_host_alloc"""
    p = lib().epg_host_alloc(max(a.nbytes, 1))
    assert p
    keep.append(p)
    b = np.frombuffer((ctypes.c_char * a.nbytes).from_address(p), a.dtype)
    b[:] = a
    return b


def sha(*a):
    h = hashlib.sha256()
    for x in a:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()[:16]


def acc(names):
    base = json.load(open(os.path.join(ROOT, "tests", "acc", "baseline_002.json")))
    keys = [
        key
        for key in base
        if key.split("/")[1] == "pca" and (not names or key.split("/")[0] in names)
    ]
    bad = []
    for name in sorted({key.split("/")[0] for key in keys}):
        z, X, arrs = xh(name)
        n, g = X.shape
        A, mu = spec.operator(X, "pca")
        for key in sorted(
            (key for key in keys if key.startswith(name + "/")),
            key=lambda s: int(s.split("/")[2]),
        ):
            k = int(key.split("/")[2])
            if 2 * (k + 16) > g:
                print(f"    {key:<26} skipped: g {g} < 2 (k + 16)", flush=True)
                continue
            t = time.perf_counter()
            S = run(arrs, n, g, k)
            t = time.perf_counter() - t
            m = spec.measure(S, A, mu, z["lam_pca"], z["S_pca"])
            b = base[key]
            ok1 = spec.r1(m, b)
            print(
                f"    {key:<26} n {n} nnz {len(arrs[1])}: P {m['P']:.2e} (tol {m['P_tol']:.1e}, 0.0.2 {b['P']:.1e}) "
                f"rho {m['rho']:.2e} (0.0.2 {b['rho']:.1e}) theta {m['theta']:.0e} lam {m['lam']:.0e} "
                f"orth {m['orth']:.0e} kNN {m['knn']:.4f} (0.0.2 {b['knn']:.4f}) sign {m['sign']:.2f} {t:.2f}s: "
                f"R2 {'ok' if m['R2'] else 'FAIL'}, R1 {'ok' if ok1 else 'FAIL'}",
                flush=True,
            )
            if not (m["R2"] and ok1):
                bad.append(key)
    print("acc:", "all pass" if not bad else f"FAIL {bad}", flush=True)


def det(name, k):
    z, X, arrs = xh(name)
    n, g = X.shape
    outs = [run(arrs, n, g, k) for _ in range(5)]
    same = all(np.array_equal(outs[0], o) for o in outs[1:])
    print(f"det {name} k{k}: 5 runs identical {same}; sha {sha(outs[0])}", flush=True)


def speed(name, k, tile=1):
    z, X, (ptr, idx, val) = xh(name)
    n, g = X.shape
    if tile > 1:
        nnz = int(ptr[-1])
        ptr = np.concatenate(
            [ptr[:-1] + t * nnz for t in range(tile)] + [[tile * nnz]]
        ).astype(np.int64)
        idx, val, n = np.tile(idx, tile), np.tile(val, tile), n * tile
    keep = []
    res = {}
    for how, arrs, lent in (
        ("pageable", (ptr, idx, val), False),
        ("pinned", (ptr, pinned(idx, keep), pinned(val, keep)), True),
    ):
        run(arrs, n, g, k, lent)
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            S = run(arrs, n, g, k, lent)
            ts.append(time.perf_counter() - t)
        res[how] = (statistics.median(ts), min(ts), sha(S))
    for p in keep:
        lib().epg_host_free(p)
    print(
        f"speed {name} x{tile} n {n} g {g} nnz {len(idx)} k{k}: "
        + ", ".join(
            f"{how} median {1e3 * a:.1f} ms (min {1e3 * b:.1f}, sha {s})"
            for how, (a, b, s) in res.items()
        ),
        flush=True,
    )


def cold(name, k):
    z, X, arrs = xh(name)
    n, g = X.shape
    t = time.perf_counter()
    lib()
    t_load = time.perf_counter() - t
    t = time.perf_counter()
    S = run(arrs, n, g, k)
    t_first = time.perf_counter() - t
    t = time.perf_counter()
    run(arrs, n, g, k)
    t_warm = time.perf_counter() - t
    print(
        f"cold {name} k{k}: dlopen {1e3 * t_load:.1f} ms, first call {1e3 * t_first:.1f} ms, warm {1e3 * t_warm:.1f} "
        f"ms: first - warm + dlopen = {1e3 * (t_first - t_warm + t_load):.1f} ms; sha {sha(S)}",
        flush=True,
    )


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "acc":
        acc(args)
    elif what == "det":
        det(args[0], int(args[1]))
    elif what == "speed":
        speed(args[0], int(args[1]), int(args[2]) if len(args) > 2 else 1)
    elif what == "cold":
        cold(args[0], int(args[1]))
