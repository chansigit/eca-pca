"""Standalone check of libeca_pca_gpu.so (DESIGN v2 §8 M2, before the package calls it): the GPU engine on the Xh that
the CPU engine's K1 makes (tests/hooks.cpp t_prep), through ctypes.
  acc [CASE ...]        R2 and R1 (tests/acc/spec.py, against 0.0.2's baseline_002.json) on the pca cases
  det CASE K            5 runs identical, and K1 on 1/2/4/8 threads gives the same input and output; prints the sha256
  speed CASE K [TILE]   warm time, median of 5 after one warm-up, with Xh in pageable and in pinned host memory
                        (epg_host_alloc: as K1 will write it); TILE stacks Xh TILE times (Lymph x 8 = 981,560 rows)
  cold CASE K           a new process: dlopen, first call, warm call (data and K1 before the dlopen)
Needs build/libeca_pca_gpu.so (tools/build-gpu.sh), build/libhooks.so (tools/build-dev.sh), $ECA_PCA_REFS.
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
from test_prep import PCA, prep  # noqa: E402

REFS = os.environ.get("ECA_PCA_REFS", "/scratch/users/chensj16/eca-pca-dev/m1/refs")
P, I64 = ctypes.c_void_p, ctypes.c_int64
_L = None


def lib():
    global _L
    if _L is None:
        _L = ctypes.CDLL(os.environ.get("ECA_PCA_GPU_LIB", os.path.join(ROOT, "build", "libeca_pca_gpu.so")))
        _L.epg_pca.argtypes = [
            I64,
            I64,
            P,
            P,
            P,
            P,
            P,
            ctypes.c_int,
            P,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        _L.epg_host_alloc.restype, _L.epg_host_alloc.argtypes = P, [I64]
        _L.epg_host_free.argtypes = [P]
        _L.epg_device_memory.restype = I64
        _L.epg_bytes.restype, _L.epg_bytes.argtypes = I64, [I64, I64, I64, ctypes.c_int]
    return _L


def xh(name, threads=4):
    """the case's X, and the Xh (CSR: int64 ptr, u16 idx, float32 val), mu and column counts that K1 makes for pca"""
    z = np.load(f"{REFS}/{name}.npz")
    X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    rc, H, mu, _, _, err = prep(X, np.ones(X.shape[1], bool), PCA, threads)
    assert rc == 0, err
    cnt = np.bincount(H.indices, minlength=X.shape[1]).astype(np.int64)
    return z, X, (np.ascontiguousarray(H.indptr, np.int64), H.indices.astype(np.uint16), H.data, mu, cnt)


def run(arrs, n, g, k):
    ptr, idx, val, mu, cnt = arrs
    out = np.empty((n, k), np.float32)
    err = ctypes.create_string_buffer(256)
    if lib().epg_pca(
        n,
        g,
        ptr.ctypes.data,
        idx.ctypes.data,
        val.ctypes.data,
        mu.ctypes.data,
        cnt.ctypes.data,
        k,
        out.ctypes.data,
        err,
        256,
    ):
        raise RuntimeError(err.value.decode())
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
    ins = {}
    for T in (1, 2, 4, 8):
        a = xh(name, T)[2]
        ins[T] = (sha(*a), sha(run(a, n, g, k)))
    print(
        f"det {name} k{k}: 5 runs identical {same}; K1 threads -> (input, output) sha {ins}; "
        f"sha {sha(outs[0])}",
        flush=True,
    )


def speed(name, k, tile=1):
    z, X, (ptr, idx, val, mu, cnt) = xh(name)
    n, g = X.shape
    if tile > 1:
        nnz = int(ptr[-1])
        ptr = np.concatenate(
            [ptr[:-1] + t * nnz for t in range(tile)] + [[tile * nnz]]
        ).astype(np.int64)
        idx, val, n, cnt = np.tile(idx, tile), np.tile(val, tile), n * tile, cnt * tile
    keep = []
    res = {}
    for how, arrs in (
        ("pageable", (ptr, idx, val, mu, cnt)),
        ("pinned", (pinned(ptr, keep), pinned(idx, keep), pinned(val, keep), mu, cnt)),
    ):
        run(arrs, n, g, k)
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            S = run(arrs, n, g, k)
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
