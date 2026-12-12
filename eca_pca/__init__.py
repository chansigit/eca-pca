"""eca-pca: the PCA of ECA-RSI (owner 2026-12-05: "我希望我们自己接管PCA").

    pca(X, hvg, n_comps)        X log-normalised cells x genes (counts per 10,000, log1p; computed once by the caller
                                and reused); the hvg genes scaled (ddof=1) and clipped at SCALE_MAX, then the PCA:
                                scanpy's scale(max_value=10) and pca on X[:, hvg]
    pca_gpu(...)                the same, on the GPU when the input is large enough and a device is usable; X may
                                also be a cupyx.scipy.sparse matrix in device memory (then the scores are cupy's)
    pcs(X, n_comps, scale)      the centred PCA of a cells x genes matrix X, each gene scaled to unit variance with scale

All return float32, cells x n_comps, the same bits for any num_threads (default: the CPUs of the process's affinity
mask, which is left as found). X: a scipy sparse matrix or array (CSR is used as it is, others through .tocsr()) or
anything numpy.asarray takes; float32 or float64 values are used as they are, others become float64. Imports numpy
only (scipy only for dense input).

How the bits stay the same for any thread count (DESIGN v2 §1.4): the engine (src/engine.cpp) splits work by the shape
only and adds partial results in a fixed order; numpy's OpenBLAS runs single-threaded during a call. That setting is
process-wide, so calls are serialised by a lock, and a call fails with RuntimeError if another thread changes it
meanwhile (threadpoolctl). This module does no floating-point linear algebra (numpy's would follow
OPENBLAS_NUM_THREADS): conversion only."""

import os
import threading
import warnings

import numpy as np

__version__ = "0.1.12"
SCALE_MAX = 10.0
_PCA, _PCS_SCALE, _PCS, _PCA_GPU = 0, 1, 2, 3
_lock = threading.Lock()  # one call at a time: OpenBLAS's thread count, pinned to 1 for a call, is process-wide


def _new_lock():  # a fork() while another thread is in a call gives the child the lock held, with no thread to free it
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_new_lock)

_mask = os.sched_getaffinity(
    0
)  # libgomp, if loaded with OMP_PROC_BIND set, pins this thread: put the mask back
try:  # the engine built for x86-64-v4: its import refuses a CPU without AVX512-FP16 (Sapphire Rapids and later)
    from . import _core_v4 as _core
except ImportError:
    from . import _core  # noqa: E402

if os.sched_getaffinity(0) != _mask:
    os.sched_setaffinity(0, _mask)


def _csr(X):
    """X as CSR (scipy sparse by duck typing; no copy when it is CSR already). The engine checks that it is
    canonical (each row's indices strictly increasing) while it reads it."""
    if getattr(X, "format", None) == "csr":
        return X
    if hasattr(X, "tocsr"):
        return X.tocsr()
    import scipy.sparse as sp

    A = np.asarray(X)
    if A.ndim != 2:
        raise ValueError(f"X must be 2-D (cells x genes), not of shape {A.shape}")
    return sp.csr_array(A if A.dtype in (np.float32, np.float64) else A.astype(np.float64))


def _arrays(X):
    """indptr, indices, data as the binding takes them: 1-D contiguous in native byte order (no copy if they are),
    data float32/64"""

    def native(a):
        return np.ascontiguousarray(a, a.dtype.newbyteorder("="))

    val = native(X.data)
    return native(X.indptr), native(X.indices), val if val.dtype in (np.float32, np.float64) else val.astype(np.float64)


def _on_device(X):
    """X is a sparse matrix in CUDA device memory (cupyx.scipy.sparse, by duck typing)"""
    return hasattr(getattr(X, "data", None), "__cuda_array_interface__") and hasattr(X, "tocsr")


def _addrs(X):
    """the arrays of a device CSR (contiguous; data float32/64) and run_dev's (address, 8-byte?) for each"""
    import cupy as cp

    val = X.data if X.data.dtype in (np.float32, np.float64) else X.data.astype(np.float64)
    arrs = [cp.ascontiguousarray(a) for a in (X.indptr, X.indices, val)]
    return arrs, [x for a in arrs for x in (a.__cuda_array_interface__["data"][0], a.dtype.itemsize == 8)]


def _run(X, keep, n_comps, mode, num_threads):
    dev = mode == _PCA_GPU and _on_device(X)
    X = _csr(X)
    n, G = X.shape
    if hasattr(keep, "__cuda_array_interface__"):
        keep = keep.get()
    keep = np.ascontiguousarray(keep, dtype=bool)
    k = int(n_comps)
    if keep.shape != (G,):
        raise ValueError(f"hvg has {keep.shape[0]} entries, X has {G} genes")
    g = int(np.count_nonzero(keep))
    if not 1 <= k <= min(n - 1, g):
        raise ValueError(f"n_comps={k} needs 1 <= n_comps <= min(cells - 1, genes) = {min(n - 1, g)}")
    threads = max(1, len(os.sched_getaffinity(0)) if num_threads is None else int(num_threads))
    if dev:
        import cupy as cp

        out = cp.empty((n, k), np.float32)
    else:
        out = np.empty((n, k), np.float32)
    mask = os.sched_getaffinity(0)
    try:
        for again in (False, True):
            if dev:
                arrs, a = _addrs(X)  # arrs: alive through the call
                held = []  # the engine's device memory, from cupy's allocator (its pool, or RMM), freed on return

                def alloc(nbytes):
                    try:
                        b = cp.empty(nbytes, cp.uint8)
                    except MemoryError:  # cupy's OutOfMemoryError, RMM's MemoryError: the CPU runs the call
                        return 0
                    held.append(b)
                    cp.cuda.get_current_stream().synchronize()  # stream-ordered allocators: usable on any stream
                    return b.data.ptr

                with _lock:
                    r = _core.run_dev(*a, arrs[2].size, n, G, keep, k, out.data.ptr, alloc)
                del held
                if r is None:  # the GPU did not take it: the CPU, from a host copy
                    return cp.asarray(_run(X.get(), keep, k, mode, num_threads))
            else:
                with _lock:
                    r = _core.run(*_arrays(X), n, G, keep, k, mode, threads, out)
            if isinstance(r, str):  # the solver's application cap: the result stands, with its residual
                warnings.warn(r, RuntimeWarning, stacklevel=3)
            if r:
                break
            if again:
                raise RuntimeError("eca-pca: X is not canonical even after sum_duplicates()")
            # a row out of order or with a duplicate: the order of a row's entries is the order of its sums
            if hasattr(X, "sum_duplicates"):
                X = X.copy()
            else:  # CSR by duck typing
                import scipy.sparse as sp

                X = sp.csr_array((X.data, X.indices, X.indptr), shape=X.shape, copy=True)
            X.sum_duplicates()
    finally:
        if os.sched_getaffinity(0) != mask:
            os.sched_setaffinity(0, mask)
    return out


def pca(X, hvg, n_comps, num_threads=None) -> np.ndarray:
    """PCs of the highly variable genes `hvg` (boolean per gene) of the log-normalised cells x genes X: each gene of
    `hvg` scaled to zero mean and unit variance (ddof=1) and clipped at SCALE_MAX, then the centred PCA. The scaling
    depends on the HVGs and is computed here; the normalisation does not and is the caller's. float32, cells x n_comps."""
    return _run(X, hvg, n_comps, _PCA, num_threads)


def pca_gpu(X, hvg, n_comps, num_threads=None):
    """pca() on the GPU: the HVG selection on the host, then the GPU engine (libeca_pca_gpu.so, loaded by the first
    call that goes to it: the gene statistics and scaling, the covariance and its top eigenvectors, the scores) when
    the HVG part of X has at least 3M nonzeros, min(cells, HVGs) > 256, 2 (n_comps + 16) <= HVGs <= 4096 and a CUDA
    device of compute capability 7.0+ (Volta on; not Pascal) has room. Otherwise the CPU engine, with pca's bits; also
    when the library, its CUDA libraries, the driver or a device are missing, another process holds the device, the device
    memory the call needs plus a 256 MiB margin is above 80% of the device's or not free (e.g. held by a cupy / RMM
    pool of this process), or this process is a fork()ed child of one that used it. The GPU result is the same bits run to
    run on one card and for any num_threads, not the CPU's bits. A CUDA error once the work on the GPU has begun raises
    RuntimeError, and the process's CUDA context may stay broken (README, 0.1.2: Fallback).
    X may also be a sparse matrix in device memory (cupyx.scipy.sparse; CSR used as it is, others through .tocsr()):
    the HVG selection then runs on the device, with no copy to or from the host, and the scores are a cupy array
    (float32, cells x n_comps). The same route and the same bits as for X.get(); where that route is the CPU, X is
    copied to the host for it. hvg may be a numpy or cupy array. The call waits for all work queued on the device."""
    return _run(X, hvg, n_comps, _PCA_GPU, num_threads)


def pcs(X, n_comps, scale=False, num_threads=None) -> np.ndarray:
    """The centred PCA of the cells x genes matrix X, each gene also scaled to unit variance (ddof=1; a constant gene
    keeps scale 1) with `scale`. float32, cells x n_comps."""
    X = _csr(X)
    return _run(
        X,
        np.ones(X.shape[1], bool),
        n_comps,
        _PCS_SCALE if scale else _PCS,
        num_threads,
    )
