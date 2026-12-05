"""eca-pca: the PCA of ECA-RSI (owner 2026-12-05: "我希望我们自己接管PCA").

0.0.x is a stand-in with the API the real engines will keep: the CPU runs brisc's IRLBA (brisc, MIT, Michael Wainberg
and Keon Arbabi, imported, not copied), the GPU entry forwards to the CPU. Our own CPU and GPU engines come later.

    pca(X, hvg, n_comps)        X log-normalised (counts per 10,000, log1p; computed once by the caller and reused),
                                the hvg genes scaled (ddof=1) and clipped at SCALE_MAX, PCA: scanpy's
                                scale(max_value=10) and pca on X[:, hvg]
    pca_gpu(...)                the same on the GPU (0.0.x: on the CPU)
    pcs(X, n_comps, scale)      the centred PCA of a cells x genes matrix X, each gene scaled to unit variance with scale

All return float32, cells x n_comps. num_threads defaults to the CPUs of the process's affinity mask."""

import os

import numpy as np
import scipy.sparse as sp

__version__ = "0.0.2"
SCALE_MAX = 10.0


def _threads(num_threads):
    return max(1, len(os.sched_getaffinity(0))) if num_threads is None else int(num_threads)


def pcs(X, n_comps, scale=False, num_threads=None) -> np.ndarray:
    """The centred PCA of the cells x genes matrix X (IRLBA, brisc), each gene also scaled to unit variance with
    `scale`. float32, cells x n_comps."""
    import polars as pl

    mask = os.sched_getaffinity(0)
    from brisc import SingleCell  # its import widens the CPU mask to the whole job: put the caller's back

    os.sched_setaffinity(0, mask)
    n = _threads(num_threads)
    X = sp.csr_array(X, dtype=np.float32)
    s = SingleCell(X=X, obs=pl.DataFrame({"_cell": np.arange(X.shape[0]).astype(str)}),
                   var=pl.DataFrame({"_gene": np.arange(X.shape[1]).astype(str)}), num_threads=n)
    s = s.skip_qc().with_uns(normalized=True)
    # match_parallel: one thread computes what several do (brisc's single-thread shortcut changes the rounding)
    s = s.pca(QC_column=None, hvg_column=None, num_PCs=int(n_comps), scale=scale, match_parallel=n == 1)
    return np.ascontiguousarray(s.obsm["pca"], dtype=np.float32)


def clipped_scaled(X, max_value=SCALE_MAX):
    """Sparse Xh with X's pattern such that Xh + 1 c^T equals clip(scale(X), -max_value, max_value), scale() being
    scanpy's: zero mean, unit variance (ddof=1), a zero variance left alone. c holds the value every zero entry of a
    gene takes after scaling and clipping, one constant per column, which a centred PCA removes; so the centred,
    unscaled PCA of Xh is the PCA of the clipped scaled matrix, and nothing is densified."""
    X = sp.csr_matrix(X, dtype=np.float64)
    n = X.shape[0]
    mean = np.asarray(X.mean(axis=0)).ravel()
    var = (np.asarray(X.multiply(X).mean(axis=0)).ravel() - mean**2) * n / (n - 1)
    std = np.sqrt(np.maximum(var, 0))
    std[std == 0] = 1
    zero = np.clip(-mean / std, -max_value, max_value)
    z = np.clip((X.data - mean[X.indices]) / std[X.indices], -max_value, max_value)
    return sp.csr_matrix(((z - zero[X.indices]).astype(np.float32), X.indices, X.indptr), shape=X.shape)


def pca(X, hvg, n_comps, num_threads=None) -> np.ndarray:
    """PCs of the highly variable genes `hvg` (boolean per gene) of the log-normalised cells x genes X: each gene of
    `hvg` scaled to zero mean and unit variance (ddof=1) and clipped at SCALE_MAX, then IRLBA. The scaling depends on
    the HVGs and is computed here; the normalisation does not and is the caller's. float32, cells x n_comps."""
    return pcs(clipped_scaled(sp.csr_matrix(X)[:, np.asarray(hvg, dtype=bool)]), n_comps, num_threads=num_threads)


def pca_gpu(X, hvg, n_comps, num_threads=None) -> np.ndarray:
    """pca() on the GPU. ponytail: 0.0.x forwards to the CPU (cuml's dense PCA fails under numpy 2.5); the GPU engine
    replaces this body."""
    return pca(X, hvg, n_comps, num_threads=num_threads)
