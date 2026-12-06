import numpy as np
import scipy.sparse as sp

import eca_pca


def _counts(seed=0, cells=600, genes=300):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, 3, cells)
    rate = rng.gamma(0.5, 1.0, (3, genes)) * 4
    return sp.csr_matrix(rng.poisson(rate[groups]).astype(np.float32)), groups


def _lognorm(counts):
    import scanpy as sc

    a = sc.AnnData(counts.copy())
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a.X


def test_pca_is_scanpys_chain():
    import scanpy as sc

    X = _lognorm(_counts()[0])
    hvg = np.zeros(X.shape[1], dtype=bool)
    hvg[::2] = True
    a = sc.AnnData(X[:, hvg].copy())
    sc.pp.scale(a, max_value=10)
    sc.pp.pca(a, n_comps=10, svd_solver="arpack", random_state=0)
    ours = eca_pca.pca(X, hvg, 10)
    assert ours.shape == (X.shape[0], 10) and ours.dtype == np.float32
    assert np.array_equal(eca_pca.pca(X.toarray(), hvg, 10), ours), (
        "dense input, the same PCs"
    )
    for j in range(10):  # the same axes, sign included: rule A is scanpy's svd_flip(u_based_decision=False)
        r = np.corrcoef(ours[:, j], a.obsm["X_pca"][:, j])[0, 1]
        assert r > 0.999, (j, r)


def test_gpu_entry_and_threads_give_the_cpu_result():
    X = _lognorm(_counts(1)[0])
    hvg = np.ones(X.shape[1], dtype=bool)
    one = eca_pca.pca(X, hvg, 8, num_threads=1)
    assert np.array_equal(eca_pca.pca(X, hvg, 8, num_threads=1), one)
    # far below NNZ_GPU, whatever ECA_PCA_NNZ_GPU says (a GPU node's suite sets it to 1): pca_gpu is pca, bit for bit
    import os

    forced = os.environ.pop("ECA_PCA_NNZ_GPU", None)
    try:
        assert np.array_equal(eca_pca.pca_gpu(X, hvg, 8, num_threads=1), one)
    finally:
        if forced is not None:
            os.environ["ECA_PCA_NNZ_GPU"] = forced
    for n in (
        2,
        4,
        8,
    ):  # bit for bit, sign included: eca-rsi reruns a request on another CPU grant (README)
        assert np.array_equal(eca_pca.pca(X, hvg, 8, num_threads=n), one), n
    s = eca_pca.pcs(X, 8, scale=True, num_threads=1)
    for n in (2, 4, 8):
        assert np.array_equal(eca_pca.pcs(X, 8, scale=True, num_threads=n), s), n


def test_import_keeps_the_cpu_mask():
    import os

    mask = os.sched_getaffinity(0)
    eca_pca.pcs(_counts(2)[0], 5)
    assert os.sched_getaffinity(0) == mask
