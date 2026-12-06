"""Builds the accuracy test set of DESIGN v2 §2.3 (test_accuracy.py): per case its input X (CSR), and per entry the
fp64 reference (eigenvalues, scores), into $ECA_PCA_REFS/<case>.npz; and 0.0.2's measures on every (case, entry, k)
into tests/acc/baseline_002.json (R1). Run it with 0.0.2 as eca_pca (git show main:eca_pca/__init__.py), e.g.
  PYTHONPATH=<dir with 0.0.2's eca_pca>:/opt/rsi-python python3 tests/acc/build_refs.py [CASE ...]
Sources: $ECA_PCA_DEV (the M1 study's data: determinism-accuracy, cpu-kernels, design2, workload). Cases whose file
exists are not rebuilt; their baseline entries are kept."""

import functools
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spec  # noqa: E402

DEV = os.environ.get("ECA_PCA_DEV", "/scratch/users/chensj16/eca-pca-dev")
REFS = os.environ.get("ECA_PCA_REFS", f"{DEV}/m1/refs")
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_002.json")
DA = f"{DEV}/determinism-accuracy/data"
WL = f"{DEV}/workload/data"


@functools.cache
def load(path):
    return sp.load_npz(path).tocsr()


def lymph():
    return load(f"{DA}/lymph_X.npz")


def full_rows(which):  # osp.cluster's pca input: a sample's rows of the full Lymph_Node X, its own 2,000 HVGs
    X = load(f"{WL}/lymph_X_full.npz")
    return X[np.load(f"{WL}/sample_{which}_rows.npy")][:, np.load(f"{WL}/sample_{which}_hvg2000.npy")]


def shifted(s):  # pbmc68k with s added to every nonzero: a larger implicit centre (review2-correctness §1.2)
    X = load(f"{DA}/pbmc68k_X.npz").copy()
    X.data = (X.data + np.float32(s)).astype(np.float32)
    return X


def densest(m):  # the m densest HVGs of Lymph (review2-correctness §1.2)
    X = lymph()
    return X[:, np.sort(np.argsort(-np.diff(X.tocsc().indptr), kind="stable")[:m])].tocsr()


def wide(mean):  # test_edge's raw counts, one gene at `mean` counts per cell: an unscaled spectrum over 1e7 (review-r1)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from test_edge import wide

    return wide(mean)


PCA3 = [("pca", (10, 30, 50))]
CASES = {  # name: (input, [(entry, ks)])
    **{d: (lambda d=d: load(f"{DA}/{d}_X.npz"), PCA3 + [("pcs_scale", (30,))])
       for d in ("bladder0", "bladder1", "pbmc68k", "lymph")},
    "pbmc68k_noscale": (lambda: load(f"{DA}/pbmc68k_X.npz"), [("pcs", (30,))]),
    "wide1e4": (lambda: wide(1e4), [("pcs", (30,))]),
    **{f"lymph_n{n}": (lambda n=n: lymph()[np.sort(np.random.default_rng(0).choice(lymph().shape[0], n, replace=False))],
                       [("pca", (30, 50))]) for n in (100, 200, 300, 500, 1000, 2000, 5000)},
    **{f"lineage_{c}": (lambda c=c: lymph()[np.sort(np.load(f"{DEV}/design2/lineage_rows.npz")[c])], PCA3)
       for c in ("Tcell", "Blin", "myeloid", "CD4T")},
    **{f"scrublet_{s}": (lambda s=s: load(f"{WL}/sample_{s}_scrublet_obs.npz"), [("pcs_scale", (30,))])
       for s in ("small", "median", "large")},
    **{f"osp_{s}": (lambda s=s: full_rows(s), [("pca", (50,))]) for s in ("small", "median", "large")},
    "pbmc68k_plus2": (lambda: shifted(2), [("pca", (30, 50))]),
    "pbmc68k_plus5": (lambda: shifted(5), [("pca", (30, 50))]),
    "lymph_dense300": (lambda: densest(300), [("pca", (30, 50))]),
    "lymph_dense1000": (lambda: densest(1000), [("pca", (30, 50))]),
}


def run(eca_pca, X, entry, k):
    if entry == "pca":
        return eca_pca.pca(X, np.ones(X.shape[1], bool), k, num_threads=4)
    return eca_pca.pcs(X, k, scale=entry == "pcs_scale", num_threads=4)


if __name__ == "__main__":
    import eca_pca

    assert eca_pca.__version__ == "0.0.2", eca_pca.__version__
    os.makedirs(REFS, exist_ok=True)
    base = json.load(open(BASE)) if os.path.exists(BASE) else {}
    for name in sys.argv[1:] or CASES:
        path = f"{REFS}/{name}.npz"
        if os.path.exists(path):
            continue
        t = time.time()
        get, runs = CASES[name]
        X = sp.csr_matrix(get(), copy=True)
        X.sort_indices()
        out = dict(data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape))
        for entry, ks in runs:
            A, mu = spec.operator(X, entry)
            old = f"{DA}/{name}_ref.npz"
            if os.path.exists(old) and entry in ("pca", "pcs_scale"):  # determinism-accuracy's fp64 reference
                r = np.load(old)
                tag = "exact" if entry == "pca" else "pcs"
                lam, S = r[f"{tag}_lam"][: max(ks) + 1], r[f"{tag}_S"][:, : max(ks)]
            else:
                lam, S = spec.reference(A, mu, max(ks))
            out[f"lam_{entry}"], out[f"S_{entry}"] = lam, S
            for k in ks:
                m = spec.measure(run(eca_pca, X, entry, k), A, mu, lam, S)
                base[f"{name}/{entry}/{k}"] = {a: (round(v, 6) if a == "knn" else float(f"{v:.3g}")) if a != "R2" else v
                                               for a, v in m.items()}
                print(name, entry, k, base[f"{name}/{entry}/{k}"], flush=True)
        np.savez(path, **out)
        json.dump(base, open(BASE, "w"), indent=1, sort_keys=True)
        print(f"{name}: {X.shape} nnz {X.nnz}, {time.time() - t:.0f} s", flush=True)
