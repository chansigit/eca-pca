"""T5 (DESIGN v2 §2.3, §7.1): the accuracy test set against fp64 references. Every (case, entry, k) must pass R2 (the
absolute gates: rho, theta <= 1e-6, G3 <= 3e-5, orth <= 1e-5, P <= 1e-5 + 1e-7/gap_k, kNN15 >= 0.998, sign rule
100%) and R1 (P and rho no worse than 0.0.2's, kNN15 at most 1e-4 below). R1 is applied to every case, also where
0.0.2 itself fails R2 (there it is easy). pca_gpu gives pca's bits on the CPU route; where it went to the GPU (a
GPU node; ECA_PCA_NNZ_GPU=1 sends every case whose shape the GPU engine takes) its result passes R1 and R2 itself
(the route as ECA_PCA_PROFILE prints it).
Inputs and references: $ECA_PCA_REFS/<case>.npz, 0.0.2's measures: tests/acc/baseline_002.json (both from
tests/acc/build_refs.py). Skipped without $ECA_PCA_REFS. ECA_PCA_CASES=a,b runs only those cases; threads:
$ECA_PCA_THREADS (default 4)."""

import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "acc"))
sys.path.insert(0, HERE)
import spec  # noqa: E402
from test_gpu import _routed  # noqa: E402

REFS = os.environ.get("ECA_PCA_REFS", "/scratch/users/chensj16/eca-pca-dev/m1/refs")
THREADS = int(os.environ.get("ECA_PCA_THREADS", "4"))


def test_accuracy_r1_r2():
    import eca_pca

    if not os.path.isdir(REFS):
        print(f"    skipped: no {REFS}")
        return
    base = json.load(open(os.path.join(HERE, "acc", "baseline_002.json")))
    only = os.environ.get("ECA_PCA_CASES")
    bad = []
    for name in sorted({key.split("/")[0] for key in base}):
        if only and name not in only.split(","):
            continue
        z = np.load(f"{REFS}/{name}.npz")
        X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        keys = sorted((key for key in base if key.split("/")[0] == name), key=lambda s: (s.split("/")[1], int(s.split("/")[2])))
        ops = {}
        for key in keys:
            _, entry, k = key.split("/")
            k = int(k)
            if entry not in ops:
                ops[entry] = spec.operator(X, entry)
            hvg = np.ones(X.shape[1], bool)
            f = {"pca": lambda: eca_pca.pca(X, hvg, k, num_threads=THREADS),
                 "pcs": lambda: eca_pca.pcs(X, k, num_threads=THREADS),
                 "pcs_scale": lambda: eca_pca.pcs(X, k, scale=True, num_threads=THREADS)}[entry]
            t = time.perf_counter()
            runs = [(key, f(), time.perf_counter() - t)]
            if entry == "pca":
                t = time.perf_counter()
                G, route = _routed(lambda: eca_pca.pca_gpu(X, hvg, k, num_threads=THREADS))
                if route == "gpu":
                    runs.append((key + " gpu", G, time.perf_counter() - t))
                else:
                    assert np.array_equal(G, runs[0][1]), (key, route)
            b = base[key]
            for name, S, t in runs:
                m = spec.measure(S, *ops[entry], z[f"lam_{entry}"], z[f"S_{entry}"])
                ok1 = spec.r1(m, b)
                print(
                    f"    {name:<28} P {m['P']:.2e} (tol {m['P_tol']:.1e}, 0.0.2 {b['P']:.1e}) rho {m['rho']:.2e} "
                    f"(0.0.2 {b['rho']:.1e}) theta {m['theta']:.0e} lam {m['lam']:.0e} orth {m['orth']:.0e} "
                    f"kNN {m['knn']:.4f} (0.0.2 {b['knn']:.4f}) sign {m['sign']:.2f} {t:.2f}s: "
                    f"R2 {'ok' if m['R2'] else 'FAIL'}, R1 {'ok' if ok1 else 'FAIL'}",
                    flush=True,
                )
                if not (m["R2"] and ok1):
                    bad.append(name)
    assert not bad, bad
