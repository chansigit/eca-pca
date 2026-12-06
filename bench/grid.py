"""Speed grid (DESIGN v2 §7.2): warm wall times of whichever eca_pca is on the path (this build, or 0.0.2 for the
comparison: run the script once with each, in the same job), one JSON line per (input, entry, k, threads): min and
median of REPS calls after one warm-up call, CPU seconds, and the peak RSS during the calls above the RSS before
them (sampled every 2 ms). Usage:
  python bench/grid.py INPUTS KS THREADS REPS     e.g. lymph,pbmc68k,n500 30,50 1,4 5
Inputs: lymph, pbmc68k (the HVG matrices, pca); n<N> (N Lymph cells, 2,000 of its HVGs, pca); osp_<s>, scrublet_<s>
(a sample's pca / Scrublet pcs(scale=True) input, s = small/median/large, from $ECA_PCA_REFS); fullX (the full Lymph_Node
X, 122,695 x 42,128, with its 3,000 HVGs: K1 selects them); tiled8 (the Lymph HVG matrix 8 times: 981,560 cells).
pcs:<input>: pcs(scale=True) of that input instead."""

import json
import os
import resource
import sys
import threading
import time

import numpy as np
import scipy.sparse as sp

DEV = os.environ.get("ECA_PCA_DEV", "/scratch/users/chensj16/eca-pca-dev")
REFS = os.environ.get("ECA_PCA_REFS", f"{DEV}/m1/refs")
DA = f"{DEV}/determinism-accuracy/data"


def load(name):
    """(X, hvg mask or None, entry)"""
    if name.startswith("pcs:"):
        X, hvg, _ = load(name[4:])
        return (X if hvg is None else X[:, hvg].tocsr()), None, "pcs_scale"
    if name in ("lymph", "pbmc68k"):
        return sp.load_npz(f"{DA}/{name}_X.npz").tocsr(), None, "pca"
    if name.startswith("n"):
        X = sp.load_npz(f"{DA}/lymph_X.npz").tocsr()
        X = X[np.sort(np.random.default_rng(0).choice(X.shape[0], int(name[1:]), replace=False))][:, :2000]
        return X.tocsr(), None, "pca"
    if name.startswith(("osp_", "scrublet_")):
        z = np.load(f"{REFS}/{name}.npz")
        X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return X, None, "pca" if name.startswith("osp") else "pcs_scale"
    if name == "fullX":
        X = sp.load_npz(f"{DEV}/workload/data/lymph_X_full.npz").tocsr()
        return X, np.load(f"{DEV}/workload/data/lymph_hvg3000.npy").astype(bool), "pca"
    if name == "tiled8":
        X = sp.load_npz(f"{DA}/lymph_X.npz").tocsr()
        return sp.vstack([X] * 8, format="csr"), None, "pca"
    raise ValueError(name)


def rss():
    return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def main():
    import eca_pca

    names, ks, threads, reps = sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3].split(","), int(sys.argv[4])
    for name in names:
        X, hvg, entry = load(name)
        hvg = np.ones(X.shape[1], bool) if hvg is None else hvg
        for k in map(int, ks):
            for T in map(int, threads):
                if entry == "pca":
                    f = lambda: eca_pca.pca(X, hvg, k, num_threads=T)  # noqa: E731
                else:
                    f = lambda: eca_pca.pcs(X, k, scale=True, num_threads=T)  # noqa: E731
                f()
                base, peak, stop = rss(), [0], threading.Event()

                def sample():
                    while not stop.wait(0.002):
                        peak[0] = max(peak[0], rss())

                th = threading.Thread(target=sample)
                th.start()
                ts, r0 = [], resource.getrusage(resource.RUSAGE_SELF)
                for _ in range(reps):
                    t = time.perf_counter()
                    f()
                    ts.append(time.perf_counter() - t)
                r1 = resource.getrusage(resource.RUSAGE_SELF)
                stop.set()
                th.join()
                cpu = (r1.ru_utime - r0.ru_utime + r1.ru_stime - r0.ru_stime) / reps
                print(json.dumps(dict(version=eca_pca.__version__, input=name, n=X.shape[0], nnz=int(X.nnz), entry=entry, k=k,
                                      T=T, min_s=round(min(ts), 4), median_s=round(float(np.median(ts)), 4),
                                      cpu_s=round(cpu, 3), peak_extra_gb=round(max(0, peak[0] - base) / 2**30, 2))), flush=True)


if __name__ == "__main__":
    main()
