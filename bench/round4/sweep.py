"""Lanczos parameter sweep on the per-sample grid (dev build's ECA_PCA_DEV_* overrides), one process, settings
interleaved per rep. python sweep.py PKG SETS  (SETS: name=ENV=VAL[+ENV=VAL],...; 'base' = no override).
Prints per case the min time per setting and the weighted @2t sum (wsum.py weights) per setting."""
import os, sys, time, hashlib
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, "/scratch/users/chensj16/eca-pca-dev/round2/verify-m3/base/bench")
from grid import load
import eca_pca
W = {("n500", 30): 122, ("pcs:n500", 30): 122, ("n500", 50): 125, ("n2000", 30): 170, ("pcs:n2000", 30): 170,
     ("n2000", 50): 137, ("n5000", 30): 245, ("scrublet_median", 30): 245, ("n5000", 50): 230, ("n20000", 30): 253,
     ("scrublet_large", 30): 253, ("n20000", 50): 251, ("n50000", 30): 19, ("n50000", 50): 16}
sets = [("base", {})]
import re
for s in re.split(r",(?=\w+=ECA_)", sys.argv[2]):
    name, kv = s.split("=", 1)
    sets.append((name, dict(x.split("=", 1) for x in kv.split("+"))))
KEYS = {"ECA_PCA_DEV_MMAX", "ECA_PCA_DEV_P", "ECA_PCA_DEV_DMAX"}
REPS = int(os.environ.get("REPS", "5"))
tot = {n: 0.0 for n, _ in sets}
for (name, k), w in W.items():
    X, hvg, entry = load(name)
    h = np.ones(X.shape[1], bool) if hvg is None else hvg
    f = (lambda: eca_pca.pcs(X, k, scale=True, num_threads=2)) if entry != "pca" else (lambda: eca_pca.pca(X, h, k, num_threads=2))
    best = {n: 1e9 for n, _ in sets}; sha = {}
    for r in range(REPS + 1):
        for n, env in sets:
            for key in KEYS: os.environ.pop(key, None)
            os.environ.update(env)
            t = time.perf_counter(); S = f(); t = time.perf_counter() - t
            if r: best[n] = min(best[n], t)
            sha[n] = hashlib.sha256(S.tobytes()).hexdigest()[:8]
    for key in KEYS: os.environ.pop(key, None)
    for n in best: tot[n] += w * best[n]
    print(f"{name}:{k} " + " ".join(f"{n} {1e3 * best[n]:.1f}{'' if sha[n] == sha['base'] else '*'}" for n, _ in sets), flush=True)
print("weighted @2t: " + " ".join(f"{n} {tot[n]:.1f} ({tot[n] / tot['base']:.3f})" for n, _ in sets), flush=True)
