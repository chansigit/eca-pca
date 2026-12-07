"""python hashes.py CASES REPS: per case (as ab.py: [gpu:]input:k:T) sha256[:16] of the output and the best of REPS
warm calls, through whichever eca_pca is importable"""
import hashlib, sys, time
import numpy as np
sys.path.insert(0, "/scratch/users/chensj16/eca-pca-dev/round2/verify-m3/base/bench")
from grid import load
import eca_pca
print("eca_pca", eca_pca.__version__, eca_pca._core.__file__, flush=True)
cache = {}
for c in sys.argv[1].split(","):
    gpu = c.startswith("gpu:"); name, k, T = (c[4:] if gpu else c).rsplit(":", 2); k, T = int(k), int(T)
    if name not in cache: cache.clear(); cache[name] = load(name)
    X, hvg, entry = cache[name]; hvg = np.ones(X.shape[1], bool) if hvg is None else hvg
    f = (lambda: eca_pca.pcs(X, k, scale=True, num_threads=T)) if entry != "pca" else \
        (lambda: (eca_pca.pca_gpu if gpu else eca_pca.pca)(X, hvg, k, num_threads=T))
    out = f(); ts = []
    for _ in range(int(sys.argv[2])): t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    print(f"{c:24s} {hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest()[:16]}  best {min(ts) * 1e3:8.1f} ms", flush=True)
