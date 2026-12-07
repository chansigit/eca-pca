"""eca_pca next to scipy's own C++ modules (scipy as pip gives it on glibc 2.17) in one process, in both import orders and
with RTLD_GLOBAL (there without svds: numpy + scipy alone fail it, numpy's OpenBLAS64 next to scipy's OpenBLAS32): each scenario in a child, its exit status printed (a negative one is a signal). argv: gpu|cpu"""
import subprocess, sys
DEV = sys.argv[1]
CALL = ("import numpy as np, scipy.sparse as sp, eca_pca\n"
        "X = sp.random(3000, 400, density=0.1, format='csr', dtype=np.float32, random_state=0); X.data = np.log1p(X.data * 10)\n"
        + ("A = eca_pca.pca_gpu(X, np.ones(400, bool), 20, num_threads=2)\n" if DEV == "gpu" else
           "A = eca_pca.pca(X, np.ones(400, bool), 20, num_threads=2)\n")
        + "B = eca_pca.pcs(X, 20, scale=True, num_threads=2)\n")
SCI = ("import numpy as np, scipy.sparse as sp, scipy.spatial as ss, scipy.sparse.linalg as sl, scipy.linalg, scipy.special, scipy.stats\n"
       "P = np.random.default_rng(0).random((5000, 8)); t = ss.cKDTree(P); d, i = t.query(P[:100], k=5)\n"
       "ss.distance.pdist(P[:300], 'cosine'); ss.Delaunay(P[:200, :3]); ss.ConvexHull(P[:200, :3])\n"
       "if not glob: sl.svds(sp.random(500, 300, density=0.05, format='csr', random_state=1), k=5)\n"
       "try:\n    t.query(P[:3, :4])\nexcept ValueError: pass\n"
       "try:\n    ss.cKDTree(np.full((10, 2), np.nan)).query([[np.nan, 1.0]])\nexcept Exception: pass\n")
for name, code in [("eca_pca then scipy", CALL + SCI + CALL), ("scipy then eca_pca", SCI + CALL + SCI),
                   ("RTLD_GLOBAL eca_pca then scipy", "import sys, os; sys.setdlopenflags(os.RTLD_GLOBAL | os.RTLD_NOW); glob = 1\n" + CALL + SCI + CALL),
                   ("RTLD_GLOBAL scipy then eca_pca", "import sys, os; sys.setdlopenflags(os.RTLD_GLOBAL | os.RTLD_NOW); glob = 1\n" + SCI + CALL + SCI)]:
    r = subprocess.run([sys.executable, "-c", "glob = 0\n" + code + "import eca_pca, scipy; print('ok', eca_pca.__file__.split('/')[-3], 'scipy', scipy.__version__)"],
                       capture_output=True, text=True)
    print(f"  {name:34s} exit {r.returncode}  {r.stdout.strip()}  {r.stderr.strip().splitlines()[-1] if r.returncode else ''}", flush=True)
