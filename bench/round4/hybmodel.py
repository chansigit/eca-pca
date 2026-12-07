"""Cost model for a per-tile hybrid Gram: genes sorted by nnz, 64-gene tiles; per lower tile pair (A, B) the dense cost
n*|A|*|B| FMAs (SSYRK/SGEMM) vs the sparse cost sum_r a_r*b_r pair products (int64 atomics). Rates from the L40S /
2080 Ti measurements (sgram v2 rs4/1024 and the engine's dense gram)."""
import numpy as np, sys
REFS = "/scratch/users/chensj16/eca-pca-dev/m1/refs"
for name in sys.argv[1:]:
    z = np.load(f"{REFS}/{name}.npz"); n, g = map(int, z["shape"]); ptr = z["indptr"].astype(np.int64); idx = z["indices"]
    nnz_r = np.diff(ptr); pairs = float((nnz_r.astype(np.float64) ** 2).sum() / 2)
    cnt = np.bincount(idx, minlength=g); order = np.argsort(-cnt, kind="stable"); rank = np.empty(g, np.int64); rank[order] = np.arange(g)
    T = 64; nt = (g + T - 1) // T
    rows = np.repeat(np.arange(n), nnz_r); tile = rank[idx] // T
    M = np.zeros((n, nt), np.int32); np.add.at(M, (rows, tile), 1)        # per row, nnz per density-sorted tile
    P = M.T.astype(np.float64) @ M.astype(np.float64)                      # sum_r a_r b_r per tile pair
    sz = np.minimum(T, g - np.arange(nt) * T).astype(np.float64); D = n * np.outer(sz, sz)
    low = np.tril(np.ones((nt, nt), bool)); diag = np.eye(nt, dtype=bool)
    Ps = np.where(diag, P / 2, P)[low].sum(); Dd = np.where(diag, D / 2, D)[low].sum()
    print(f"{name}: n {n} g {g} nnz {int(ptr[-1])} density {ptr[-1] / n / g:.3f}  sum nnz_r^2/2 {pairs:.3e} (tile sum {Ps:.3e})  dense n g^2/2 {Dd:.3e}")
    print("  top-gene densities:", " ".join(f"{q}:{cnt[order[q - 1]] / n:.2f}" for q in (1, 64, 128, 256, 512, 1024, 2048, g)))
    # measured rates: dense FMA/s, sparse pairs/s (pairs / sgram time)
    for gpu, tdense, tsparse in (("L40S", {"lymph": 33.0, "pbmc68k": 18.0}, {"lymph": 29.85, "pbmc68k": 5.72, "scrublet_large": 3.80}),
                                 ("2080Ti", {"lymph": 97.0}, {"lymph": 120.2, "pbmc68k": 20.9, "scrublet_large": 14.5})):
        rs = Ps / (tsparse[name] * 1e-3); print(f"  {gpu}: sparse rate {rs:.3e} pairs/s", end="")
        if name in tdense: print(f", dense rate {Dd / (tdense[name] * 1e-3):.3e} FMA/s", end="")
        print()
    for gpu, rd, rsp in (("L40S", 1.67e13, 1.75e11), ("2080Ti", 5.7e12, 4.4e10)):
        cs = np.where(diag, P / 2, P) / rsp; cd = np.where(diag, D / 2, D) / rd
        best = np.minimum(cs, cd)[low].sum(); frac = (cd < cs)[low].mean()
        print(f"  {gpu} model ms: all dense {cd[low].sum() * 1e3:.1f}  all sparse {cs[low].sum() * 1e3:.1f}  per-tile min {best * 1e3:.1f} ({frac:.0%} of tiles dense)")
    # square variant: SSYRK on the top-d genes, the sparse kernel on every other tile pair
    for gpu, rd, rsp in (("L40S", 1.67e13, 1.75e11), ("2080Ti", 5.7e12, 4.4e10)):
        cs = np.where(diag, P / 2, P) / rsp; cd = np.where(diag, D / 2, D) / rd
        out = []
        for q in range(0, nt + 1, 2):
            blk = np.zeros((nt, nt), bool); blk[:q, :q] = True
            out.append((cd[low & blk].sum() + cs[low & ~blk].sum(), q * T))
        best = min(out); print(f"  {gpu} square: best d {best[1]} {best[0] * 1e3:.1f} ms;", " ".join(f"d{d}:{t * 1e3:.1f}" for t, d in out[::4]))
