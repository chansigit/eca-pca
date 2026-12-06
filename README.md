# eca-pca

The PCA of ECA (owner 2026-12-05: "我希望我们自己接管PCA，写一套自己的eca-pca"; the goal: the fastest sparse PCA on
CPU and GPU for k = 10-50).

```python
import eca_pca
X_pca = eca_pca.pca(X, hvg, 50)             # log-normalised cells x genes, boolean HVG mask -> float32 cells x 50
X_pca = eca_pca.pca_gpu(X, hvg, 50)         # the same on the GPU (0.1.x: on the CPU)
pcs = eca_pca.pcs(X, 30, scale=True)        # the centred PCA of any cells x genes matrix
```

`pca` takes X already normalised and log-transformed (scanpy's `normalize_total(target_sum=1e4)` and `log1p`, done
once and reused) and does what depends on the HVGs: scanpy's `scale(max_value=10)` on `X[:, hvg]` (ddof=1, a
zero-variance gene left unscaled), then the centred PCA. X is a scipy sparse matrix or array (CSR used as it is) or
anything `numpy.asarray` takes, float32 or float64. Every function takes `num_threads` (default: the CPUs of the
process's affinity mask) and leaves the mask as it found it. Calls in one process run one at a time (a lock: numpy's
OpenBLAS is pinned to one thread during a call, and that setting is process-wide).

## The engine (0.1.0)

Our own CPU engine (C++, `src/`), replacing brisc's IRLBA of 0.0.x. Design and measurements:
`$SCRATCH/eca-pca-dev/reports/DESIGN.md` (v2) and the reports next to it.

- **Never dense.** clip(scale(X)) = Xh + 1 c^T, where Xh keeps X's sparsity and c is one constant per gene; a centred
  PCA ignores per-gene constants, so the engine works on the sparse Xh with the centring folded into its products.
  One pass over X selects the HVG columns, computes the gene statistics and writes Xh (K1).
- **Solver.** Block Lanczos (block 16) with thick restart, stopped on the residual (tau = 1e-7), on the operator
  Xh^T Xh or Xh Xh^T applied by sparse kernels (float32 values, float64 sums over fixed row chunks). Routes, chosen
  from the shape only (never the thread count): min(cells, genes) <= 256 -> the operator materialised and fully
  decomposed in float64; cells < genes -> cell space; otherwise gene space. `pcs(scale=False)` runs on float64
  values throughout and stops each PC on its residual relative to its own eigenvalue: unscaled, the spectrum is the
  input's, and one gene at 1e4 counts per cell already puts PCs 9-30 below 1e-6 of PC 1 (0.1.0 returned them as zeros).
- **Threads.** Our own pool: work split by the shape, partial sums added in a fixed order, so the output is the same
  bits for any thread count. Waiting threads spin briefly and then sleep, so a busy CPU in the grant no longer stalls
  the call (0.0.2: 40x slower with one of four CPUs busy).
- **Signs** follow scanpy's `svd_flip(u_based_decision=False)` (the largest |loading| of each PC positive).
- Borrowed and checked against our numbers (`reports/borrow.md`, `borrow-verdicts.md`): Lanczos reorthogonalisation
  in two reads of the basis (R irlba / CppIrlba / Spectra), chunks balanced by nonzeros (merge-path SpMV).

Measured on one Xeon Gold 5118 node (Skylake, shared, same CPUs for both versions; M1 step 9b):

| input | 0.1.0 | 0.0.2 |
|---|---|---|
| Lymph_Node HVG (122,695 x 3,000), k 50, 1 / 4 threads | 3.62 / 1.10 s | 19.34 / 9.32 s |
| the same from the full X (42,128 genes), 4 threads | 1.19 s | 7.91 s |
| pbmc68k (65,695 cells, hard spectrum), k 50, 4 threads | 0.66 s | 9.13 s |
| per-sample sizes (n 500-20k, 2 threads), weighted by ECA-RSI's calls | 0.34x of 0.0.2 | 1x |
| 981,560 cells (Lymph tiled 8x), k 30, 4 threads | 6.23 s, +4.25 GB | 48.2 s, +9.55 GB |
| first call in a new process (no polars/brisc import) | 15-40 ms extra | 1.5-5 s extra |

Accuracy against the exact float64 PCA is at least 0.0.2's in every tested case (Procrustes error, k 10/30/50):
Lymph_Node 1.1e-7 / 1.4e-7 / 2.4e-7 (0.0.2: 6.8e-7 / 1.9e-6 / 2.3e-6), pbmc68k 1.1e-7 / 2.7e-6 / 4.2e-6 (0.0.2:
9.2e-7 / 3.0e-5 / 1.6e-4), and small samples, where 0.0.2 was poor, now pass the same gate.

Bits differ from 0.0.2 (another algorithm), and between CPU models (owner 2026-12-05/06: only thread-count invariance
is required; "数学上对就行了"). The 0.1.0 numbers above come from Skylake; the run on Sapphire Rapids, AMD Zen2/3/4 and
Broadwell is under way and its fixes, if any, come as 0.1.x.

Dependencies: numpy (scipy only for dense input). Wheel: `cp311-abi3-manylinux_2_34_x86_64` (CPython 3.11+, glibc
2.34+, x86-64-v3 = AVX2+FMA, every Sherlock node).

Build (inside a Slurm job): `OUT=<dir> bash tools/build-wheel.sh` (python:3.12-trixie, auditwheel). Tests, in the
compute image (no pytest there): `python tests/run.py tests/test_*.py` with the build first on PYTHONPATH.

## What ECA-RSI relies on (ECA-RSI 0033, 2026-12-05)

eca-rsi calls `pca` / `pca_gpu` from `cellgraph.pca` and `pcs(..., scale=True)` from `cellgraph.scrublet`, pinned by
wheel sha256 in its science lock; eca-doublet calls `pcs(X, n_comps, scale=True, num_threads=...)`, and eca-pp's
integration probe `pca(X, hvg, n_comps, num_threads=...)`. Every later version keeps:

1. the three signatures and the `num_threads` keyword;
2. float32 output;
3. the caller's CPU affinity restored before return;
4. `pcs(..., scale=True)` centres and scales by itself (Scrublet needs it);
5. the same bits for any thread count on one machine (the pool reruns a request on another CPU grant; Leiden flips on
   a 1-ulp change): tests/test_pca.py and tests/test_threads.py compare 1/2/4/8 threads with array_equal, sign
   included. Not across CPU models or between CPU and GPU.

A release goes to the ECA-RSI development session (`ECA-RSI持续开发`), to `eca-harmony-a6` (eca-doublet) and to
`eca-pp提交job` as the tag, the wheel's sha256 and what changed; they update their locks. They do not edit this
repository.
