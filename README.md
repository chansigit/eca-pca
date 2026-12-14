# eca-pca

The PCA of ECA (owner 2026-12-05: "我希望我们自己接管PCA，写一套自己的eca-pca"; the goal: the fastest sparse PCA on
CPU and GPU for k = 10-50).

```python
import eca_pca
X_pca = eca_pca.pca(X, hvg, 50)             # log-normalised cells x genes, boolean HVG mask -> float32 cells x 50
X_pca = eca_pca.pca_gpu(X, hvg, 50)         # the same, on the GPU when X is large and a GPU is usable
X_pca = eca_pca.pca_gpu(Xd, hvg, 50)        # Xd a cupyx.scipy.sparse matrix in device memory: a cupy array back
pcs = eca_pca.pcs(X, 30, scale=True)        # the centred PCA of any cells x genes matrix
```

`pca` takes X already normalised and log-transformed (scanpy's `normalize_total(target_sum=1e4)` and `log1p`, done
once and reused) and does what depends on the HVGs: scanpy's `scale(max_value=10)` on `X[:, hvg]` (ddof=1, a
zero-variance gene left unscaled), then the centred PCA. X is a scipy sparse matrix or array (CSR used as it is) or
anything `numpy.asarray` takes, float32 or float64. Every function takes `num_threads` (default: the CPUs of the
process's affinity mask) and leaves the mask as it found it. Calls in one process run one at a time (a lock: numpy's
OpenBLAS is pinned to one thread during a call, and that setting is process-wide).

## The CPU engine (0.1.x)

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
is required; "数学上对就行了").

M1's exit criteria (DESIGN §8) on each CPU type: one Slurm job per type (8 CPUs of a shared node, load 8-26), engine
of f922f43 (= 0.1.1), 0.0.2 timed in the same job; logs in `$SCRATCH/eca-pca-dev/m1-verify/cpus-r2/`. Every criterion
passes on every type; the closest is Zen2 Lymph @1t, 0.29 against 0.30.

| criterion | target | Skylake 5118 | SPR 6426Y | Zen2 7502 | Zen3 7543 | Zen4 8224P | Broadwell E5-2640v4 |
|---|---|---|---|---|---|---|---|
| T1 / T1-FTZ / T1-race: 27 cases at 1/2/3/4/7/8/16 threads | same bits | pass | pass | pass | pass | pass | pass |
| accuracy R1 + R2, 58 cases | all | pass | pass | pass | pass | pass | pass |
| import / first call extra, ms | <= 20 / 50 | 9.6 / 3.9 | 6.1 / 1.5 | 7.4 / 3.5 | 6.0 / 1.1 | 6.7 / 1.2 | 12.1 / 1.0 |
| Lymph k50 @1t, s (x 0.0.2) | <= 0.30x; SPR 2.0 s, Zen3 2.2 s | 2.99 (0.20) | 1.91 (0.22) | 2.64 (0.29) | 1.81 (0.25) | 2.18 (0.24) | 3.78 (0.22) |
| Lymph k50 @4t, s (x 0.0.2) | <= 0.30x; SPR 0.7 s, Zen3 0.8 s | 0.91 (0.14) | 0.54 (0.14) | 0.80 (0.17) | 0.53 (0.14) | 0.61 (0.15) | 1.17 (0.15) |
| pbmc68k k50 @4t, s | Skylake 1.5, SPR / Zen3 0.7 | 0.58 | 0.29 | 0.39 | 0.27 | 0.33 | 0.59 |
| full-X Lymph k50 @4t, s | Skylake 1.8 | 1.05 | 0.61 | 0.82 | 0.60 | 0.69 | 1.32 |
| per-sample grid @2t, x 0.0.2: worst point / weighted by ECA-RSI's calls | <= 1.0 / 0.5 | 0.72 / 0.29 | 0.80 / 0.29 | 0.71 / 0.33 | 0.68 / 0.30 | 0.77 / 0.31 | 0.93 / 0.33 |
| one of 4 CPUs busy, wall / quiet wall: pcs 14,351 x 3,160 f64 k30 / Lymph k50 | <= 1.5 | 1.20 / 1.29 | 1.30 / 1.30 | 1.36 / 1.30 | 1.20 / 1.26 | 1.18 / 1.28 | 1.19 / 1.30 |
| 981,560 cells k30 @4t: peak extra RSS, wall | no n x g (11 GB) | 2.51 GB, 5.05 s | 2.51 GB, 2.98 s | 2.51 GB, 4.29 s | 2.51 GB, 2.95 s | 2.51 GB, 3.32 s | 2.51 GB, 6.91 s |

0.0.2 in the same jobs: pcs with a busy CPU 2.8-17 s (quiet 0.24-0.59 s); 981,560 cells +9.58 GB, 28-55 s. (The
Skylake table's +4.25 GB predates K1 keeping Xh in its staging area.)

## 0.1.1: fixes to 0.1.0

- `pcs(scale=False)` runs on float64 kernels and stops each PC on its residual against its own eigenvalue. 0.1.0
  stopped on theta_1 and zeroed PCs below 1e-6 theta_1, so an unscaled input with a wide spectrum (raw counts, one
  gene at 1e4 counts per cell) got PCs 9-30 as exact zeros without a warning, worse than 0.0.2. Cost: `pcs(scale=False)`
  is 1.4-2x slower than in 0.1.0.
- Values too large for the computation raise ValueError instead of returning zeros or NaN: a gene whose squared
  deviations overflow float64, and for `pcs(scale=False)` |x| above float32's max (its scores could not hold them).
- A `fork()` while another thread is inside a call no longer leaves the child a held lock (its first call hung).
- Inputs the docstring accepts no longer fail with unrelated errors: a list of lists, float16, big-endian arrays and
  duck-typed CSR work; 1-D and 3-D X raise "X must be 2-D".

Otherwise `pca`, `pca_gpu` and `pcs(scale=True)` give the same bits as 0.1.0 on the same machine (the
tests/test_threads.py digests).

## 0.1.2: the GPU engine, a faster CPU engine

What changes for callers (measured against 0.1.1; DESIGN M2 and M3):

- **CPU bits.** `pca`, `pcs` and a `pca_gpu` call that stays on the CPU give 0.1.1's bits on the same machine, except
  `pca` / `pcs(scale=True)` on 250,000 cells or more whose plan is the gene-space Lanczos: they start from the PCs of a
  1/16 row subsample (5-8% faster), so their bits differ from 0.1.0 / 0.1.1 (still the same for any thread count; largest
  subspace angle to 0.1.1 1.2e-5, no sign flips). `pcs(scale=False)` keeps 0.1.1's start and bits at any size.
- **`pca_gpu` runs on the GPU** when the HVG part of X has at least NNZ_GPU = 3M nonzeros, the CPU plan would be Lanczos
  (min(cells, HVGs) > 256), 2 (n_comps + 16) <= HVGs <= 4096 and a usable GPU is there (0.1.0 / 0.1.1: `pca_gpu` was `pca`).
  The decision reads the shape and the device, never the thread count. GPU bits are not the CPU's and differ between
  card models; on one card they are the same run to run and for any `num_threads`.
- **Fallback.** Otherwise `pca_gpu` is `pca`, with `pca`'s bits, silently (`ECA_PCA_PROFILE=1` prints the route and
  why): no `libeca_pca_gpu.so`, CUDA libraries, driver or device; the device held by another process (Sherlock's GPUs
  are exclusive-process); not enough device memory: what the call allocates plus a fixed 256 MiB margin is above 80%
  of device 0's memory or above the memory free at the call (e.g. held by a cupy / RMM pool of the same process; the
  margin covers what CUDA 12 takes while the call runs, such as library kernels loaded on their first use: 0.2-2 MiB
  above the allocation was too little on L40S, verify-020); or a fork()ed child of a process that used the GPU. So the
  same input gives the GPU's or the CPU's bits depending on whether the GPU was usable at that moment. Once work on the
  GPU has begun, a CUDA error raises RuntimeError, and the process's CUDA context may stay broken (later `pca_gpu` calls
  then run on the CPU, other CUDA users of the process fail). The free-memory check and the allocation are not atomic:
  another thread of the process, or another process on a GPU in Default compute mode, taking device memory in between
  can cause that.
- **CUDA only when used.** `import eca_pca` and CPU-routed calls load no CUDA library; where the NVIDIA driver is
  absent (none of `/dev/nvidiactl`, `/dev/dxg` (WSL2), `/proc/driver/nvidia/version`), `pca_gpu` does not load them
  either and runs on the CPU. `libeca_pca_gpu.so` (ships in
  the wheel next to `_core`) is loaded by the first call routed to the GPU; it needs the NVIDIA driver and the
  `nvidia-cublas-cu12` / `nvidia-cusolver-cu12` wheels (with cusparse, nvjitlink), found through its RUNPATH
  `$ORIGIN/../nvidia/*/lib` (the compute image has them).
- **`_core_v4`.** The wheel carries the CPU engine twice: `_core` (x86-64-v3) and `_core_v4` (x86-64-v4), which the
  import takes on AVX512-FP16 CPUs (Sapphire Rapids and later): 1.07-1.17x faster there, the same bits as `_core` on
  the same machine. Both modules are linked -Bsymbolic (the import works when Python loads extensions RTLD_GLOBAL).
- **Memory.** float64 input: peak above the input 10 instead of 14 bytes per stored entry (981,560 cells: +4.27 ->
  +2.74 GiB).

CPU speed, 0.1.1 -> 0.1.2 in one process (bits identical in every row except the 981,560-cell one):

| | Skylake 5118 | Zen3 7543 | Sapphire Rapids 6426Y (`_core_v4`) |
|---|---|---|---|
| Lymph_Node HVG (122,695 x 3,000) k 50, 1 / 4 threads | 3.06 -> 2.82 / 0.94 -> 0.85 s | 1.87 -> 1.70 / 0.55 -> 0.49 s | 1.90 -> 1.48 / 0.53 -> 0.42 s |
| per-sample sizes @2t, weighted by ECA-RSI's calls | 0.95x | 0.91x | 0.85x |
| 981,560 cells (Lymph tiled 8x) k 30, 4 threads | 5.14 -> 4.11 s | | 3.01 -> 2.17 s |

GPU route (warm process; "GPU part" = from Xh in host memory to the result in host memory): K1 on the host writes Xh
(u16 gene numbers, float32 values) into a page-locked buffer the process keeps (up to 1 GB); on the device, H2D in
row chunks overlapped with an fp64-summed Gram, the top k + 16 eigenvectors of the fp32 covariance refined by one fp64
Rayleigh-Ritz, scores with fp64 sums (cuBLAS pedantic, cuSOLVER deterministic, no floating-point atomics).

| | L40S | RTX 3090 | V100 | RTX 2080 Ti | TITAN Xp |
|---|---|---|---|---|---|
| Lymph_Node HVG k 30, GPU part | 107 ms | 195 ms | 216 ms | 246 ms | 337 ms |
| the same, `pca_gpu` end to end, 4 threads (`pca` on the node's CPU) | 223 ms (429) | 318 ms (511) | 456 ms (698) | 371 ms (511) | 592 ms (782) |
| 981,560 cells k 30, GPU part as `pca_gpu` runs it (Xh 1.7 GB > 1 GB: registered per call) | 521 ms | | | 1,153 ms | |
| first call in a new process, over warm | +240-265 ms | +235-245 ms | +358-401 ms | +216-280 ms | +336-344 ms |

Every pca case of the accuracy set passes R1 and R2 (DESIGN §2.3) on the GPU on all five cards. Against
rapids-singlecell 0.17 on the same L40S the GPU part is 0.59-0.61x (the M2 gate, 0.6x, is borderline). NNZ_GPU was
calibrated on L40S + Xeon Gold 6426Y only; on an RTX 2080 Ti + EPYC 7502P at 8 threads Lymph_Node k 30 gains about 2%
on the GPU, and inputs nearer 3M nonzeros may be slower there.

## 0.1.3: a faster GPU route, robustness fixes

- **`pca_gpu` on the GPU about 2x faster** (the routing rule is 0.1.2's). The host only selects the HVG entries; the
  GPU computes the gene statistics, the scaling and clipping (one block per 1,024-row panel, partial sums added in panel
  order: the CPU's formulas, not its summation order). The top k + 16 eigenvectors of the covariance come from a
  Chebyshev-filtered subspace iteration (degree 2, CholQR2, Rayleigh-Ritz every 3 steps, stopped at residual
  1e-6 theta_1; ssyevdx as before if it has not converged after 60 steps) instead of ssyevdx (52 ms on L40S for 3,000
  genes): 6-9 steps on Lymph_Node (9-22 ms on L40S / 2080 Ti), 9-18 on a 13k-cell Scrublet input, 24-39 on pbmc68k. The fp64 Rayleigh-Ritz after it and the scores are unchanged. The scores
  come back through the page-locked buffer. An X whose staging area is above 1 GB (all genes + an HVG mask) has its
  selection copied into the page-locked buffer instead of registered per call.
- **GPU bits** differ from 0.1.2; on one card they are the same run to run and for any `num_threads`, as before. Every
  pca case of the accuracy set passes R1 and R2 on the GPU (L40S, V100S, RTX 2080 Ti).
- **CPU bits** are 0.1.2's (33 edge cases at 1-8 threads, Skylake 5118 and Zen2 7502). Blocks of 32 MiB or more are
  madvised for transparent huge pages: Lymph_Node k 50 at 4 threads 4-7% faster.
- **Robustness.** With less than 256 MiB of device memory free, no cuBLAS / cuSOLVER handle is made (the call runs on
  the CPU, the next call tries again): 0.1.2 made them under pressure, and a failed create could leave the libraries
  broken for the process (later calls stayed on the CPU with the memory free again, or the first one raised
  RuntimeError). Also: cuSOLVER's workspace queries get the call's real arrays; no CUDA context for a shape too big
  for the card; a failed context build frees what it made; `/proc/driver/nvidia/version` counts as a driver.

`pca_gpu` end to end, 0.1.2 -> 0.1.3, 4 threads, warm, best of 5 in one process:

| | L40S + Gold 6426Y | V100S + EPYC 7502P | RTX 2080 Ti + EPYC 7502P |
|---|---|---|---|
| Lymph_Node HVG k 30 | 181 -> 92 ms | 298 -> 158 ms | 361 -> 185 ms |
| Lymph_Node HVG k 50 | 187 -> 104 ms | 299 -> 168 ms | 369 -> 204 ms |
| pbmc68k k 50 / k 10 | 95 -> 92 / 90 -> 59 ms | 160 -> 133 / 160 -> 101 ms | 207 -> 145 / 198 -> 102 ms |
| Lymph_Node all genes + HVG mask k 50 | | | 500 -> 400 ms |
| 981,560 cells k 30 | 1,245 -> 701 ms | | 2,230 -> 1,569 ms |

The 2080 Ti column is the released wheel; L40S and V100S ran the same GPU code a step earlier (before the
large-staging copy, which only changes the all-genes row, and the free-memory guard). `libeca_pca_gpu.so` is 2.5 MB (1.6 MB in 0.1.2; DESIGN's 2 MB target is exceeded by the new kernels).

## 0.1.4: the GPU route about 1.8x faster again

- **`pca_gpu` on the GPU 1.2-3.7x faster than 0.1.3** (1.7-1.9x on Lymph_Node's HVGs; the routing rule is 0.1.2's).
  On the device:
  - **Gram.** Genes are ranked by their nonzeros and each row's entries put in rank order; the D densest genes' block
    is dense (batched SGEMM of 256 x 256 tiles up to D = 1024, else SSYRK), the rest a sparse Gram (int32 tile
    indices, fp64 sums in a fixed order); D comes from a cost model on the genes' counts (Lymph_Node: 1024 of 3,000; pbmc68k: 256). 0.1.3
    formed the whole Gram with SSYRK.
  - **Eigensolver.** The Chebyshev-filtered subspace iteration's Grams (CholQR's Q^T Q, the Rayleigh-Ritz's Q^T C Q)
    are SGEMMs over 24 row chunks summed in order in fp64. With 0.1.3's fp32 SSYRK Grams the residuals stalled near
    the tolerance: on this release's Gram, 16 of the 45 accuracy cases then ran their 60 steps and fell back to
    ssyevdx (200-350 ms each). Cholesky by a one-block kernel from Turing (sm_75) on (spotrf on older cards, and in
    0.1.3). It stops when the top k residuals (0.1.3: the top k + 16) are <= 1e-6 theta_1. Over the 45 cases: 426
    steps, no fallback.
  - **Statistics and Xh.** A warp per 4 tiles of 32 genes, its partial sums in shared memory, the lanes over a row's
    entries; up to 512 row panels, their partials added in panel order (0.1.3: one block per 1,024-row panel behind a
    barrier per row).
  - **Overlap.** With every gene kept (an HVG mask of all True, X already the HVGs), each block of rows goes to the
    device as soon as K1 has selected it, while K1 selects the rest.
- **GPU bits** differ from 0.1.3; on one card they are the same run to run and for any `num_threads` (1-8). Every pca
  case of the accuracy set passes R1 and R2 on the GPU (L40S, V100, RTX 2080 Ti, RTX 3090), no ssyevdx fallback.
- **CPU bits** are 0.1.3's (33 edge cases at 1-8 threads, Skylake 5118 and Zen2 7502).
- **Device memory** per call 13-40% above 0.1.3's (more panels for the statistics, the tile batch's panels): epg_bytes
  less the 256 MiB margin, 60,000 x 2,000 k 50: 245 -> 308 MiB; 40,000 x 4,096 k 30: 838 -> 962 MiB. Above what is free,
  the call runs on the CPU, as before. `libeca_pca_gpu.so` is 4.8 MB (2.5 MB in 0.1.3).

`pca_gpu` end to end, 0.1.3 -> 0.1.4 (the released wheels), 4 threads, warm, best of 5 in one process:

| | L40S + Gold 6426Y | V100 SXM2 + E5-2640 v4 | RTX 3090 + EPYC 7502P | RTX 2080 Ti + EPYC 7502P |
|---|---|---|---|---|
| Lymph_Node HVG k 30 | 94 -> 55 ms | 178 -> 97 ms | 142 -> 84 ms | 183 -> 103 ms |
| Lymph_Node HVG k 50 | 104 -> 60 ms | 194 -> 103 ms | 157 -> 93 ms | 200 -> 115 ms |
| pbmc68k k 50 / k 10 | 93 -> 44 / 60 -> 22 ms | 140 -> 60 / 107 -> 29 ms | 132 -> 65 / 110 -> 30 ms | 145 -> 68 / 100 -> 30 ms |
| Lymph_Node all genes + HVG mask k 50 | 223 -> 188 ms | | 328 -> 270 ms | |
| 981,560 cells k 30 | 708 -> 498 ms | | 1,112 -> 706 ms | |

## 0.1.5: the GPU route's small eigenproblems on the host, an adaptive Chebyshev filter

- **`pca_gpu` on the GPU 1.0-1.4x faster than 0.1.4** (pbmc68k k 50: 1.2-1.4x; Lymph_Node's HVGs: 1.03-1.15x; the
  routing rule is 0.1.2's). In the eigensolver:
  - **Small eigenproblems on the host.** The Chebyshev iteration's Rayleigh-Ritz (b x b, b = 2 (k + 16)) by ssyevd
    and the final fp64 Rayleigh-Ritz on [V0, C V0] by dsyevd, both in the OpenBLAS of numpy's wheel (one thread, as for
    the CPU engine), instead of cuSOLVER: 0.3-1.6 ms against 1-5 ms on the device at these sizes. The final
    Rayleigh-Ritz's basis by Gram-Schmidt and CholQR2, the Cholesky (dpotrf) on the host (cuSOLVER's Householder QR if
    it fails). That step: 5.5 -> 1.6 ms on L40S, 8.8 -> 2.8 ms on the RTX 2080 Ti (Lymph_Node k 30).
  - **Adaptive filter.** The Chebyshev degree is the largest d <= 3 with T_d(x_1) <= 2e7, and the number of filter
    steps before the next Rayleigh-Ritz is predicted from the Ritz values (at most 16; 0.1.4: degree 2, a Rayleigh-Ritz
    every 3 steps). The stopping rule is 0.1.4's (top k residuals <= 1e-6 theta_1): 2e-6 saved about a millisecond at
    most and doubled the worst P below; 3e-6 and 5e-6 failed R1 for some start vectors.
- **Accuracy.** Every pca case of the accuracy set passes R1 and R2 on the GPU (L40S, V100, H100, RTX 2080 Ti, TITAN
  Xp), no ssyevdx fallback. Over 20 start vectors on five hard cases (lineage_myeloid k 30, lineage_CD4T k 30,
  lymph_dense300 k 30, pbmc68k and pbmc68k_plus2 k 50) none fails R1 or R2 and P is at most 0.36x 0.0.2's (the
  development build with the cuSOLVER eigensolvers reached 1.72x on lineage_myeloid k 30).
- **GPU bits** differ from 0.1.4; on one card with one OpenBLAS they are the same run to run and for any `num_threads`
  (1-8). They now also depend on numpy's OpenBLAS (its version, and the kernels it picks for the CPU), like the CPU
  engine's: on one RTX 2080 Ti the manylinux2014 wheel on CentOS 7 (numpy 2.2.6, OpenBLAS 0.3.29) and the 2_34 wheel
  in the compute image (numpy 2.5.5, OpenBLAS 0.3.34) give different GPU bits (0.1.4: the same).
- **OpenBLAS's thread count** is checked after a GPU call too: another thread changing it during the call
  (threadpoolctl) fails the call with RuntimeError, as on the CPU.
- **CPU bits** are 0.1.4's (33 edge cases at 1-8 threads, Skylake 5118 and Zen2 7502). Device memory per call is
  0.1.4's. `libeca_pca_gpu.so` is 4.7 MB.

`pca_gpu` end to end, 0.1.4 -> 0.1.5 (the candidate wheels), 4 threads, warm, best of 5 in one process:

| | L40S + Gold 6426Y | H100 + Platinum 8462Y+ | V100 SXM2 + E5-2640 v4 | RTX 2080 Ti + EPYC 7502P | TITAN Xp + E5-2640 v4 |
|---|---|---|---|---|---|
| Lymph_Node HVG k 30 | 57 -> 50 ms | 47 -> 42 ms | 107 -> 104 ms | 109 -> 99 ms | 171 -> 166 ms |
| Lymph_Node HVG k 50 | 63 -> 57 ms | 50 -> 47 ms | 115 -> 108 ms | 119 -> 113 ms | 190 -> 184 ms |
| pbmc68k k 50 / k 10 | 48 -> 34 / 25 -> 22 ms | 38 -> 27 / 16 -> 14 ms | 62 -> 50 / 33 -> 29 ms | 73 -> 57 / 35 -> 31 ms | 102 -> 87 / 55 -> 51 ms |
| Lymph_Node all genes + HVG mask k 50 | 195 -> 192 ms | 179 -> 176 ms | | | |
| 981,560 cells k 30 | 501 -> 496 ms | 480 -> 474 ms | | | |

Install: `pip install eca-pca` (PyPI from 0.1.3; also the wheels of each GitHub release), CPython 3.11+ (on CentOS 7,
a conda or uv Python 3.11 / 3.12).

Dependencies: numpy from PyPI (scipy only for dense input); for the GPU route the NVIDIA driver, and
nvidia-cusolver-cu12 (with the cuBLAS it loads) only for the fallbacks (from 0.1.12; before, nvidia-cublas-cu12 for
every call). The CPU engine (and from 0.1.5 the GPU route's small eigenproblems) calls
the OpenBLAS inside numpy's PyPI wheel (`libscipy_openblas64_`); conda-forge's numpy has a different BLAS and the
import fails, so install numpy with pip. Bits depend on that OpenBLAS's version (numpy 2.2.6 has 0.3.29), not on glibc.

Wheels (CPython 3.11+, x86-64-v3 = AVX2+FMA, every Sherlock node; the GPU route from Volta, compute capability 7.0, on):
- `cp311-abi3-manylinux_2_34_x86_64`: glibc 2.34+.
- `cp311-abi3-manylinux2014_x86_64` (from 0.1.3, attached to the same release): glibc 2.17+, e.g. CentOS 7, where
  numpy 2.2.6 is the newest numpy wheel (2.3+ needs glibc 2.28). Same source, gcc 14.2 (conda-forge's build against a
  glibc 2.17 sysroot) and flags, libstdc++ and libgcc linked in and kept local (`--exclude-libs ALL`: no libstdc++
  symbol exported, so scipy's and other modules' C++ code never binds to this copy). In one environment it gives the
  2_34 wheel's bits at the same speed (Skylake 5118, Zen2 7502, L40S); on the CentOS 7 host with numpy 2.2.6, the bits
  of the image with numpy 2.2.6.

Build (inside a Slurm job): `bash tools/build-gpu.sh` (host modules gcc/12.4.0 + cuda/12.4.0), then
`OUT=<dir> bash tools/build-wheel.sh` (python:3.12-trixie, auditwheel; CUDA libraries never vendored). manylinux2014:
`STATIC=1 bash tools/build-gpu.sh`, then `TC=<conda env with gxx_linux-64=14.2 sysroot_linux-64=2.17> OUT=<dir> bash
tools/build-wheel.sh`. Tests, in the compute image (no pytest there): `python tests/run.py tests/test_*.py` with the
build first on PYTHONPATH.

## 0.1.13: C Q on Volta in 4 x 4 thread tiles; other GPUs and the CPU unchanged

Round 13 goes after the Volta / Turing C Q gap of 0.1.12 (C Q = the N,N GEMM of every Chebyshev step, g x b x g).
ncu on cuBLAS's choices (g 3000, b 132): V100 `volta_sgemm_128x32_nn` (256 threads, 57 registers, split 3), 2080 Ti
`volta_sgemm_128x64_nn` (128 threads, 122 registers, split 5), against 0.1.12's 64 threads and 153 registers.

- **The thread tile is a template parameter of the GEMM kernel** (`RW`: a thread computes 2RW x 2RW, shared memory
  read RW wide; 0.1.12's kernels are RW 4). The same split gives the same bits whatever the tiles (each entry one FMA
  chain in k order).
- **N,N on Volta (sm_70): 128 x 32 x 16 tiles, 4 x 4 a thread, 256 threads.** C Q on a V100 SXM2, us at the split
  rule's S (cuBLAS / 0.1.12 / 0.1.13): b 52 119 / 150 / 121, b 92 152 / 185 / 184, b 132 239 / 311 / 274.
- **Warm calls on a V100 PCIe** (min of 10, twice, ms, 0.1.12 -> 0.1.13): all genes + HVG mask k 50 188 / 200 ->
  183 / 192, pbmc68k k 50 56.4 / 56.3 -> 54.6 / 55.3, Lymph_Node HVG k 50 105.5 / 106.4 -> 105.6 / 101.9; k 10 and
  k 30 calls unchanged.
- **GPU bits change on Volta only**: accuracy 45 of 45 (R1, R2; no ssyevdx; the same 319 Chebyshev steps) on V100
  SXM2 and V100S, both suites 53 of 53, determinism. On L40S, RTX 2080 Ti, RTX 3090 the scores are 0.1.12's bit for
  bit (the same code). CPU bits are 0.1.11's.

Round 13 experiments:

- **Rejected: padded columns as oversampling** (b = 2k + 32 rounded to 32, the extra columns kept in the Chebyshev
  block): 45 of 45, Chebyshev steps 319 -> 292, but pbmc68k k 50 139.5 -> 146.6 ms on an A30 (+5%).
- **Rejected: 4 x 4 thread tiles on Turing and Ada**: every tile tried (128x32, 128x64, 64x32, 64x64; BK 8, 16) 1.0-1.3x
  slower than 0.1.12's 8 x 8 (2080 Ti b 132: best 441 against 348 us; L40S b 132 121 against 104).
- **Rejected: a register cap** on the 4 x 4 kernel (24 or 32 warps an SM: 80 or 64 registers): V100 within 5% of
  uncapped, 2080 Ti unchanged.
- **Not pursued: Turing's split.** 128 x 64 at S 8 is 139 us for b 52 (cuBLAS 148, the rule's S 179), but the time is
  not monotone in S (S 3 281, S 4 219, S 5 185); measured at one g only.
- **Still open:** C Q on Volta 1.0-1.2x cuBLAS, on Turing 1.15-1.25x.

## 0.1.12: no cuBLAS (the first GPU call 0.4-1.2 s faster), Rayleigh-Ritz and the dense Gram faster; GPU bits change

Round 12 replaces every cuBLAS call of the GPU engine with its own kernels (`src/gpu/blas.cuh`; owner 2026-12-11:
"GPU 去掉 cuBLAS（改比特）, 只做比特不变的小改"). cuBLAS was most of a process's first GPU call: its load (~30 ms
warm, 250 ms from a fresh image mount), its handle (~11 ms) and, on Ampere and later, its kernels loaded lazily at
their first launch (~60 ms on the L40S).

- **Own dense algebra (blas.cuh).** One GEMM kernel template for fp32 and fp64: 16-byte vector loads into
  double-buffered shared memory, each thread a 2W x 2W tile (W = 4 floats or 2 doubles) read without bank conflicts,
  the next K step's loads in registers while the current one computes, the load addresses computed once per block.
  Split-K: partials in the engine's idle ring, summed in order in fp64 (`ksum`), no atomics. The same kernel computes
  the lower tiles of SSYRK (the dense Gram), the batched T,N GEMMs (the Cholesky QR's Gram), C Q, Q Z and
  Rayleigh-Ritz's fp64 products; TRSM is a blocked solve (the 32 x 32 diagonal blocks inverted, then a GEMM-like
  update). Every sum in a fixed order: the bits are the same run to run and for any `num_threads`.
- **Tiles.** C Q (g x b x g, b = 2k + 32) in 128 x 32 tiles, K steps of 8 (128 x 64 when b rounds up to the same
  multiple of 64 as of 32, k 10). The dense Gram's SSYRK in 64 x 64 tiles: without a split each entry is one FMA
  chain in k order, so the tile does not change the bits, and 64 x 64 beats 128 x 128 (D 1024, 11 panels of 1024
  rows, us, 0.1.11's batched cuBLAS GEMM / 128 x 128 / 64 x 64: L40S 559 / 365 / 329, H100 552 / 368 / 338, RTX 2080
  Ti 2116 / 1370 / 924, V100 1762 / 1238 / 1145; the one loss V100 D 512, 561 against 495).
- **The split of K** is chosen per GPU from its SMs and the kernel's occupancy (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`,
  cached per device): the S that minimises waves x (K/S + 64), each range 64-512 long and the partials within the
  ring. Against the best of forced S = 1..24 over C Q's shapes (g 1000-6000, b 52-132), geomean: A30 MIG 1.031, RTX
  2080 Ti 1.088, L40S 1.113, H100 1.028, V100 1.108.
- **Rayleigh-Ritz applies C in fp32 on every GPU.** 0.1.11 did it in fp64 on GPUs with fast fp64 (V100, A100, H100).
  Accuracy unchanged on the fp64 cards (A30, V100, H100: 45 of 45).
- **fp64 GEMM in 32 x 32 tiles** (Rayleigh-Ritz's products, p = k + 16): faster than cuBLAS's DGEMM on the L40S and
  RTX 2080 Ti (T,N g 3000 p 66 at the best split: L40S 49 against 91 us, 2080 Ti 144 against 260), about twice its
  time on the A30 at p 132 (cuBLAS uses its fp64 tensor cores there); 64 x 64 tiles wasted up to three quarters.
- **cuSOLVER only for the fallbacks** (Cholesky past k 144, a Householder QR when the Cholesky QR fails, ssyevdx when
  Chebyshev does not converge); V100 no longer loads it on every call (0.1.8 took cuSOLVER's Cholesky there).
  `libeca_pca_gpu.so` needs no cuBLAS (cuSOLVER loads its own when a fallback needs it); it grows from 5.4 to 8.4 MB.
- **GPU bits change** (own kernels, other orders of sums); on one card they are the same run to run and for any
  `num_threads`. On the A30, RTX 2080 Ti, L40S, H100 and V100: 45 of 45 accuracy cases pass R1 and R2 with no
  ssyevdx fallback, the suite passes 53 of 53 as is and with `ECA_PCA_NNZ_GPU=1`. CPU bits are 0.1.11's (Skylake
  5118, Zen2 7502, Broadwell E5-2640 v4, Zen3 7543, 1-8 threads). Python's and C's APIs are 0.1.11's;
  `eca_pca_version()` returns `"0.1.12"`.

`pca_gpu`, 0.1.11 -> 0.1.12, 4 threads, input in host memory, warm, best of 5 in one process, alternating, ms:

| | L40S + Gold 6426Y | H100 + Platinum 8462Y+ | V100 PCIe + Gold 5118 | RTX 2080 Ti + EPYC 7502P |
|---|---|---|---|---|
| Lymph_Node HVG k 30 | 48.3 -> 46.3 | 35.8 -> 35.7 | 95.1 -> 93.5 | 92.0 -> 92.2 |
| Lymph_Node HVG k 50 | 55.5 -> 53.1 | 42.0 -> 41.1 | 104.0 -> 102.3 | 106.9 -> 104.9 |
| pbmc68k k 50 | 30.3 -> 31.6 | 26.1 -> 25.7 | 50.2 -> 56.3 | 50.0 -> 52.2 |
| pbmc68k k 10 | 18.5 -> 18.1 | 11.7 -> 11.8 | 25.7 -> 26.4 | 24.7 -> 24.6 |
| Lymph_Node all genes + HVG mask k 50 | 95.4 -> 93.9 | 85.5 -> 85.3 | 196.5 -> 191.0 | 157.6 -> 158.6 |
| 981,560 cells k 30 | 291 -> 287 | 228 -> 226 | 609 -> 608 | 636 -> 628 |
| osp_large (13,218 cells) k 50 | 62.4 -> 62.9 | 57.0 -> 57.0 | 129.4 -> 131.5 | 106.3 -> 110.1 |

Per stage (ECA_PCA_PROFILE, one call, ms, 0.1.11 -> 0.1.12): the dense Gram (Lymph_Node k 50) L40S 5.6 -> 4.9, H100
4.8 -> 4.5, 2080 Ti 15.8 -> 15.0 (all genes + mask), V100 15.8 -> 15.8; Rayleigh-Ritz L40S 3.1 -> 2.5, H100 1.9 -> 1.9,
2080 Ti 5.4 -> 4.2, V100 3.9 -> 3.1; Chebyshev (pbmc68k k 50, 14 steps) L40S 12.6 -> 12.4, H100 12.9 -> 13.3, 2080 Ti
30.5 -> 35.8, V100 23.6 -> 30.1.

The first call of a process (a fresh `apptainer exec` of the compute image each, median of 3, ms):

| | L40S | H100 | V100 PCIe | RTX 2080 Ti |
|---|---|---|---|---|
| Lymph_Node HVG k 50 | 600 -> 159 | 1036 -> 585 | 1416 -> 335 | 916 -> 278 |
| pbmc68k k 10 | 571 -> 122 | 1133 -> 499 | 1433 -> 243 | 842 -> 171 |

**Known gap: C Q on Volta and Turing** stays 1.15-1.3x cuBLAS's time at the best tile and split (V100 g 3000 b 132:
301 against 243 us; 2 warps a block, 153 registers a thread, 12 warps an SM): pbmc68k k 50, where Chebyshev is most
of the call, is 12% slower on the V100 and 4% on the RTX 2080 Ti; large inputs are not.

Round 12 experiments:

- **Rejected: a split for ~512 blocks whatever the GPU** (candidates D, E), with at most a quarter of the inputs'
  entries in partials: C Q 1.04-1.41x the best S of 1..24 (A30 MIG, 2080 Ti, L40S, H100; H100 alone 1.31x from the
  quarter cap). The wave rule without a range cap (candidate G) took S 1 on the A30 MIG for g 2000 b 132: fp32 chains
  of 2000, and two accuracy cases (bladder1, osp_median k 50) fell back to ssyevdx; ranges of at most 512 restore
  candidate E's accuracy (45 cases: rho 0.996x, P 1.003x, the same Chebyshev steps).
- **Rejected: shorter ranges** (at most 384, 256 or 192 long, for shorter fp32 chains): geomean against the best S
  1.08, 1.12, 1.14 over the five GPUs (512: 1.07), with no accuracy case to gain; 32 or 128 for the per-range cost
  instead of 64: within 0.004.
- **Rejected: other GEMM tiles for C Q** (128x64, 64x64, 64x32, 32x64, BK 16; and 48-wide tiles with BK 24, which
  spill): none better than 128x32x8 on more than one GPU (H100: 128x32x16 3-8% faster at g 3000-5000).
- **Rejected: SSYRK tiles 128x128x16, 64x64x16 and 64x64x32**: the same bits, none better than 64x64x8 on more than one
  GPU (H100 64x64x16 10% faster at D 1536-2048; 64x64x32 up to 1.6x slower on Volta and Turing).
- **Rejected: fp64 GEMM in 64 x 64 tiles**: 32 x 32 faster for every p of 26-132 (A30 MIG, V100).
- **Rejected: a register cap through `__launch_bounds__` (16 or 24 warps)**: spills.
- **Rejected (CPU): a speculative Lanczos step overlapped with the restart checks**: faster with spare CPUs
  (8 CPUs, 2 threads), 1-6% slower with exactly `num_threads` CPUs, ECA-RSI's case.

## 0.1.11: K1's select with a gene mask faster (ECA-RSI's call 8-10% faster on the GPU route)

Round 11 looked at the step that 0.1.10 left as most of ECA-RSI's call (`pca_gpu` on every gene + the HVG mask):
K1's select, which reads the 300.6M input entries of fullX to keep 35.6M (H100: 57 of 88 ms).

- **The select is bound by the per-entry gene lookup**, not by memory: on 4 EPYC 7543 cores it took 76 ms against 30
  ms to read the input alone, and 35 with the lookup replaced by arithmetic. The lookup table's size made no
  difference (int32 or u16 alike; a bitmap with ranks was slower), nor did software prefetch.
- **A u16 gene map for every vectorized form, and on AMD and Broadwell a cheaper lookup**: each of 8 gene numbers is
  read from the input, clamped, and looked up straight into a 16-bit lane (`vpinsrw` with the load folded in); the
  kept lanes go to the front by `pshufb`. Intel CPUs with AVX-512 keep a gather (now from the u16 map); `_core_v4`
  (Sapphire Rapids) takes 16 entries at a time (gather, `vpcompressd` in registers, the row's tail by masked loads and
  stores). The same entries in the same order: bits unchanged.
- The select alone (fullX's shape, 4 threads, ms, 0.1.10 -> 0.1.11): EPYC 7502 95 -> 78, EPYC 7543 77 -> 60,
  EPYC 9384X 69 -> 61, Xeon E5-2640 v4 197 -> 142, Xeon 8462Y+ 61 -> 56, Xeon 5118 116 -> 114.
- Against 0.1.10, best of 5 ms, `pca_gpu` 4 threads, input in host memory, alternating; scores identical (sha256);
  p700k, Lymph HVG and pbmc68k (no mask) unchanged:

  | GPU (CPU) | fullX k50 | fullX k30 | fullX4 k50 | K1 select, fullX k50 |
  |---|---|---|---|---|
  | H100 (Xeon 8462Y+) | 88.7-91.4 -> 81.8 | 83.2 -> 76.1-76.8 | 320 -> 294-298 | 57.3 -> 50.8 |
  | RTX 2080 Ti (EPYC 7502P) | 180-183 -> 167 | 166-169 -> 148-152 | 721-735 -> 649-672 | 99.6 -> 82.1 |

  The CPU route (`pca` with the mask) gains less, its select writing into a fresh staging area: fullX k50, 4 threads,
  EPYC 7502P 739-752 -> 722, Xeon 8462Y+ 445-451 -> 438-444; Xeon 5118 and E5-2640 v4 within their nodes' noise.
- Python's and C's APIs are 0.1.10's; `eca_pca_version()` returns `"0.1.11"`.

Round 11 experiments (all kept the bits; micro = `micro/k1map.cpp`, fullX's shape, 4 threads):

- **Rejected: AVX-512 width alone** (16 lanes, gather, `vpcompressd`, int32 map): Xeon 6426Y 63.1 -> 64.9 ms, 8462Y+
  58.0 -> 59.9 in the micro; in the engine H100 fullX k50 88 -> 84 (kept only with the u16 map, 56 in the micro).
- **Rejected: a smaller table or a bitmap** (EPYC 7543: int32 74.4, u16 74.7, bitmap + ranks 96.4 by gathers; 72.5 /
  71.6 / 86.8 by loads); **software prefetch** 256-2048 entries ahead (76 -> 77-80); **three passes** (checks, a scalar
  u16 lookup into a buffer, compaction: 88).
- **Not taken: a power-of-two map indexed by an AND** instead of a clamp (EPYC 7502 78 -> 71, but E5-2640 v4 142 ->
  163, and a map of up to twice G); **u16 lanes with `vpcompressw`** on Sapphire Rapids (53.5 against 56.2; needs
  VBMI2 and the power-of-two map).
- **The gather stays on Skylake-SP** (Xeon 5118: gather 116, u16 lanes 130); on Broadwell the gather is the slowest
  form (197).

## 0.1.10: ECA-RSI's call (every gene + an HVG mask) about 1.8x faster on the GPU route; host input faster

ECA-RSI calls `pca_gpu(X, hvg, k)` with every gene of the log-normalised X and the HVG mask (`cellgraph.pca`), not
with `X[:, hvg]`. Round 10 benchmarks that shape: fullX = Lymph's 122,695 cells x 42,128 genes, 300.6M entries in,
3,000 HVGs, 35.6M selected; fullX4 = its rows 4 times (490,780 cells, 1.2G entries in, 142.6M selected).

- **An HVG mask through the ring of page-locked slots.** 0.1.9 selected (K1) into a staging area laid out like the
  input, copied the selection into page-locked memory and then to the device, all after K1. Now each K1 block selects
  into a slot that goes to the device while K1 selects the rest, as with every gene since 0.1.8. The blocks go to the
  device in order, each at its compact offset: a block done early keeps its slot until every block before it is done,
  and a thread takes a slot before it claims the next block (claiming first deadlocked: the pool's contiguous ranges
  let the later blocks hold every slot). The device takes room for every input entry, as with every gene (fullX: 300.6M
  entries instead of 35.6M, about 1.6 GB more); when the device lacks that room, the call goes 0.1.9's way.
- **K1's select with a mask vectorized** (AVX2, 8 entries at a time: the gene map looked up by a gather on Intel and by
  8 loads on AMD, the kept entries moved to the front by a permutation table, the row's checks in the same pass; the
  same entries in the same order). fullX's 300M entries, 4 threads (scalar / gather / loads, ms): Xeon 8462Y+ 95 / 64
  / 69, 6426Y 97 / 66 / 72, 5118 142 / 110 / 129; EPYC 7502 136 / 106 / 86, 7543 136 / 80 / 71, 9384X 95 / 68 / 68.
  The CPU route (`pca` with a mask) uses it too: fullX k30, 4 threads, EPYC 7502 599 -> 540 ms, EPYC 7543 455 -> 382,
  Xeon 5118 663 -> 621 (k50: 7502 784 -> 718; 5118 875-941 -> 868-902, noise).
- **Every gene kept: K1 copies without the gene map**, a plain copy that vectorizes (150M entries on 4 EPYC 7543 cores:
  54 -> 18-20 ms; CPU pbmc68k select 5.9 -> 4.0 ms).
- **The scores past 32 MB come back in row chunks**: the GPU engine copies 8 MB of rows as the projection finishes them
  and the host copies each into the caller's array while the device does the rest (`epg_on_rows`; H100 p700k k50:
  projection 6.9 + copy back 2.9 + copy out 4.6 ms -> 9.8 together), and the caller's array's pages are faulted in by a
  thread of its own during the GPU run (a fresh mapping each call: p700k's 140 MB copied out in 14.5 ms, 4.4 into pages
  already there; H100 152 -> 141 ms).
- **Fix: the page-locked buffer is grown for the scores too.** With every gene (and now with a mask) it grew only for
  the slots, so a call whose scores were larger than an earlier call's took them back unbuffered (H100: p700k after
  fullX4 in one process 122 -> 149 ms; in 0.1.8 and 0.1.9 a smaller call, then a larger one, every gene).
- Against 0.1.9, best of 5 ms, `pca_gpu` 4 threads, input in host memory; scores identical (sha256) in every case.
  Input in device memory is unchanged (H100 p700k k50 75.3 / 75.3, fullX k50 33.3 / 33.2, fullX4 96.2 / 96.2):

  | GPU (CPU) | fullX k50 | fullX k30 | fullX4 k50 | p700k k50 | tiled8 k30 | Lymph k50 | Lymph k30 | pbmc68k k50 | pbmc68k k10 |
  |---|---|---|---|---|---|---|---|---|---|
  | H100 (Xeon 8462Y+) | 156.4 -> 86.1 | 152.2 -> 80.3 | 600 -> 300 | 152.5 -> 124.3 | 262 -> 221 | 44.0 -> 40.2 | 38.7 -> 34.8 | 26.2 -> 24.8 | 12.4 -> 11.4 |
  | RTX 2080 Ti (EPYC 7502P) | 278 -> 173 | 268 -> 154 | 1074 -> 638 | 343 -> 329 | 634 -> 596 | 104.8 -> 101.1 | 88.9 -> 83.6 | 51.8 -> 49.2 | 26.6 -> 25.6 |
  | L40S (Xeon 6426Y) | 175 -> 96 | 167 -> 93 | 645 -> 365 | 172 -> 150-157 | 288 -> 258 | same | 41.4 -> 38.1 | | 18.5 -> 17.5 |

  L40S: from round-10 jobs against 0.1.9's code (fullX k50 / k30 in one job each; fullX4 against round 10's first
  commits, which had the touched pages and the chunks already; the others in the round's first A/B). RTX 3090 (round
  9's open check): 0.1.9 against 0.1.8 p700k 170.1 -> 167.5 and tiled8 322 -> 315 on device input, the same bits, so
  the leaner Gram loop stays on for consumer Ampere.
- Python's and C's APIs are 0.1.9's (the GPU library adds `epg_on_rows`; an older one without it is still loaded, its
  scores come back in one piece); `eca_pca_version()` returns `"0.1.10"`.

Round 10 experiments (all kept the bits):

- **Rejected: non-temporal stores in K1's copy** (micro, EPYC 7543, 150M entries, 4 threads: 19 -> 69 ms).
- **Rejected: 4 or 8 slots per thread instead of 2**: L40S p700k 155.7 -> 150.3-152.3 (K1 63 -> 56 ms), H100 124.7-126.8
  -> 127.5-128.1, fullX k50 the same on both; 2-4x the page-locked memory.
- **Not pursued: values as 16-bit integers when integral**: the benchmark matrices and ECA-RSI's input are
  log-normalised.
- PCIe with page-locked memory: H100 node 55 GB/s each way; L40S node 25.1 to the device, 26.3 back. H100 p700k: K1
  41 ms of 41.5 ms of preparation, bound by the CPU (its 900 MB take 17 ms on the bus); 8 threads instead of 4 did not
  help p700k on H100, tiled8 77 -> 71 ms.
- Where fullX k50's time goes (H100, host input, 86 ms): K1 select 56 ms (35.6M of 300.6M entries; the device copies
  them meanwhile), the GPU about 30. With the input in device memory the same call takes 33 ms.

## 0.1.9: a leaner sparse Gram kernel on Ampere and later

- **The sparse pairs of the Gram matrix (a rank at or past D) by a leaner loop on Ampere and later** (`sgramf`, compute
  capability 8.0 on). Nsight Compute on H100 (p700k k50): 0.1.8's kernel was bound by instruction issue (0.74-0.81
  issued per scheduler, DRAM 3%, one block per SM by shared memory), ~19 SASS instructions a product (divergence
  bookkeeping, address recomputation, the i >= j branch), and 41% of lanes busy on Lymph (a row's A chunk shorter than
  32 left the other lanes idle). The new loop spreads a short chunk's na x nb products over all 32 lanes, adds without
  branches (a lane with no product adds 0 to a slot of its own), takes shared addresses from one base and tests
  i >= j only where the B tile reaches into the A tile. Same products, rounded the same way into the same integer sums:
  the same bits as 0.1.8 on every GPU. Volta and Turing keep 0.1.8's kernel (RTX 2080 Ti: the new loop 2-23% slower
  on the large cases).
- Against 0.1.8, best of 5 ms, `pca_gpu` 4 threads, input in device memory (from host memory in brackets), scores
  identical (sha256) in every case:

  | GPU | p700k k50 | tiled8 k30 | Lymph k50 | Lymph k30 | pbmc68k k50 | pbmc68k k10 |
  |---|---|---|---|---|---|---|
  | H100 | 84.5 -> 75.4 (163 -> 152) | 164.7 -> 147.1 (280 -> 263) | 31.7 -> 29.4 (46.6 -> 44.0) | 26.6 -> 24.6 | 22.4 -> 21.4 | 9.5 -> 8.5 (13.2 -> 12.3) |
  | L40S | 90.7 -> 88.7 (173 -> 171) | 171.3 -> 165.2 (294 -> 288) | 32.3 -> 32.4 | 25.7 -> 25.8 | 21.4 -> 20.9 | 8.2 -> 7.8 |
  | RTX 2080 Ti | 346 -> 350 (host) | 634-646 -> 635-655 | 105-109 -> 108-110 | | | (old kernel: noise) |
  | V100S | 285-290 -> 285 (host) | 520-526 -> 525 | 85-94 -> 84-86 | | | (old kernel: noise) |

  H100 sparse part (profile): p700k 37.1 -> 27.9 ms, tiled8 81.8 -> 64.6, Lymph 9.8 -> 8.0, pbmc68k k10 2.75 -> 1.86;
  L40S p700k 26.1 -> 23.1.
- Python's and C's APIs are 0.1.8's; `eca_pca_version()` returns `"0.1.9"`.

Round 9 experiments (all kept the bits unless said otherwise):

- **Variants of the sparse kernel** (best ms / sparse ms; SG0 = 0.1.8, SG1 = lanes spread only, SG2 = lean loop only,
  SG3 = both, shipped as `sgramf`): H100 p700k 84.5/37.1, 78.4/31.0, 76.1/28.7, 76.3/27.9; tiled8 163.7/81.8,
  154.1/71.6, 147.2/64.8, 147.0/64.6; L40S p700k SG0 91.8/26.1, SG3 89.4/23.1; RTX 2080 Ti p700k 241.4, 251.1, 246.9,
  251.1 and tiled8 479, 521, 482, 522 (so Turing and Volta keep SG0).
- **Rejected: a larger D** (the split's cost weight RHO 55 -> 80): D 768 -> 1024 cuts the sparse part (H100 37.0 -> 30.6
  ms) but the dense ranks past TBMAX go through SSYRK (15.4 -> 28.5 ms): p700k 84.8 -> 91.4 ms on H100, 91.6 -> 97.2
  on L40S, and other bits (sin 6e-6 against RHO 55).
- **Rejected: the off-split entries copied tile-major** (A and B tiles contiguous before the kernel): H100 within 1%
  (p700k 84.8 -> 85.0), L40S 1-6% slower (p700k 91.1 -> 93.0, tiled8 169.5 -> 175.4).
- **Not pursued:** dropping cuBLAS (small inputs go to the CPU and ECA's Harmony loads it anyway); the CPU route's small
  per-sample cases (EPYC 8224P 2 threads, osp_small 62 ms: operator 17, reorthogonalisation 11, orthogonalisation 8,
  checks 18 = `dsyevd` of m <= 200), where a gain needs another eigensolver and so other bits. CPU Lymph k50 4 threads
  (EPYC 7543) 423 ms: operator 303, preparation 58, scores 28.
- Where the time goes on the GPU (H100 p700k k50, input in device memory, 85 ms in 0.1.8): dense Gram 15.4, sparse
  37.0, Chebyshev 6.0, projection 6.9, transform 9.0, statistics 5.1, selection 4.8, Rayleigh-Ritz 1.7.
- Against rapids-singlecell's covariance PCA on the same device input (best ms, eca 0.1.8 / rsc): H100 Lymph k50 34 /
  112, pbmc68k k10 11.1 / 83, tiled8 k30 222 / 382, p700k k50 156 / 224; L40S 38.2 / 107.6, 14.4 / 70.9, 233 / 419,
  162 / 227; eca's subspace sin 1e-7 to 1e-5, rsc's 3e-5 to 1.8e-3.

## 0.1.8: the first GPU call faster, cuSOLVER loaded only when needed

- **cuSOLVER loaded on a fallback only.** The GPU library no longer links cuSOLVER: it is loaded (`dlopen`, through
  the same RUNPATH) by the first call that needs it: Cholesky before Turing (V100) or past 320 columns, `ssyevdx` when
  the Chebyshev solve does not converge, Householder QR when CholQR fails. Linked, it and what it pulls in (cuSPARSE,
  nvJitLink) cost ~300 ms of each process's first call where the CUDA libraries are read anew, as in a fresh
  `apptainer exec` (the image's squashfs; L40S: cuBLAS alone 265 ms, with cuSOLVER's chain 570). Where every call
  needs it (Volta, or k above 144) it is loaded and its workspace taken with the
  call's other device memory, as before. When it cannot be loaded or there is no device memory for it, the call runs
  on the CPU, as with any other lack of room.
- **Every staging area with all genes kept goes through the ring of page-locked slots** (0.1.6 used it above 1 GB
  only): warm calls as fast as with the page-locked staging area (L40S, medians: Lymph k50 56.0 / 56.1 ms, tiled8 k30
  304.5 / 304.0, same bits), and a process's first call pins a few slots instead of the whole area (Lymph: 214 MB,
  60-118 ms). With an HVG mask nothing changes.
- First call of a process in a fresh `apptainer exec` (Lymph k50 / pbmc68k k10, `pca_gpu`, 4 threads, median of 3):
  L40S 953 / 879 -> 599 / 566 ms, RTX 2080 Ti 1552 / 1525 -> 921 / 857, H100 2276 / 2246 -> 1971 / 1891, V100S
  (Cholesky through cuSOLVER on every call) 1588 / 1563 -> 1548 / 1548. Warm, best of 5 against 0.1.7: Lymph k50
  -6% (L40S, 2080 Ti, H100), pbmc68k k10 -15% (L40S, H100), -7% (2080 Ti); the large cases within 2%; same bits
  everywhere, accuracy (45 cases R1/R2) and the suite (53, plain and forced onto the GPU) unchanged on all four.
  Python's and C's APIs are 0.1.7's; `eca_pca_version()` returns `"0.1.8"`.

## 0.1.7: less memory with an HVG mask, a C entry for a subset of rows, a C header

- **Peak memory with an HVG mask lower, by up to 5x.** K1 selects into a staging area as large as the input (one pass,
  each block of ~2^20 input entries at its own offset); with an HVG mask each block writes only the start of its part,
  and the huge pages asked for there (for the all-genes case) held 2 MB per block. Such a staging area now has
  4 KiB pages (`MADV_NOHUGEPAGE`, also where THP is "always"), so only what is written takes memory. Lymph_Node, all
  42,128 genes + 3,000 HVGs (122,695 cells, 300M nonzeros), k 50, 4 threads: peak above the call's start 263 MB on the
  CPU and 207 MB through `pca_gpu` on two L40S nodes; 0.1.6 took 1414 / 1336 MB on one and 343 / 286 MB on the other
  (as many huge pages as the node grants). Time and bits unchanged (493 / 177 ms both). With every gene kept (the
  staging area is written whole) nothing changes.
- **`ep_run_rows`** (C, for eca-olap): the PCA of a subset of rows of a CSR without copying it, rows given as strictly
  increasing row numbers. The bits of `ep_run` on a copy of those rows, for any thread count; only those rows are
  read and checked. Half of the Lymph_Node rows above: peak +120 MB, 265 ms.
- **A C library without Python, a C header and a version.** The wheel carries `eca_pca/libeca_pca.so` and
  `libeca_pca_v4.so` (AVX512-FP16): the engines of `_core` / `_core_v4` without the Python binding, linked against the
  C and C++ runtimes only (the manylinux2014 wheel's against glibc 2.17 alone, libstdc++ inside); the GPU library is
  found next to them.
  `eca_pca/eca_pca_capi.h` declares their entry points (`eca_pca_version`, `ep_init`, `ep_run`, `ep_run_rows`), modes
  and return codes, and says how to load them (numpy's OpenBLAS first, as `ep_init` finds it in the process);
  `eca_pca_version()` returns `"0.1.7"` (a library without it is older; `ep_run` gained `dev, alloc, actx` in 0.1.6).
  Python's API is 0.1.6's.

## 0.1.6: pca_gpu on a matrix in device memory, large host inputs faster, Pascal dropped

- **Device input.** `pca_gpu(X, hvg, k)` also takes X as a `cupyx.scipy.sparse` matrix in device memory (CSR as it is,
  others through `.tocsr()`; float32 / float64 values, int32 / int64 indices; hvg a numpy or cupy array) and returns
  a cupy array (float32, cells x k). The HVG selection runs on the device (one warp per row: count, scan, write), so
  nothing crosses to the host: 1.3-2.7x faster than the same call from the host copy (table). The same route rule
  and the same bits as for `X.get()`; where that route is the CPU (a small X, no usable GPU, no device memory),
  X is copied to the host for it and the scores come back as a cupy array with the CPU's bits. The engine's device
  memory comes from cupy's allocator, so it shares cupy's pool or RMM's (rapids-singlecell's setting) instead of
  needing memory outside it; if that allocator has no room the call runs on the CPU. A row out of order or with
  duplicates is summed on a copy and run again, as for host input; NaN / Inf raise ValueError. The call waits for
  all work queued on the device.
- **Host input over 1 GiB of staging** (every gene kept, e.g. 981,560 cells x 3,000 HVGs) goes to the device through
  a ring of page-locked slots: each K1 block selects into a slot that is copied to the device while K1 selects the
  rest, instead of into 1.7 GB of fresh memory that was then registered and copied after K1. That case (k 30, 4
  threads): L40S 496 -> 304 ms, H100 474 -> 285 ms (0.1.5's table; in this round's A/B jobs 0.1.5 took 741 and
  458 ms). An input with explicit zeros runs without the ring, as before.
- **Pascal (P100, TITAN Xp) is no longer supported** (owner 2026-12-08): no sm_60 / sm_61 code in the library, and a
  card below compute capability 7.0 counts as no device, so `pca_gpu` runs on the CPU there. V100, RTX 2080 Ti, A100 /
  A30, RTX 3090 / A40, L40S and H100 stay.
- **Bits.** Host input gives 0.1.5's bits, CPU and GPU (45 accuracy cases on L40S; A/B on every card below; 33 edge
  cases at 1-8 threads on Skylake 5118 and Zen2 7502). Device input gives the host route's bits on the same card, for
  any thread count. Every pca case of the accuracy set passes R1 and R2 on L40S, V100, H100 and RTX 2080 Ti.

`pca_gpu` from host input (0.1.5 -> 0.1.6) and from device input (0.1.6), 4 threads, warm, best of 5:

| | L40S + Gold 6426Y | H100 + Platinum 8462Y+ | V100 SXM2 + E5-2640 v4 | RTX 2080 Ti + EPYC 7502P |
|---|---|---|---|---|
| Lymph_Node HVG k 30 | 51 -> 50 / 26 ms | 42 -> 43 / 26 ms | 96 -> 96 / 55 ms | 150 -> 148 / 67 ms |
| Lymph_Node HVG k 50 | 56 -> 58 / 33 ms | 48 -> 47 / 32 ms | 107 -> 106 / 64 ms | 167 -> 165 / 79 ms |
| pbmc68k k 50 | 33 -> 36 / 22 ms | 27 -> 28 / 22 ms | 53 -> 53 / 39 ms | 65 -> 67 / 43 ms |
| pbmc68k k 10 | 22 -> 22 / 8 ms | 14 -> 14 / 10 ms | 27 -> 27 / 17 ms | 39 -> 39 / 18 ms |
| 981,560 cells, all 3,000 genes, k 30 | 496 -> 304 / 173 ms | 474 -> 285 / 164 ms | - / 657 / 377 ms | - / 1063 / 485 ms |
| 700,000 cells x 2,000 genes k 50 | 180 / 91 ms | 162 / 84 ms | 364 / 183 ms | 578 / 247 ms |

(The last row and the 0.1.6 host times of the V100 / 2080 Ti large case: 0.1.6 only, host / device.)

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
