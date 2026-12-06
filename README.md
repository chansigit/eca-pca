# eca-pca

The PCA of ECA (owner 2026-12-05: "我希望我们自己接管PCA，写一套自己的eca-pca"; the goal: the fastest sparse PCA on
CPU and GPU for k = 10-50).

```python
import eca_pca
X_pca = eca_pca.pca(X, hvg, 50)             # log-normalised cells x genes, boolean HVG mask -> float32 cells x 50
X_pca = eca_pca.pca_gpu(X, hvg, 50)         # the same, on the GPU when X is large and a GPU is usable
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

## 0.2.0.dev0 (unreleased): CPU tuning (DESIGN M3)

- Faster kernels and pool (column offsets as bytes, u16 where g <= 8192; contiguous ranges before stealing; K3
  reduced per gene block; K1 extremes only where needed), and on AVX512-FP16 CPUs the `_core_v4` engine. Below
  250,000 cells the bits are 0.1.1's on the same machine. Against 0.1.1 in one process, Lymph HVG k50 @1t / @4t:
  Skylake 5118 3.06 -> 2.82 / 0.94 -> 0.85 s, Zen3 7543 1.87 -> 1.70 / 0.55 -> 0.49 s, Sapphire Rapids 6426Y
  (`_core_v4`) 1.90 -> 1.48 / 0.53 -> 0.42 s; per-sample sizes weighted by ECA-RSI's calls 0.95x (Skylake), 0.91x
  (Zen3), 0.85x (Sapphire Rapids); 981,560 cells k30 @4t 0.80x / 0.72x (Skylake / Sapphire Rapids).
- From 250,000 cells (`pca`, `pcs(scale=True)`): the solve starts from the PCs of a 1/16 row subsample, which makes
  those calls 5-8% faster. Their bits differ from 0.1.x (still the same for any thread count; largest subspace angle
  to 0.1.1's 1.2e-5, no sign flips). `pcs(scale=False)` keeps 0.1.1's start and bits.
- float64 input: peak memory above the input 10 instead of 14 bytes per stored entry (981,560 cells: +4.27 -> +2.74
  GiB).
- Both engine modules are linked -Bsymbolic: the import works when Python loads extensions RTLD_GLOBAL (it failed on
  CPUs without AVX512-FP16).

## The GPU engine (0.2.0.dev0, M2)

`pca_gpu` runs K1 on the host exactly as `pca`, then decides from the shape and the device only (never the thread
count): the GPU when the CPU plan would be Lanczos (min(cells, HVGs) > 256), 2 (n_comps + 16) <= HVGs <= 4096, the
HVG part of X has at least NNZ_GPU nonzeros and the device has room. Otherwise it is `pca`, with `pca`'s bits; also
when `libeca_pca_gpu.so`, the CUDA libraries, the driver or a device are missing, or another process holds the
device (Sherlock's GPUs are exclusive-process; checked on every call), or the process is a fork()ed child of one that
used the GPU (CUDA does not work after fork; multiprocessing's default on Linux). No error, no warning: `ECA_PCA_PROFILE=1`
prints the reason. Once on the GPU, a CUDA error raises RuntimeError.

- `libeca_pca_gpu.so` (`src/gpu/engine.cu`, ships in the wheel next to `_core`) is loaded by the first call that goes
  to the GPU; `import eca_pca` and CPU-routed calls load no CUDA library. It needs the NVIDIA driver and the
  `nvidia-cublas-cu12` / `nvidia-cusolver-cu12` wheels (with cusparse, nvjitlink) in the environment, found through
  its RUNPATH `$ORIGIN/../nvidia/*/lib` (the compute image has them).
- K1 writes Xh (u16 gene numbers, float32 values) straight into a page-locked buffer that the process keeps for the
  next call (up to 1 GB; larger inputs are registered per call). On the device: H2D in row chunks overlapped with
  the Gram; the Gram from 1024-row SSYRK panels with only the dense columns shifted, summed in fp64 in panel order;
  the top k + 16 eigenvectors of the fp32 covariance (ssyevdx) refined by one fp64 Rayleigh-Ritz; signs by rule A;
  the scores with fp64 sums; D2H into the caller's array.
- Deterministic: the same bits run to run on one card and for any `num_threads` (cuBLAS pedantic, cuSOLVER
  deterministic, no floating-point atomics). Not the CPU's bits, and not across card models.

Measured (warm process; "GPU part" = from Xh in host memory to the result in host memory; M2 exit, 2026-12-06):

| | L40S | RTX 3090 | V100 | RTX 2080 Ti | TITAN Xp |
|---|---|---|---|---|---|
| Lymph_Node HVG k 30, GPU part | 107 ms | 195 ms | 216 ms | 246 ms | 337 ms |
| the same, `pca_gpu` end to end, 4 threads (`pca` on the node's CPU) | 223 ms (429) | 318 ms (511) | 456 ms (698) | 371 ms (511) | 592 ms (782) |
| 981,560 cells k 30, GPU part with all of Xh page-locked (bench/gpu_engine.py) | 402 ms | 750 ms | 949 ms | 1,001 ms | 1,265 ms |
| the same as `pca_gpu` runs it (Xh 1.7 GB > 1 GB: registered per call, fresh pages in K1) | 521 ms | | | 1,153 ms | |
| first call in a new process of the same container, over warm | +240-265 ms | +235-245 ms | +358-401 ms | +216-280 ms | +336-344 ms |

For comparison, the same L40S in the same job, from host memory to host memory, Lymph_Node k 30 / 981,560 cells:
torchdr.PCA 0.5 (covariance path) 277 ms / 1.91 s, rapids-singlecell 0.17 185 ms / 1.04 s; on the device alone 134 /
700 ms and 155 / 815 ms (both outside the accuracy gates, reports/torchdr.md). Every pca case of the accuracy set
passes R1 and R2 on the GPU on all five cards. The rapids-singlecell gate (GPU part <= 0.6x of rsc, DESIGN §8 M2) is
borderline: 0.59-0.60x at k 30 and 0.60-0.61x at k 50 against rsc in the same L40S job (verify-m2 job 54902571).

NNZ_GPU (3M HVG nonzeros) was calibrated on L40S + Xeon Gold 6426Y only. On an RTX 2080 Ti + EPYC 7502P at 8 threads,
Lymph_Node k 30 end to end is 347-353 ms on the GPU against 355-357 ms for `pca` (verify-m2 job 54902727): about 2%,
and inputs nearer 3M nonzeros may be slower there on the GPU.

Dependencies: numpy (scipy only for dense input); for the GPU route the NVIDIA driver and nvidia-cublas-cu12 /
nvidia-cusolver-cu12. Wheel: `cp311-abi3-manylinux_2_34_x86_64` (CPython 3.11+, glibc 2.34+, x86-64-v3 = AVX2+FMA,
every Sherlock node). It carries the engine twice: `_core` for x86-64-v3 and `_core_v4` for x86-64-v4, which the
import takes on AVX512-FP16 CPUs (Sapphire Rapids and later), where it is 1.07-1.17x faster.

Build (inside a Slurm job): `bash tools/build-gpu.sh` (host modules gcc/12.4.0 + cuda/12.4.0), then
`OUT=<dir> bash tools/build-wheel.sh` (python:3.12-trixie, auditwheel; CUDA libraries never vendored). Tests, in the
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
