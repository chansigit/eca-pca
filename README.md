# eca-pca

The PCA of ECA-RSI (owner 2026-12-05: "我希望我们自己接管PCA，写一套自己的eca-pca").

**0.0.x is a stand-in** with the API the real engines will keep: the CPU runs brisc's IRLBA (brisc is imported, not
copied; MIT, Michael Wainberg and Keon Arbabi), and `pca_gpu` forwards to the CPU. Our own CPU and GPU engines, as fast
as we can make them, come in a later version.

```python
import eca_pca
X_pca = eca_pca.pca(X, hvg, 50)             # log-normalised cells x genes, boolean HVG mask -> float32 cells x 50
X_pca = eca_pca.pca_gpu(X, hvg, 50)         # the same on the GPU (0.0.x: on the CPU)
pcs = eca_pca.pcs(X, 30, scale=True)        # the centred PCA of any cells x genes matrix
```

`pca` takes X already normalised and log-transformed (scanpy's `normalize_total(target_sum=1e4)` and `log1p`, done
once and reused) and does what depends on the HVGs: scanpy's `scale(max_value=10)` on `X[:, hvg]`, then the PCA. The
scaled and clipped matrix is never densified (a centred PCA ignores one constant per gene, so the zeros keep their
place). Every function takes `num_threads` (default: the CPUs of the process's affinity mask) and leaves the mask as it
found it.

Tests: `python -m pytest tests` with brisc, scanpy and polars installed.

## What ECA-RSI relies on (ECA-RSI 0033, 2026-12-05)

eca-rsi calls `pca` / `pca_gpu` from `cellgraph.pca` and `pcs(..., scale=True)` from `cellgraph.scrublet`, pinned by
wheel sha256 in its science lock. Every later version keeps:

1. the three signatures and the `num_threads` keyword;
2. float32 output;
3. the caller's CPU affinity restored before return;
4. `pcs(..., scale=True)` centres and scales by itself (Scrublet needs it);
5. the same result for any thread count: the gate compares runs across CPU grants. 0.0.2 is tested only to 1e-4
   up to sign, 1 thread against 2 (`test_gpu_entry_and_threads_give_the_cpu_result`), not bit for bit.

A release goes to the ECA-RSI development session (`ECA-RSI持续开发`) as the tag, the wheel's sha256 and what changed;
it updates the lock, the images and the gate. eca-rsi does not edit this repository.
