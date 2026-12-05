# eca-pca

The PCA of ECA-RSI (owner 2026-12-05: "我希望我们自己接管PCA，写一套自己的eca-pca").

**0.0.x is a stand-in** with the API the real engines will keep: the CPU runs brisc's IRLBA (brisc is imported, not
copied; MIT, Michael Wainberg and Keon Arbabi), and `pca_gpu` forwards to the CPU. Our own CPU and GPU engines, as fast
as we can make them, come in a later version.

```python
import eca_pca
X_pca = eca_pca.pca(counts, hvg, 50)        # cells x genes counts, boolean HVG mask -> float32 cells x 50
X_pca = eca_pca.pca_gpu(counts, hvg, 50)    # the same on the GPU (0.0.x: on the CPU)
pcs = eca_pca.pcs(X, 30, scale=True)        # the centred PCA of any cells x genes matrix
```

`pca` is the PCA of scanpy's `normalize_total(target_sum=1e4)`, `log1p`, `scale(max_value=10)` on the HVGs and `pca`:
the scaled and clipped matrix is never densified (a centred PCA ignores one constant per gene, so the zeros keep their
place). Every function takes `num_threads` (default: the CPUs of the process's affinity mask) and leaves the mask as it
found it.

Tests: `python -m pytest tests` with brisc, scanpy and polars installed.
