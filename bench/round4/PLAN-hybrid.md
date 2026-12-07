# Hybrid Gram in engine.cu: plan (round 4, 2026-12-07)

The prototype (hyb.py) on L40S. All times are for the Gram step.

| input | engine now | int32 v4, all sparse | hybrid, estimated with the engine's SSYRK rate |
|---|---|---|---|
| Lymph | 33 ms | 28 ms, err 9.7e-6 | about 23 ms, d 768-1536 |
| pbmc68k | 19.5 ms | 7.4 ms, err 2.5e-5 | about 7 ms, d 256 |
| scrublet_large | about 2.3 ms | 4.0 ms | no gain: keep the dense path |

On densest pairs (block scale 2^-8), v4 alone loses accuracy: count data give few distinct products, so their rounding
errors add up instead of cancelling. The hybrid sends those pairs to SSYRK, which leaves the error at the engine's
1.3e-5.

## Engine facts that shape it
- xform already writes S: xh[e] = clip((x - m) / sd) - c0 on the pattern, exact zeros elsewhere.
- C = (S^T S - n mu mu^T) / (n - 1). No rank-one terms in c are needed (the prototype's 1c^T + S form is not the
  engine's).
- Dense columns (2 cnt > n) are shifted by s in the panels. For i >= d (s_i = 0) the shifted G is
  S^T S_ij - n s_j mu_i, so `centre` with d = mu - s gives S^T S_ij - n mu_i mu_j either way. In centre, for
  max(i, j) >= d, use v = (StS * 2^-F - n mu_a mu_b) / (n - 1).
- Require d >= the number of shifted genes (rounded up to IB = 256).

## Steps
1. rank: genes by cnt descending, ties by index. Computed on the host; cnt is already copied back. Upload rank and inv.
2. tiles kernel (warp per row): histogram of rank[idx] >> 5, warp scan, off (uint16, n x (n32 + 1)).
3. xform also writes S2/idx2 (permuted id, uint16) at off + a shared per-row cursor. The order within a tile is free,
   since the sums are in integers. Add q_j = sum v^2 as fp64 panel partials (deterministic) for the int32 block scales.
4. Dense part: densify only the columns with rank < d, into a d-wide panel; SSYRK d x d; reduce into a d x d fp64
   region.
5. Sparse part: sgram4 (int32 shared, fb per block = floor(log2((2^31 - n) / sqrt(qA qB))), min F), pairs with
   A >= d / IB, flushed into int64 StS. StS can reuse the ring buffer: 8 g^2 <= 4 KRING g^2.
6. centre gathers through rank, so C comes out in the original gene order. cheb, RR, projection and the host code
   stay unchanged.
7. Choose d with a cost model:
   - dense n d^2 / 2 / Rd, plus sparse sum of tile-pair pairs / Rs;
   - pairs per tile pair are exact from the tile histogram, as M^T M by SGEMM, deterministic;
   - Rd and Rs per card class, from the 2080 Ti run (54978219) and L40S;
   - fall back to all-dense (today's path, today's bits) when that is cheaper (scrublet_large).
8. epg_bytes, the memory model (tests compare it with the allocation), the test suite, accuracy R1/R2, determinism
   across 1/2/4/8 threads, and L40S / V100S / 2080 Ti timings.
