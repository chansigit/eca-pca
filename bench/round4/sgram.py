"""Sparse Gram prototype: Xh = 1 c^T + S (S: X's pattern), G = S^T S + c s^T + s c^T + n c c^T, S^T S from fp32 products
quantized to int64 (2^-F) and added with integer atomics (order free, so deterministic), per lower tile pair of genes in
shared memory. Accuracy vs fp64 dense, and vs the engine's scheme (fp32 Gram per 1024-row panel, fp64 sum).
python sgram.py NAME [T,RS,THREADS ...]"""
import sys, numpy as np, cupy as cp
REFS = "/scratch/users/chensj16/eca-pca-dev/m1/refs"
SRC = r'''
extern "C" {
__global__ void offsets(const long long* ptr, const int* idx, int n, int nt, int T, unsigned short* off) {
  const long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (t >= (long long)n * (nt + 1)) return;
  const int r = t / (nt + 1), k = t % (nt + 1), key = k * T;
  long long lo = ptr[r], hi = ptr[r + 1];
  while (lo < hi) { const long long m = (lo + hi) >> 1; if (idx[m] < key) lo = m + 1; else hi = m; }
  off[t] = (unsigned short)(lo - ptr[r]);
}
__global__ void colsum(const int* idx, const float* S, long long nnz, float scale, unsigned long long* s) {
  const long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (e < nnz) atomicAdd(&s[idx[e]], (unsigned long long)__float2ll_rn(S[e] * scale));
}
__global__ void sgram(const long long* ptr, const int* idx, const float* S, const unsigned short* off, const int* pairs,
                      int n, int nt, int T, int g, int rs, float scale, unsigned long long* G) {
  extern __shared__ unsigned long long sh[];
  const int I = pairs[2 * blockIdx.x], J = pairs[2 * blockIdx.x + 1];
  for (int e = threadIdx.x; e < T * T; e += blockDim.x) sh[e] = 0;
  __syncthreads();
  const int I0 = I * T, J0 = J * T, lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int r0 = (long long)n * blockIdx.y / rs, r1 = (long long)n * (blockIdx.y + 1) / rs;
  for (int r = r0 + wid; r < r1; r += nw) {
    const unsigned short* o = off + (long long)r * (nt + 1);
    const long long p = ptr[r];
    const int a0 = o[I], la = o[I + 1] - a0, b0 = o[J], lb = o[J + 1] - b0, np = la * lb;
    for (int q = lane; q < np; q += 32) {
      const int i = q / lb, j = q - i * lb;
      const long long ea = p + a0 + i, eb = p + b0 + j;
      const int ci = idx[ea] - I0, cj = idx[eb] - J0;
      if (I == J && ci < cj) continue;
      atomicAdd(&sh[ci * T + cj], (unsigned long long)__float2ll_rn(S[ea] * S[eb] * scale));
    }
  }
  __syncthreads();
  for (int e = threadIdx.x; e < T * T; e += blockDim.x) {
    const int gi = I0 + e / T, gj = J0 + e % T;
    if (gi < g && gj < g && sh[e]) atomicAdd(&G[(long long)gi * g + gj], sh[e]);
  }
}

__global__ void sgram2(const long long* ptr, const int* idx, const float* S, const unsigned short* off, const int* pairs,
                       int n, int n32, int IB, int rs, float scale, unsigned long long* G, int g) {
  extern __shared__ unsigned long long sh[];
  const int a = pairs[2 * blockIdx.x], b = pairs[2 * blockIdx.x + 1];
  for (int e = threadIdx.x; e < 32 * IB; e += blockDim.x) sh[e] = 0;
  __syncthreads();
  const int I0 = a * IB, J0 = b * 32, ta0 = a * (IB / 32), ta1 = min(ta0 + IB / 32, n32);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int r0 = (long long)n * blockIdx.y / rs, r1 = (long long)n * (blockIdx.y + 1) / rs;
  for (int r = r0 + wid; r < r1; r += nw) {
    const unsigned short* o = off + (long long)r * (n32 + 1);
    const int a0 = o[ta0], la = o[ta1] - a0, b0 = o[b], lb = o[b + 1] - b0;
    if (la == 0 || lb == 0) continue;
    const long long p = ptr[r];
    for (int jb = 0; jb < lb; jb += 32) {
      float bv = 0.f; int bc = 0;
      if (jb + lane < lb) { bv = S[p + b0 + jb + lane]; bc = idx[p + b0 + jb + lane]; }
      const int nb = min(32, lb - jb);
      for (int ib = 0; ib < la; ib += 32) {
        const bool act = ib + lane < la;
        float av = 0.f; int ac = 0;
        if (act) { av = S[p + a0 + ib + lane]; ac = idx[p + a0 + ib + lane]; }
        for (int j = 0; j < nb; ++j) {
          const float bj = __shfl_sync(0xffffffffu, bv, j); const int cj = __shfl_sync(0xffffffffu, bc, j);
          if (act && ac >= cj) atomicAdd(&sh[(cj - J0) * IB + (ac - I0)], (unsigned long long)__float2ll_rn(av * bj * scale));
        }
      }
    }
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 32 * IB; e += blockDim.x) {
    const int gj = J0 + e / IB, gi = I0 + e % IB;
    if (gi < g && gj < g && sh[e]) atomicAdd(&G[(long long)gi * g + gj], sh[e]);
  }
}
}'''
mod = cp.RawModule(code=SRC, options=("-std=c++14",))
k_off, k_cs, k_sg, k_sg2 = (mod.get_function(f) for f in ("offsets", "colsum", "sgram", "sgram2"))
dev = cp.cuda.runtime.getDeviceProperties(0); print(dev["name"].decode(), "smem/block optin", dev["sharedMemPerBlockOptin"])

name = sys.argv[1]
z = np.load(f"{REFS}/{name}.npz"); n, g = map(int, z["shape"])
ptr = cp.asarray(z["indptr"].astype(np.int64)); idx = cp.asarray(z["indices"].astype(np.int32)); x = cp.asarray(z["data"].astype(np.float64))
nnz = int(ptr[-1])
cnt = cp.bincount(idx, minlength=g); s1 = cp.bincount(idx, weights=x, minlength=g); s2 = cp.bincount(idx, weights=x * x, minlength=g)
mu = s1 / n; sd = cp.sqrt(cp.maximum((s2 - n * mu * mu) / (n - 1), 0)); sd[sd == 0] = 1
c = cp.clip(-mu / sd, -10, 10)
xh = cp.clip((x - mu[idx]) / sd[idx], -10, 10)
S = (xh - c[idx]).astype(cp.float32)
print(f"{name}: n {n} g {g} nnz {nnz} density {nnz / n / g:.3f}")

# fp64 reference and the engine's scheme
import cupyx.scipy.sparse as csp
def dense(r0, r1, dt):
    A = csp.csr_matrix((xh - c[idx], idx, ptr), shape=(n, g))[r0:r1].toarray()
    return (A + c[None, :]).astype(dt)
Gref = cp.zeros((g, g)); Gold = cp.zeros((g, g))
for r0 in range(0, n, 8192):
    A = dense(r0, min(n, r0 + 8192), cp.float64); Gref += A.T @ A
    for q0 in range(0, A.shape[0], 1024):
        P = A[q0:q0 + 1024].astype(cp.float32); Gold += (P.T @ P).astype(cp.float64)
scl = float(cp.max(cp.abs(cp.diag(Gref))))
low = cp.tril(cp.ones((g, g), bool))
err = lambda Gx: float(cp.max(cp.abs(cp.where(low, Gx - Gref, 0)))) / scl
print(f"engine scheme (fp32 per 1024 rows, fp64 sum): max err / max diag = {err(Gold):.2e}")

Smax = float(cp.max(cp.abs(S))); F = int(np.floor(np.log2(2.0 ** 62 / (n * Smax * Smax))))
print(f"max|S| {Smax:.2f}  F {F}")
ev = [cp.cuda.Event() for _ in range(4)]
def run(cfg):
    v, T, rs, th = cfg.split(","); T, rs, th = int(T), int(rs), int(th)
    if v == "v1": smem, nt = T * T * 8, (g + T - 1) // T; pr = [(I, J) for I in range(nt) for J in range(I + 1)]; ntab = nt
    else: smem, ntab = 32 * T * 8, (g + 31) // 32; pr = [(A, B) for A in range((g + T - 1) // T) for B in range(min(ntab, (A + 1) * T // 32))]
    if smem > dev["sharedMemPerBlockOptin"]: print(cfg, "skip: smem", smem); return
    kern = k_sg if v == "v1" else k_sg2; kern.max_dynamic_shared_size_bytes = smem
    pairs = cp.asarray(np.array(pr, np.int32).ravel()); off = cp.empty(n * (ntab + 1), cp.uint16); tb = T if v == "v1" else 32
    times = []
    for rep in range(4):
        G = cp.zeros((g, g), cp.uint64); s = cp.zeros(g, cp.uint64)
        ev[0].record()
        k_off(((n * (ntab + 1) + 255) // 256,), (256,), (ptr, idx, np.int32(n), np.int32(ntab), np.int32(tb), off))
        k_cs(((nnz + 255) // 256,), (256,), (idx, S, np.int64(nnz), np.float32(2.0 ** F), s))
        ev[1].record()
        if v == "v1": kern((len(pr), rs), (th,), (ptr, idx, S, off, pairs, np.int32(n), np.int32(ntab), np.int32(T), np.int32(g),
                              np.int32(rs), np.float32(2.0 ** F), G), shared_mem=smem)
        else: kern((len(pr), rs), (th,), (ptr, idx, S, off, pairs, np.int32(n), np.int32(ntab), np.int32(T), np.int32(rs),
                              np.float32(2.0 ** F), G, np.int32(g)), shared_mem=smem)
        ev[2].record()
        StS = G.view(cp.int64).astype(cp.float64) * 2.0 ** -F; sv = s.view(cp.int64).astype(cp.float64) * 2.0 ** -F
        Gs = StS + cp.outer(c, sv) + cp.outer(sv, c) + n * cp.outer(c, c)
        ev[3].record(); ev[3].synchronize()
        times.append([cp.cuda.get_elapsed_time(ev[i], ev[i + 1]) for i in range(3)])
        if rep == 0: h0 = G.copy()
    t = np.min(np.array(times), axis=0)
    print(f"{v} T {T:3d} rs {rs:2d} threads {th:4d} blocks {len(pr):5d}: prep {t[0]:.2f} ms  sgram {t[1]:.2f} ms  finish {t[2]:.2f} ms  "
          f"err {err(Gs):.2e}  same bits over reps {bool(cp.array_equal(h0, G))}", flush=True)
for cfg in (sys.argv[2:] or ["v1,64,4,512", "v2,256,1,1024", "v2,256,2,1024", "v2,256,4,512", "v2,256,4,1024", "v2,128,4,512", "v2,192,2,1024"]):
    run(cfg)
