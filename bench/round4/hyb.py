"""Hybrid Gram prototype (genes by nnz; SSYRK on the top d, the sparse int64 kernel on the rest). From the sparse Gram prototype: Xh = 1 c^T + S (S: X's pattern), G = S^T S + c s^T + s c^T + n c c^T, S^T S from fp32 products
quantized to int64 (2^-F) and added with integer atomics (order free, so deterministic), per lower tile pair of genes in
shared memory. Accuracy vs fp64 dense, and vs the engine's scheme (fp32 Gram per 1024-row panel, fp64 sum).
python hyb.py NAME [d,d,...]"""
import sys, numpy as np, cupy as cp, cupy.cublas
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
S2SRC = r'''__global__ void colsum(const int* idx, const float* S, long long nnz, float scale, unsigned long long* s) {
  const long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (e < nnz) atomicAdd(&s[idx[e]], (unsigned long long)__float2ll_rn(S[e] * scale));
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
'''
K3 = r'''
__global__ void regroup(const long long* ptr, const int* idx, const float* S, const float* xh, const int* rank, int n, int n32,
                        unsigned short* off, int* idx2, float* S2, float* xh2) {
  extern __shared__ int hs[];
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * (blockDim.x >> 5) + w;
  if (r >= n) return;
  int* h = hs + w * (n32 + 1);
  for (int t = lane; t <= n32; t += 32) h[t] = 0;
  __syncwarp();
  const long long p0 = ptr[r], p1 = ptr[r + 1];
  for (long long e = p0 + lane; e < p1; e += 32) atomicAdd(&h[rank[idx[e]] >> 5], 1);
  __syncwarp();
  int carry = 0;
  for (int t0 = 0; t0 <= n32; t0 += 32) {
    const int t = t0 + lane, v = t < n32 ? h[t] : 0;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (t <= n32) { off[(long long)r * (n32 + 1) + t] = (unsigned short)(carry + x - v); h[t] = carry + x - v; }
    carry += __shfl_sync(0xffffffffu, x, 31);
  }
  __syncwarp();
  for (long long e = p0 + lane; e < p1; e += 32) {
    const int c = rank[idx[e]]; const long long q = p0 + atomicAdd(&h[c >> 5], 1);
    idx2[q] = c; S2[q] = S[e]; xh2[q] = xh[e];
  }
}
__global__ void colsq(const int* idx, const float* S, long long nnz, float scale, unsigned long long* q) {
  const long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (e < nnz) atomicAdd(&q[idx[e]], (unsigned long long)__float2ll_rn(S[e] * S[e] * scale));
}
__global__ void sgram4(const long long* ptr, const int* idx, const float* S, const unsigned short* off, const int* pairs,
                       const int* fb, int n, int n32, int IB, int rs, int F, unsigned long long* G, int g) {
  extern __shared__ unsigned int sh4[];
  const int a = pairs[2 * blockIdx.x], b = pairs[2 * blockIdx.x + 1], f = fb[blockIdx.x];
  const float scale = exp2f((float)f);
  for (int e = threadIdx.x; e < 32 * IB; e += blockDim.x) sh4[e] = 0;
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
          if (act && ac >= cj) atomicAdd(&sh4[(cj - J0) * IB + (ac - I0)], (unsigned int)__float2int_rn(av * bj * scale));
        }
      }
    }
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 32 * IB; e += blockDim.x) {
    const int gj = J0 + e / IB, gi = I0 + e % IB; const long long v = (int)sh4[e];
    if (gi < g && gj < g && v) atomicAdd(&G[(long long)gi * g + gj], (unsigned long long)(v * (1ll << (F - f))));
  }
}

__global__ void tilecnt(const long long* ptr, const int* idx, const int* rank, int n, int n32, int* cnt) {
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (r >= n) return;
  for (long long e = ptr[r] + (threadIdx.x & 31); e < ptr[r + 1]; e += 32) atomicAdd(&cnt[(long long)r * n32 + (rank[idx[e]] >> 5)], 1);
}
__global__ void scatter(const long long* ptr, const int* idx, const float* S, const float* xh, const int* rank, int n, int n32,
                        const unsigned short* off, int* cur, int* idx2, float* S2, float* xh2) {
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (r >= n) return;
  for (long long e = ptr[r] + (threadIdx.x & 31); e < ptr[r + 1]; e += 32) {
    const int c = rank[idx[e]], t = c >> 5, q = ptr[r] + off[(long long)r * (n32 + 1) + t] + atomicAdd(&cur[(long long)r * n32 + t], 1);
    idx2[q] = c; S2[q] = S[e]; xh2[q] = xh[e];
  }
}
__global__ void densify(const long long* ptr, const int* idx2, const float* xh2, const unsigned short* off, int n32, int td,
                        int r0, int rows, int d, float* D) {
  const int rr = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (rr >= rows) return;
  const int r = r0 + rr; const long long p = ptr[r]; const int m = off[(long long)r * (n32 + 1) + td];
  for (int e = threadIdx.x & 31; e < m; e += 32) D[(long long)rr * d + idx2[p + e]] = xh2[p + e];
}
__global__ void sgram3(const long long* ptr, const int* idx, const float* S, const unsigned short* off, const int* pairs,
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
      float bv = 0.f; int bc = 0x7fffffff;
      if (jb + lane < lb) { bv = S[p + b0 + jb + lane]; bc = idx[p + b0 + jb + lane]; }
      const int nb = min(32, lb - jb);
      for (int ib = 0; ib < la; ib += 32) {
        float av = 0.f; int ac = -1;
        if (ib + lane < la) { av = S[p + a0 + ib + lane]; ac = idx[p + a0 + ib + lane]; }
        const int na = min(32, la - ib), np = na * nb;
        for (int q = lane; q - lane < np; q += 32) {
          const int j = q / na, i = q - j * na;
          const float ai = __shfl_sync(0xffffffffu, av, i & 31), bj = __shfl_sync(0xffffffffu, bv, j & 31);
          const int ci = __shfl_sync(0xffffffffu, ac, i & 31), cj = __shfl_sync(0xffffffffu, bc, j & 31);
          if (q < np && ci >= cj) atomicAdd(&sh[(cj - J0) * IB + (ci - I0)], (unsigned long long)__float2ll_rn(ai * bj * scale));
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
'''

mod = cp.RawModule(code="extern \"C\" {\n" + S2SRC + K3 + "\n}\n", options=("-std=c++14",))
k_cs, k_sg2, k_cnt, k_sc, k_dn, k_sg3, k_rg, k_sq, k_sg4 = (mod.get_function(f) for f in ("colsum", "sgram2", "tilecnt", "scatter", "densify", "sgram3", "regroup", "colsq", "sgram4"))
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
ev = [cp.cuda.Event() for _ in range(6)]
# genes by nnz, descending (ties by index): the dense genes first
cnth = cp.asnumpy(cnt); order = np.argsort(-cnth, kind="stable"); rankh = np.empty(g, np.int32); rankh[order] = np.arange(g)
rank = cp.asarray(rankh); oc = cp.asarray(order)
c2 = c[oc]; Gref2 = Gref[oc][:, oc]; n32 = (g + 31) // 32
xh32 = xh.astype(cp.float32); c2f = c2.astype(cp.float32)
low2 = low
def err2(Gx): return float(cp.max(cp.abs(cp.where(low2, Gx - Gref2, 0)))) / scl
FQ = F
def prep():
    off = cp.empty(n * (n32 + 1), cp.uint16); idx2 = cp.empty(nnz, cp.int32); S2 = cp.empty(nnz, cp.float32); xh2 = cp.empty(nnz, cp.float32)
    k_rg(((n + 7) // 8,), (256,), (ptr, idx, S, xh32, rank, np.int32(n), np.int32(n32), off, idx2, S2, xh2), shared_mem=8 * (n32 + 1) * 4)
    s = cp.zeros(g, cp.uint64); k_cs(((nnz + 255) // 256,), (256,), (idx2, S2, np.int64(nnz), np.float32(2.0 ** F), s))
    q = cp.zeros(g, cp.uint64); k_sq(((nnz + 255) // 256,), (256,), (idx2, S2, np.int64(nnz), np.float32(2.0 ** FQ), q))
    return off, idx2, S2, xh2, s, q
def dense(d, off, idx2, xh2, R=1024):
    Gd = cp.zeros((d, d)); out = cp.empty((d, d), cp.float32); D = cp.empty((R, d), cp.float32)
    for r0 in range(0, n, R):
        rows = min(R, n - r0); Dv = D[:rows]; Dv[...] = c2f[:d]
        k_dn(((rows + 7) // 8,), (256,), (ptr, idx2, xh2, off, np.int32(n32), np.int32((d + 31) // 32), np.int32(r0), np.int32(rows), np.int32(d), Dv))
        cp.cublas.syrk("T", Dv, out=out, lower=True); Gd += out
    return Gd
def run(d, kern, IB, rs, th):
    pr = [(A, B) for A in range(d // IB, (g + IB - 1) // IB) for B in range(min(n32, (A + 1) * IB // 32))]
    pa = cp.asarray(np.array([x[0] for x in pr], np.int64)); pb = cp.asarray(np.array([x[1] for x in pr], np.int64))
    smem = 32 * IB * (4 if kern is k_sg4 else 8); kern.max_dynamic_shared_size_bytes = smem; pairs = cp.asarray(np.array(pr, np.int32).ravel())
    times = []
    for rep in range(3):
        G = cp.zeros((g, g), cp.uint64)
        ev[0].record(); off, idx2, S2, xh2, s, q = prep(); ev[1].record()
        if pr and kern is k_sg4:  # per block: |sum_r round(S_ri S_rj 2^f)| <= sqrt(q_i q_j) 2^f + n/2 < 2^31 (Cauchy-Schwarz)
            qa = (q.view(cp.int64).astype(cp.float64) * 2.0 ** -FQ) * (1 + 1e-6) + 1e-30
            nb_ = (g + IB - 1) // IB; qA = cp.pad(qa, (0, nb_ * IB - g)).reshape(nb_, IB).max(1); qB = cp.pad(qa, (0, n32 * 32 - g)).reshape(n32, 32).max(1)
            fbv = cp.minimum(cp.floor(cp.log2((2.0 ** 31 - n) / cp.sqrt(qA[pa] * qB[pb]))), F).astype(cp.int32)
        Gd = dense(d, off, idx2, xh2) if d else None; ev[2].record()
        if pr and kern is k_sg4 and rep == 0: print('    fb range', int(fbv.min()), int(fbv.max()), 'F', F)
        if pr and kern is k_sg4: kern((len(pr), rs), (th,), (ptr, idx2, S2, off, pairs, fbv, np.int32(n), np.int32(n32), np.int32(IB),
                                          np.int32(rs), np.int32(F), G, np.int32(g)), shared_mem=smem)
        elif pr: kern((len(pr), rs), (th,), (ptr, idx2, S2, off, pairs, np.int32(n), np.int32(n32), np.int32(IB), np.int32(rs),
                                          np.float32(2.0 ** F), G, np.int32(g)), shared_mem=smem)
        ev[3].record()
        StS = G.view(cp.int64).astype(cp.float64) * 2.0 ** -F; sv = s.view(cp.int64).astype(cp.float64) * 2.0 ** -F
        Gs = StS + cp.outer(c2, sv) + cp.outer(sv, c2) + n * cp.outer(c2, c2)
        if d: Gs[:d, :d] = Gd
        ev[4].record(); ev[4].synchronize()
        times.append([cp.cuda.get_elapsed_time(ev[i], ev[i + 1]) for i in range(4)])
        if rep == 0: h0 = G.copy(); d0 = Gd.copy() if d else None
    t = np.min(np.array(times), axis=0)
    same = bool(cp.array_equal(h0, G)) and (d == 0 or bool(cp.array_equal(d0, Gd)))
    print(f"d {d:4d} {'v3' if kern is k_sg3 else 'v4' if kern is k_sg4 else 'v2'} IB {IB} rs {rs} th {th} blocks {len(pr):4d}: prep {t[0]:.2f}  dense {t[1]:.2f}  "
          f"sparse {t[2]:.2f}  finish {t[3]:.2f}  total {t.sum():.2f} ms  err {err2(Gs):.2e}  same bits {same}", flush=True)
ds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(0, g, 256)) + [g]
for d in ds:
    if d == g: run(d, k_sg2, 256, 4, 1024); continue
    run(d, k_sg2, 256, 4, 1024); run(d, k_sg4, 256, 4, 1024)
    if d in (0, 1536): run(d, k_sg4, 512, 4, 1024); run(d, k_sg4, 256, 8, 1024)
