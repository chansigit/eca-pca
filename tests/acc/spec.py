"""The accuracy measures and gates of DESIGN v2 §2 (determinism-accuracy's spec_check, ported): an engine's scores S
(n x k) against the fp64 reference (eigenvalues lam, scores Sref) of the centred operator A - 1 mu^T, A sparse fp64.
Test code: numpy's linear algebra is fine here (the package itself does none, DESIGN v2 T-9)."""

import numpy as np
import scipy.sparse as sp

R2 = dict(rho=1e-6, theta=1e-6, lam=3e-5, orth=1e-5, knn=0.998, sign=1.0)  # + P <= 1e-5 + 1e-7 / gap_k


def operator(X, entry):
    """(A, mu): the matrix an entry takes the PCA of, as sparse fp64 with X's pattern, and its column means.
    pca: scanpy's clip(scale(X), +-10) less each gene's value at 0 (0.0.2's clipped_scaled, in fp64); pcs_scale:
    X / sd; pcs: X. sd ddof 1 (two passes), 1 for a constant gene. A gene in every cell is centred explicitly, as the
    engine does (DESIGN v2 §1.3): mathematically the same PCA, and the fp64 reference stays exact for a nearly
    constant gene too."""
    X = sp.csr_matrix(X, dtype=np.float64)
    X.eliminate_zeros()
    n, g = X.shape
    j = X.indices
    m = np.asarray(X.mean(axis=0)).ravel()
    nz = np.bincount(j, minlength=g)
    sd = np.sqrt((np.bincount(j, (X.data - m[j]) ** 2, g) + (n - nz) * m**2) / (n - 1))
    const = (nz == 0) | (sd == 0)  # constant genes, decided exactly (as the engine)
    full = nz == n
    if full.any():
        F = X[:, np.flatnonzero(full)].toarray()
        const[full] |= F.min(0) == F.max(0)
    sd[const] = 1
    if entry == "pcs":
        sd[:] = 1
    c = np.where(full, m, 0.0)  # subtracted before scaling
    if entry == "pca":
        z = np.clip((X.data - m[j]) / sd[j], -10, 10) - np.where(full, 0.0, np.clip(-m / sd, -10, 10))[j]
    else:
        z = (X.data - c[j]) / sd[j]
    A = sp.csr_matrix((z, j, X.indptr), shape=X.shape)
    return A, np.asarray(A.mean(axis=0)).ravel()


def reference(A, mu, kmax):
    """fp64 eigenvalues (the first kmax + 1) and scores (kmax columns) of (A - 1 mu^T)^T (A - 1 mu^T) / (n - 1): a
    dense SVD when small, else the Gram matrix from dense row blocks and eigh."""
    n, g = A.shape
    if n * g <= 3e7:
        U, s, _ = np.linalg.svd(A.toarray() - mu[None], full_matrices=False)
        return s[: kmax + 1] ** 2 / (n - 1), U[:, :kmax] * s[:kmax]
    G = np.zeros((g, g))
    for r in range(0, n, 4096):
        Bk = A[r : r + 4096].toarray()
        G += Bk.T @ Bk
    C = (G - n * np.outer(mu, mu)) / (n - 1)
    lam, V = np.linalg.eigh((C + C.T) / 2)
    lam, V = lam[::-1], V[:, ::-1][:, :kmax]
    return lam[: kmax + 1].copy(), np.asarray(A @ V) - mu @ V


def procrustes(S, R):
    """min over orthogonal Q of ||S Q - R||_F / ||R||_F (what kNN, UMAP, Leiden, Harmony see)"""
    S = S.astype(np.float64)
    u, _, vt = np.linalg.svd(S.T @ R)
    return float(np.linalg.norm(S @ (u @ vt) - R) / np.linalg.norm(R))


def knn_recall(A, B, q, k=15, seed=0):
    """mean |kNN_A(i) & kNN_B(i)| / k over q query cells (seed 0), brute force over all cells in fp64"""
    n = A.shape[0]
    Q = np.random.default_rng(seed).choice(n, q, replace=False)

    def nn(Z):
        Z = Z.astype(np.float64)
        sq = (Z**2).sum(1)
        out = np.empty((q, k), np.int64)
        for s in range(0, q, 500):
            i = Q[s : s + 500]
            d = sq[i, None] - 2 * Z[i] @ Z.T + sq[None]
            d[np.arange(len(i)), i] = np.inf
            out[s : s + 500] = np.argpartition(d, k, axis=1)[:, :k]
        return out

    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(nn(A), nn(B))]))


def measure(S, A, mu, lam, Sref, knn=True):
    """The measures of DESIGN v2 §2.1 (P, rho, theta, lam (G3), orth (G4), kNN15, sign rule) and the R2 verdict.
    knn=False: kNN15 not measured (counted as 1; ties among identical cells leave it undefined)."""
    n, k = S.shape
    U = S.astype(np.float64)
    nrm = np.linalg.norm(U, axis=0)
    U = U / nrm
    W = np.asarray(A.T @ U) - np.outer(mu, U.sum(0))  # Xc^T U: the loadings, up to scale
    CU = (np.asarray(A @ W) - (mu @ W)[None]) / (n - 1)
    th = np.einsum("ij,ij->j", U, CU)
    V = W / np.linalg.norm(W, axis=0)
    top = np.abs(V).argmax(0)
    out = dict(
        P=procrustes(S, Sref[:, :k]),
        rho=float((np.linalg.norm(CU - U * th, axis=0) / lam[0]).max()),
        theta=float((np.abs(th - lam[:k]) / lam[:k]).max()),
        lam=float((np.abs(nrm**2 / (n - 1) - th) / th).max()),
        orth=float(np.abs(U.T @ U - np.eye(k)).max()),
        knn=knn_recall(Sref[:, :k], S, q=min(2000, n)) if knn else 1.0,
        sign=float(np.mean(V[top, np.arange(k)] > 0)),
    )
    out["P_tol"] = 1e-5 + 1e-7 / float((lam[k - 1] - lam[k]) / lam[k - 1])
    out["R2"] = bool(
        out["P"] <= out["P_tol"]
        and all(out[a] >= t if a in ("knn", "sign") else out[a] <= t for a, t in R2.items())
    )
    return out


def r1(m, base):
    """R1 (DESIGN v2 §2.3): P and rho no worse than 0.0.2's, kNN15 at most 1e-4 below (noise margin)"""
    return m["P"] <= base["P"] and m["rho"] <= base["rho"] and m["knn"] >= base["knn"] - 1e-4
