"""Gram strategies on this GPU (fp32, g x g lower from panels of R rows): SSYRK per panel, full SGEMM, and a tiled
SYRK (diagonal tiles SSYRK, off-diagonal tiles one batched/strided SGEMM per tile row), DEFAULT vs PEDANTIC math."""
import sys, time
import cupy as cp
from cupy.cuda import cublas, device
g = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
h = device.get_cublas_handle()
one = cp.array(1, cp.float32)
def t(f, reps=20):
    f(); cp.cuda.Device().synchronize(); s = time.perf_counter()
    for _ in range(reps): f()
    cp.cuda.Device().synchronize(); return (time.perf_counter() - s) / reps * 1e3
import numpy as np
a1, b0 = np.array(1, np.float32), np.array(0, np.float32)
for mode, name in ((0, "default"), (2, "pedantic")):
    cublas.setMathMode(h, mode)
    for R in (1024, 2048):
        A = cp.asfortranarray(cp.random.standard_normal((g, R), dtype=cp.float32))  # g x R col-major, lda g
        C = cp.zeros((g, g), cp.float32, order="F")
        fl = R * g * (g + 1)  # syrk flops (lower)
        def syrk(): cublas.ssyrk(h, cublas.CUBLAS_FILL_MODE_LOWER, cublas.CUBLAS_OP_N, g, R, a1.ctypes.data, A.data.ptr, g, b0.ctypes.data, C.data.ptr, g)
        def gemm(): cublas.sgemm(h, cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_T, g, g, R, a1.ctypes.data, A.data.ptr, g, A.data.ptr, g, b0.ctypes.data, C.data.ptr, g)
        ts, tg = t(syrk), t(gemm)
        res = [f"{name} R {R}: ssyrk {ts:.3f} ms ({fl / ts / 1e9:.1f} TF), sgemm full {tg:.3f} ms ({2 * R * g * g / tg / 1e9:.1f} TF)"]
        for T in (256, 512, 768, 1024, 1536):
            nt = (g + T - 1) // T
            def tiled():
                for i in range(nt):
                    i0, mi = i * T, min(T, g - i * T)
                    cublas.ssyrk(h, cublas.CUBLAS_FILL_MODE_LOWER, cublas.CUBLAS_OP_N, mi, R, a1.ctypes.data, A.data.ptr + 4 * i0, g, b0.ctypes.data, C.data.ptr + 4 * (i0 + i0 * g), g)
                    if i0 + mi < g:  # the block below the diagonal tile: rows i0+mi.., cols i0..i0+mi
                        cublas.sgemm(h, cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_T, g - i0 - mi, mi, R, a1.ctypes.data, A.data.ptr + 4 * (i0 + mi), g, A.data.ptr + 4 * i0, g, b0.ctypes.data, C.data.ptr + 4 * (i0 + mi + i0 * g), g)
            tt = t(tiled)
            res.append(f"tiled T {T}: {tt:.3f} ms ({fl / tt / 1e9:.1f} TF)")
        print("; ".join(res), flush=True)
print(cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "g", g)
