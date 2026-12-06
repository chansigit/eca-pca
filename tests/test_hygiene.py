"""Process hygiene of the binding: GIL released during a call, caller's affinity kept even under OMP_PROC_BIND,
subnormals (FTZ/DAZ) untouched, only numpy imported."""

import os
import subprocess
import sys
import threading
import time

import numpy as np
import scipy.sparse as sp

ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}


def test_gil_released_during_a_call():
    import eca_pca

    X = sp.random(
        100_000, 1000, density=0.05, format="csr", random_state=0, dtype=np.float32
    )
    ticks, stop = [0], threading.Event()

    def tick():
        while not stop.is_set():
            ticks[0] += 1
            time.sleep(0.001)

    th = threading.Thread(target=tick)
    th.start()
    t = time.perf_counter()
    eca_pca.pca(X, np.ones(1000, bool), 30, num_threads=2)
    dt = time.perf_counter() - t
    stop.set()
    th.join()
    print(
        f"    call {dt:.2f} s, Python thread ticked {ticks[0]} times (~{ticks[0] / dt:.0f}/s)"
    )
    assert ticks[0] > 100 * dt, ticks


def test_affinity_kept_under_omp_proc_bind():
    code = (
        "import os, numpy as np, scipy.sparse as sp; m = os.sched_getaffinity(0); import eca_pca; "
        "X = sp.random(3000, 400, density=0.1, format='csr', random_state=0, dtype=np.float32); "
        "eca_pca.pca(X, np.ones(400, bool), 10, num_threads=2); print(os.sched_getaffinity(0) == m, len(m))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        env={**ENV, "OMP_PROC_BIND": "true"},
        capture_output=True,
        text=True,
    )
    out = r.stdout.split()
    print("    with OMP_PROC_BIND=true: mask kept", out, r.stderr[-300:])
    assert out[:1] == ["True"], out


def test_import_leaves_subnormals_and_modules():
    code = (
        "import sys, numpy as np; import eca_pca; a = np.array([1e-38], np.float32); "
        "print(bool((a * np.float32(0.01))[0] != 0), "
        "any(m.split('.')[0] in ('scipy', 'polars', 'brisc') for m in sys.modules))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], env=ENV, capture_output=True, text=True
    )
    out = r.stdout.split()
    print("    subnormals kept, foreign modules imported:", out, r.stderr[-300:])
    assert out == ["True", "False"], out
