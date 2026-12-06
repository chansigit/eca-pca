"""Process hygiene of the binding: GIL released during a call, caller's affinity kept even under OMP_PROC_BIND,
subnormals (FTZ/DAZ) untouched, only numpy imported (also by calls on CSR input), float32 C-contiguous output, a
fork() during a call leaves the child usable, the import works RTLD_GLOBAL, no libgomp of ours."""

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


def test_csr_input_imports_no_scipy_and_gives_c_float32():
    code = (
        "import sys, numpy as np, eca_pca\n"
        "class Csr:  # CSR by duck typing, built without scipy\n"
        "    format = 'csr'\n"
        "    def __init__(s, D):\n"
        "        s.shape = D.shape; r, c = np.nonzero(D); s.indices = c.astype(np.int32); s.data = D[r, c]\n"
        "        s.indptr = np.r_[0, np.cumsum(np.bincount(r, minlength=D.shape[0]))].astype(np.int64)\n"
        "D = np.random.default_rng(0).poisson(0.3, (2000, 300)).astype(np.float32)\n"
        "out = [eca_pca.pca(Csr(D), np.ones(300, bool), 10), eca_pca.pcs(Csr(D), 10, scale=True)]\n"
        "print(all(S.dtype == np.float32 and S.flags.c_contiguous and S.shape == (2000, 10) for S in out), "
        "sorted({m.split('.')[0] for m in sys.modules} & {'scipy', 'polars', 'brisc'}))"
    )
    r = subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True)
    print("    float32 C-contiguous, foreign modules after CSR calls:", r.stdout.strip(), r.stderr[-300:])
    assert r.stdout.strip() == "True []", r.stdout


def test_import_with_rtld_global():
    # review m3: loaded RTLD_GLOBAL, a _core_v4 refused on a CPU without AVX512-FP16 left its ep_init in the global
    # scope and _core called it, so the import failed on every such CPU (setup.py: -Bsymbolic)
    code = (
        "import os, sys; sys.setdlopenflags(os.RTLD_NOW | os.RTLD_GLOBAL)\n"
        "import numpy as np, eca_pca\n"
        "D = np.random.default_rng(0).poisson(0.3, (3000, 400)).astype(np.float32)\n"
        "print(eca_pca._core.__name__, eca_pca.pca(D, np.ones(400, bool), 20).shape)"
    )
    r = subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True)
    print("    RTLD_GLOBAL:", r.stdout.strip(), r.stderr[-300:])
    assert r.stdout.split()[1:] == ["(3000,", "20)"], r.stdout


def test_fork_during_a_call_leaves_the_child_usable():
    import signal

    import eca_pca

    X = sp.random(2000, 300, density=0.1, format="csr", random_state=1, dtype=np.float32)
    with eca_pca._lock:  # as when another thread is inside a call (review-r1 p6: the child blocked forever)
        pid = os.fork()
        if pid == 0:
            signal.alarm(60)
            try:
                eca_pca.pcs(X, 5, num_threads=1)
                os._exit(0)
            except BaseException:
                os._exit(2)
    _, st = os.waitpid(pid, 0)
    assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0, st


def test_no_libgomp_of_ours():
    import eca_pca._core as core

    for f in (core.__file__, core.__file__.replace("_core.", "_core_v4.")):  # both engines
        assert b"libgomp" not in open(f, "rb").read()  # not in DT_NEEDED (nor anywhere in the binary)
    # brisc (0.0.2's engine) brings its libgomp: importing it first, then eca_pca, leaves one copy in the process
    code = (
        "import numpy as np\n"
        "try:\n    import brisc\nexcept ImportError:\n    pass\n"
        "import eca_pca\n"
        "eca_pca.pca(np.random.default_rng(0).poisson(0.3, (500, 300)).astype(np.float32), np.ones(300, bool), 5)\n"
        "print(len({l.split()[-1] for l in open('/proc/self/maps') if 'libgomp' in l}))"
    )
    r = subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True)
    print("    libgomp copies with brisc imported first:", r.stdout.strip(), r.stderr[-300:])
    assert r.stdout.strip() in ("0", "1"), r.stdout
