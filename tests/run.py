"""Runs the test_* functions of the given files (the compute image has no pytest)."""
import importlib.util, sys, time, traceback
bad = 0
for path in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location("t", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for name in [n for n in dir(m) if n.startswith("test_")]:
        t = time.perf_counter()
        try:
            getattr(m, name)(); print(f"PASS {name} {time.perf_counter() - t:.2f}s", flush=True)
        except Exception:
            bad += 1; print(f"FAIL {name}"); traceback.print_exc()
sys.exit(1 if bad else 0)
