#!/bin/bash
# Development build, in place: eca_pca/_core.abi3.so and _core_v4.abi3.so (the two engines, setup.py), the same engines
# without the binding (libeca_pca.so, libeca_pca_v4.so: eca_pca/eca_pca_capi.h), and
# build/libhooks.so (tests/hooks.cpp: the kernels and the solver behind a C ABI for the tests), compiled in
# python:3.12-trixie (gcc 14.2, Python.h; the compute image has no compiler). Inside a Slurm job:  bash tools/build-dev.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# pinned (docker://python:3.12-trixie as pulled 2026-12-05, sha256 85b53dd9...160d): gcc 14.2, glibc 2.41
TRIXIE=${TRIXIE:-/home/groups/lei/chensj16/eca/images/base/python312-trixie-20261205.sif}
apptainer exec --cleanenv --bind "$PWD" --pwd "$PWD" "$TRIXIE" bash -euo pipefail -c '
  mkdir -p build
  F="-O3 -g0 -fPIC -pthread -fvisibility=hidden -fno-math-errno -std=gnu++17 -Isrc"
  V3="-march=x86-64-v3 -mtune=generic"
  V4="-march=x86-64-v4 -mtune=sapphirerapids"
  C="gcc -O2 -g0 -fPIC -fvisibility=hidden -march=x86-64 -I/usr/local/include/python3.12"
  g++ $F $V3 -c src/engine.cpp -o build/engine.o &
  g++ $F $V4 -c src/engine.cpp -o build/engine_v4.o &
  g++ $F -march=x86-64 -c src/dispatch.cpp -o build/dispatch.o &
  g++ $F -march=x86-64 -DEP_V4 -c src/dispatch.cpp -o build/dispatch_v4.o &
  $C -c eca_pca/_core.c -o build/_core.o &
  $C -DEP_MOD=_core_v4 -c eca_pca/_core.c -o build/_core_v4.o &
  for j in $(jobs -p); do wait $j; done  # a bare wait returns 0 even when a compile failed
  g++ -shared -pthread -Wl,-Bsymbolic -o eca_pca/_core.abi3.so build/_core.o build/engine.o build/dispatch.o -ldl &
  g++ -shared -pthread -Wl,-Bsymbolic -o eca_pca/_core_v4.abi3.so build/_core_v4.o build/engine_v4.o build/dispatch_v4.o -ldl &
  g++ -shared -pthread -Wl,-Bsymbolic -o eca_pca/libeca_pca.so build/engine.o build/dispatch.o -ldl &  # no binding: C callers
  g++ -shared -pthread -Wl,-Bsymbolic -o eca_pca/libeca_pca_v4.so build/engine_v4.o build/dispatch_v4.o -ldl &
  if [ -f tests/hooks.cpp ]; then g++ $F $V3 -shared tests/hooks.cpp build/dispatch.o -o build/libhooks.so -ldl & fi
  for j in $(jobs -p); do wait $j; done
  ls -la eca_pca/*.so build/*.so 2>/dev/null'
