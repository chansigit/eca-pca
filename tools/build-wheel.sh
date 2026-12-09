#!/bin/bash
# The image wheel, as eca-leiden's tools/build-wheels.sh image does it: a clean export of the working tree, built in
# python:3.12-trixie (the compute image's Debian and gcc 14.2), checked by auditwheel (manylinux_2_39, cp311-abi3).
#   OUT=<dir> bash tools/build-wheel.sh   (inside a Slurm job)
# TC=<conda env with gxx_linux-64=14.2 sysroot_linux-64=2.17>: the manylinux2014 wheel (glibc 2.17: CentOS 7) instead.
# The same image, Python flags and gcc 14.2, conda-forge's build of it against glibc 2.17; libstdc++ and libgcc linked
# statically and kept local (-Wl,--exclude-libs,ALL: none of libstdc++'s symbols exported, so none binds to another
# module's libstdc++), in the GPU library as well (STATIC=1 bash tools/build-gpu.sh first).
set -euo pipefail
SRC=$(cd "$(dirname "$0")/.." && pwd); OUT=${OUT:?}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
# pinned (docker://python:3.12-trixie as pulled 2026-12-05, sha256 85b53dd9...160d): gcc 14.2, glibc 2.41
TRIXIE=${TRIXIE:-/home/groups/lei/chensj16/eca/images/base/python312-trixie-20261205.sif}
T=$(mktemp -d "${L_SCRATCH:-/tmp}/eca-pca-wheel.XXXXXX")
tar -C "$SRC" --exclude=build --exclude=dist --exclude='*.so' --exclude=__pycache__ --exclude=.git -cf - . | tar -C "$T" -xf -
# the GPU engine, built on the host by tools/build-gpu.sh (nvcc is not in the image), ships next to _core.abi3.so
cp "$SRC/build/libeca_pca_gpu${TC:+-static}.so" "$T/eca_pca/libeca_pca_gpu.so"
apptainer exec --cleanenv --bind "$T,$OUT,${SCRATCH:?}${TC:+,$TC}" --pwd "$T" --env "OUT=$OUT,PIP_CACHE_DIR=$SCRATCH/pip-cache,TC=${TC:-}" "$TRIXIE" bash -euo pipefail -c '
  python -m venv venv && venv/bin/pip install -q build auditwheel patchelf setuptools wheel
  export PATH=$PWD/venv/bin:$PATH
  if [ -n "$TC" ]; then C=$TC/bin/x86_64-conda-linux-gnu
    export CC=$C-gcc CXX=$C-g++ LDSHARED="$C-gcc -shared" LDCXXSHARED="$C-g++ -shared" LDFLAGS="-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL"; fi
  python -m build --wheel --no-isolation --outdir dist . > build.log 2>&1 || { tail -30 build.log; exit 1; }
  grep -E "^\S*(gcc|g\+\+) " build.log | cut -c1-200 | sort -u -k1,1
  # cuBLAS / cuSOLVER (and what they load) come from the nvidia-*-cu12 wheels of the environment, through the GPU
  # library RUNPATH: never vendored. Nothing else is vendored either: no eca_pca.libs/ (checked below).
  X="--exclude libcublas.so.12 --exclude libcublasLt.so.12 --exclude libcusolver.so.11 --exclude libcusparse.so.12"
  X="$X --exclude libnvJitLink.so.12"
  auditwheel show dist/*.whl | head -20 || true
  auditwheel repair $X ${TC:+--plat manylinux2014_x86_64} -w "$OUT" dist/*.whl
  python - "$OUT" <<PY
import glob, sys, zipfile
for w in glob.glob(sys.argv[1] + "/*.whl"):
    names = zipfile.ZipFile(w).namelist()
    assert all("eca_pca/" + f in names for f in ("libeca_pca_gpu.so", "eca_pca_capi.h", "libeca_pca.so", "libeca_pca_v4.so")) and not [n for n in names if ".libs/" in n], (w, names)
    print("wheel contents ok:", w)
PY'
rm -rf "$T"
ls -la "$OUT"; sha256sum "$OUT"/*.whl
