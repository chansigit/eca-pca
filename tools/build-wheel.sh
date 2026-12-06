#!/bin/bash
# The image wheel, as eca-leiden's tools/build-wheels.sh image does it: a clean export of the working tree, built in
# python:3.12-trixie (the compute image's Debian and gcc 14.2), checked by auditwheel (manylinux_2_39, cp311-abi3).
#   [TRIXIE=<python312-trixie.sif>] OUT=<dir> bash tools/build-wheel.sh   (inside a Slurm job)
set -euo pipefail
SRC=$(cd "$(dirname "$0")/.." && pwd); OUT=${OUT:?}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
TRIXIE=${TRIXIE:-${SCRATCH:?}/images/python312-trixie.sif}
[ -f "$TRIXIE" ] || { mkdir -p "$(dirname "$TRIXIE")"; apptainer pull "$TRIXIE" docker://python:3.12-trixie; }
T=$(mktemp -d "${L_SCRATCH:-/tmp}/eca-pca-wheel.XXXXXX")
tar -C "$SRC" --exclude=build --exclude=dist --exclude='*.so' --exclude=__pycache__ --exclude=.git -cf - . | tar -C "$T" -xf -
apptainer exec --cleanenv --bind "$T,$OUT,${SCRATCH:?}" --pwd "$T" --env "OUT=$OUT,PIP_CACHE_DIR=$SCRATCH/pip-cache" "$TRIXIE" bash -euo pipefail -c '
  python -m venv venv && venv/bin/pip install -q build auditwheel patchelf setuptools wheel
  export PATH=$PWD/venv/bin:$PATH
  python -m build --wheel --no-isolation --outdir dist . > build.log 2>&1 || { tail -30 build.log; exit 1; }
  auditwheel show dist/*.whl | head -20
  auditwheel repair -w "$OUT" dist/*.whl'
rm -rf "$T"
ls -la "$OUT"; sha256sum "$OUT"/*.whl
