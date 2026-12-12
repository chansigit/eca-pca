#!/bin/bash
# libeca_pca_gpu.so, the GPU engine (DESIGN v2 §5.7, §6), compiled on the host with Sherlock's gcc/12.4.0 + cuda/12.4.0:
# the CUDA release of the compute image's nvidia-*-cu12 wheels (cuBLAS 12.4.5.8, cuSOLVER 11.6.1.9), and the host's
# glibc 2.17, so it loads in any newer image. SASS for every GPU Sherlock has from Volta on (sm_70 V100,
# sm_75 2080 Ti, sm_80 A100/A30, sm_86 3090/A40, sm_89 L40S, sm_90 H100) + compute_90 PTX for newer cards; no
# -use_fast_math. CUDA runtime static (only the driver is needed); no cuBLAS from 0.1.12 (src/gpu/blas.cuh); cuSOLVER
# dlopened by a call's first fallback (engine.cu sol()), found through RUNPATH in the nvidia wheels next to the package
# (site-packages/nvidia/*/lib; cuSOLVER needs cuSPARSE, nvJitLink and cuBLAS, through its own RUNPATH). The image's LD_LIBRARY_PATH has them as well. Pascal (P100, TITAN Xp) is not supported from 0.1.6:
# epg_device_memory reports no device there, and pca_gpu runs on the CPU. Inside a Slurm job:  bash tools/build-gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
command -v ml > /dev/null || source /etc/profile
ml purge; ml gcc/12.4.0 cuda/12.4.0
GENCODE=""; for a in 70 75 80 86 89 90; do GENCODE="$GENCODE -gencode arch=compute_$a,code=sm_$a"; done
GENCODE="$GENCODE -gencode arch=compute_90,code=compute_90"
RP='$ORIGIN/../nvidia/cublas/lib:$ORIGIN/../nvidia/cusolver/lib:$ORIGIN/../nvidia/cusparse/lib:$ORIGIN/../nvidia/nvjitlink/lib'
# STATIC=1: libstdc++ and libgcc linked in, build/libeca_pca_gpu-static.so for the manylinux2014 wheel (CentOS 7's
# libstdc++ is gcc 4.8's); the same kernels and host code. --exclude-libs=ALL keeps the archives' symbols (libstdc++'s GNU
# unique ones included, which bind process-wide even under RTLD_LOCAL) out of the dynamic symbol table
SO=build/libeca_pca_gpu${STATIC:+-static}.so
mkdir -p build
nvcc -O3 -std=c++17 $GENCODE -shared -cudart static -Xcompiler -fPIC,-fvisibility=hidden,-O3${STATIC:+,-static-libstdc++,-static-libgcc} \
  -o $SO src/gpu/engine.cu ${STATIC:+-Xlinker --exclude-libs=ALL} -Xlinker -rpath="$RP" -Xlinker --enable-new-dtags -Xlinker -s
[ -n "${STATIC:-}" ] || cp $SO eca_pca/  # next to _core.abi3.so, where dispatch.cpp looks for it (the dev package; the wheel)
ls -la $SO; readelf -d $SO | grep -E "NEEDED|RPATH|RUNPATH"
nm -D --defined-only $SO | grep -vE ' (A|t|r|d|b) ' | grep -vE ' (_init|_fini)$'
