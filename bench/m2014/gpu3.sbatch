#!/bin/bash
#SBATCH -J m2014-gpu3
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -C GPU_SKU:L40S
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# round 3: the host without the inherited LD_LIBRARY_PATH (the wheel's RUNPATH finds env2014's cuBLAS 12.4, as the image's
# 12.4): suites and pca_gpu bits vs the image; then cuBLAS 12.9 / cuSOLVER 11.7 (dl2025) vs 12.4 profiles on the host
source /scratch/users/chensj16/eca-pca-dev/m2014/common.sh
mkdir -p $O/t; cp -r $W/tests $O/t/
for m in "" ECA_PCA_NNZ_GPU=1; do echo "== suite (host, clean${m:+, $m})"
  CWD=$O/t HENV=${m:-X=1} hpy tests/run.py $O/t/tests/test_*.py > $O/suite${m:+-forced}.log
  grep -E "^FAIL" $O/suite${m:+-forced}.log; echo "PASS $(grep -c ^PASS $O/suite${m:+-forced}.log) FAIL $(grep -c ^FAIL $O/suite${m:+-forced}.log)"; done
C=gpu:lymph:30:4,gpu:lymph:50:4,gpu:pbmc68k:50:4,gpu:pbmc68k:10:4
echo "== host clean (cuBLAS 12.4)"; hpy $M/hashes.py $C 5
echo "== image (cuBLAS 12.4)"; cpy $SITE13 $M/hashes.py $C 5
HLD=/home/groups/lei/chensj16/venvs/dl2025/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:/home/groups/lei/chensj16/venvs/dl2025/.venv/lib/python3.12/site-packages/nvidia/cusolver/lib:/home/groups/lei/chensj16/venvs/dl2025/.venv/lib/python3.12/site-packages/nvidia/cusparse/lib:/home/groups/lei/chensj16/venvs/dl2025/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib
echo "== host cuBLAS 12.9"; HLD=$HLD hpy $M/hashes.py $C 5
for c in gpu:pbmc68k:50:4 gpu:pbmc68k:10:4 gpu:lymph:30:4; do
  echo "== profile $c cuBLAS 12.4"; HENV=ECA_PCA_PROFILE=1 hpy $M/hashes.py $c 2 | tail -11
  echo "== profile $c cuBLAS 12.9"; HLD=$HLD HENV=ECA_PCA_PROFILE=1 hpy $M/hashes.py $c 2 | tail -11; done
echo done $(date)
