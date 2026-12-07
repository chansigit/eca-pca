#!/bin/bash
#SBATCH -J m2014-suite3
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# round 3: the suite on the host against the installed manylinux2014 wheel. The tests are copied out of the worktree:
# run from it, the subprocess tests imported the worktree's eca_pca (no _core). test_operator_kernels needs the dev
# build's libhooks.so, so it is expected to fail here.
source /scratch/users/chensj16/eca-pca-dev/m2014/common.sh
mkdir -p $O/t; cp -r $W/tests $O/t/
for m in "" ${GPU:+ECA_PCA_NNZ_GPU=1}; do echo "== suite (host${m:+, $m})"
  CWD=$O/t HENV=${m:-X=1} hpy tests/run.py $O/t/tests/test_*.py > $O/suite${m:+-forced}.log
  grep -E "^FAIL" $O/suite${m:+-forced}.log; echo "PASS $(grep -c ^PASS $O/suite${m:+-forced}.log) FAIL $(grep -c ^FAIL $O/suite${m:+-forced}.log)"; done
echo done $(date)
