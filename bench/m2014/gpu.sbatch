#!/bin/bash
#SBATCH -J m2014-gpu
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# the manylinux2014 wheel on the CentOS 7 host with a GPU: suite (default and forced GPU), determinism, pca_gpu bits and
# speed vs 0.1.3's manylinux_2_34 wheel in the image
source /scratch/users/chensj16/eca-pca-dev/m2014/common.sh
hpy -c "import eca_pca, ctypes; eca_pca.pca_gpu; m = open('/proc/self/maps').read(); print('CUDA mapped by import:', [s for s in ('libcuda', 'libcublas', 'libeca_pca_gpu') if s in m])"
echo "== suite (host)"; CWD=$W hpy tests/run.py tests/test_*.py > $O/suite.log; grep -E "^FAIL|Error|exit" $O/suite.log | tail -5; echo "PASS $(grep -c ^PASS $O/suite.log) FAIL $(grep -c ^FAIL $O/suite.log)"
echo "== suite forced GPU (host)"; CWD=$W HENV=ECA_PCA_NNZ_GPU=1 hpy tests/run.py tests/test_*.py > $O/suite_forced.log; grep -E "^FAIL|Error|exit" $O/suite_forced.log | tail -5; echo "PASS $(grep -c ^PASS $O/suite_forced.log) FAIL $(grep -c ^FAIL $O/suite_forced.log)"
echo "== determinism (host)"; for c in "lymph 30" "pbmc68k 50" "pbmc68k 10"; do hpy $V2/vcheck.py det $c | grep -E "^det|RESULT|FAIL|Error"; done
C=gpu:lymph:30:4,gpu:lymph:50:4,gpu:pbmc68k:50:4,gpu:pbmc68k:10:4,lymph:30:4
for r in 1 2; do echo "== host manylinux2014 ($r)"; hpy $M/hashes.py $C 5; echo "== image 0.1.3 manylinux_2_34 ($r)"; cpy $SITE13 $M/hashes.py $C 5; done
echo "== A/B in the image: 0.1.3 manylinux_2_34 (A) vs manylinux2014 (B)"; cpy $SITE13 $AB $C 5 $SITE13 $SITE14
echo done $(date)
