#!/bin/bash
#SBATCH -J m2014-gpu2
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# round 2: the suites on the host (default, forced GPU); pca_gpu bits and speed: host vs the image with numpy 2.2.6
source /scratch/users/chensj16/eca-pca-dev/m2014/common.sh
echo "== suite (host)"; CWD=$W hpy tests/run.py $W/tests/test_*.py > $O/suite.log; grep -E "^FAIL|Error|exit" $O/suite.log | tail -5; echo "PASS $(grep -c ^PASS $O/suite.log) FAIL $(grep -c ^FAIL $O/suite.log)"
echo "== suite forced GPU (host)"; CWD=$W HENV=ECA_PCA_NNZ_GPU=1 hpy tests/run.py $W/tests/test_*.py > $O/suite_forced.log; grep -E "^FAIL|Error|exit" $O/suite_forced.log | tail -5; echo "PASS $(grep -c ^PASS $O/suite_forced.log) FAIL $(grep -c ^FAIL $O/suite_forced.log)"
C=gpu:lymph:30:4,gpu:lymph:50:4,gpu:pbmc68k:50:4,gpu:pbmc68k:10:4
echo "== host manylinux2014"; hpy $M/hashes.py $C 5
echo "== image, numpy 2.2.6: 0.1.3 manylinux_2_34"; NPP=$M/np226 cpy $SITE13 $M/hashes.py $C 5
echo "== image, numpy 2.5.5: 0.1.3 manylinux_2_34"; cpy $SITE13 $M/hashes.py $C 5
echo "== image, numpy 2.2.6, profile pbmc68k k50"; NPP=$M/np226 CENV=ECA_PCA_PROFILE=1 cpy $SITE13 $M/hashes.py gpu:pbmc68k:50:4 2 | tail -12
echo "== image, numpy 2.5.5, profile pbmc68k k50"; CENV=ECA_PCA_PROFILE=1 cpy $SITE13 $M/hashes.py gpu:pbmc68k:50:4 2 | tail -12
echo done $(date)
