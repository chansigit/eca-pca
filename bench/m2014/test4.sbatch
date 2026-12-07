#!/bin/bash
#SBATCH -J m2014-test4
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# the --exclude-libs wheel on the CentOS 7 host (clean environment): next to scipy's C++ modules (old wheel too, for
# contrast), same bits as the first manylinux2014 build, the suite
source /scratch/users/chensj16/eca-pca-dev/m2014/common.sh
D=cpu; [ -n "$NV" ] && D=gpu
echo "== with scipy (glibc 2.17 pip wheel): new wheel"; HPP=$M/sp hpy $M/iso.py $D
echo "== with scipy: first build (libstdc++ exported)"; HPP=$M/sp:$M/site2014-noexcl hpy $M/iso.py $D
if [ $D = gpu ]; then C=gpu:lymph:30:4,gpu:lymph:50:4,gpu:pbmc68k:50:4,gpu:pbmc68k:10:4; else C=n2000:30:2,n20000:50:2,scrublet_median:30:2,pcs:lymph:30:4,lymph:50:4,pbmc68k:50:4; fi
echo "== hashes: new wheel"; hpy $M/hashes.py $C 3
echo "== hashes: first build"; HPP=$M/site2014-noexcl hpy $M/hashes.py $C 3
mkdir -p $O/t; cp -r $W/tests $O/t/
for m in "" ${NV:+ECA_PCA_NNZ_GPU=1}; do echo "== suite (host, new wheel${m:+, $m})"
  CWD=$O/t HENV=${m:-X=1} hpy tests/run.py $O/t/tests/test_*.py > $O/suite${m:+-forced}.log
  grep -E "^FAIL" $O/suite${m:+-forced}.log; echo "PASS $(grep -c ^PASS $O/suite${m:+-forced}.log) FAIL $(grep -c ^FAIL $O/suite${m:+-forced}.log)"; done
echo done $(date)
