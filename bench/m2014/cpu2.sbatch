#!/bin/bash
#SBATCH -J m2014-cpu2
#SBATCH -p normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# round 2: the suite on the host; host bits vs the image with the host's numpy (2.2.6, OpenBLAS 0.3.29): is glibc 2.17
# (libm) a factor, or only numpy's OpenBLAS? PREV: the round-1 out dir of this CPU (host light set, T 1..8)
source /scratch/users/chensj16/eca-pca-dev/m2014/common.sh
echo "== suite (host)"; CWD=$W hpy tests/run.py $W/tests/test_*.py > $O/suite.log; grep -E "^FAIL|Error|exit" $O/suite.log | tail -5; echo "PASS $(grep -c ^PASS $O/suite.log) FAIL $(grep -c ^FAIL $O/suite.log)"
cp $PREV/light_head_T*.json $O/
NPP=$M/np226 cpy $SITE13 $VM/vchk.py light 4 $O/light_base_T4.json | tail -1
echo "== light: manylinux2014 on the host (head) vs 0.1.3 manylinux_2_34 in the image with numpy 2.2.6 (base)"; cpy $SITE13 $R2/cmp2.py $O light | tail -3
C=n2000:30:2,n20000:50:2,scrublet_median:30:2,pcs:lymph:30:4,lymph:50:4,pbmc68k:50:4
echo "== host manylinux2014"; hpy $M/hashes.py $C 3
echo "== image, numpy 2.2.6: 0.1.3 manylinux_2_34"; NPP=$M/np226 cpy $SITE13 $M/hashes.py $C 3
echo "== image, numpy 2.2.6: manylinux2014"; NPP=$M/np226 cpy $SITE14 $M/hashes.py $C 3
echo done $(date)
