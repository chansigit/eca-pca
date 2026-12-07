#!/bin/bash
#SBATCH -J m2014-cpu
#SBATCH -p normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# the manylinux2014 wheel on the CentOS 7 host: install tags, suite, light set thread invariance + bits vs 0.1.3's
# manylinux_2_34 wheel in the image, speed (host vs image, and both wheels A/B in the image)
source /scratch/users/chensj16/eca-pca-dev/m2014/common.sh
echo "== pip on glibc 2.17: the manylinux_2_34 wheel must be refused"; hpy -m pip install --dry-run --no-deps $WHL13 | tail -2
echo "== suite (host)"; CWD=$W hpy tests/run.py tests/test_*.py > $O/suite.log; grep -E "^FAIL|Error|exit" $O/suite.log | tail -5; echo "PASS $(grep -c ^PASS $O/suite.log) FAIL $(grep -c ^FAIL $O/suite.log)"
for T in 1 2 3 4 7 8; do hpy $VM/vchk.py light $T $O/light_head_T$T.json | tail -1; done
cpy $SITE13 $VM/vchk.py light 4 $O/light_base_T4.json | tail -1
echo "== light: manylinux2014 on the host (head, T 1..8) vs 0.1.3 manylinux_2_34 in the image (base, T 4)"; cpy $SITE13 $R2/cmp2.py $O light | tail -4
C=n2000:30:2,n20000:50:2,scrublet_median:30:2,pcs:lymph:30:4,lymph:50:4,lymph:50:8,pbmc68k:50:4
for r in 1 2; do echo "== host manylinux2014 ($r)"; hpy $M/hashes.py $C 5; echo "== image 0.1.3 manylinux_2_34 ($r)"; cpy $SITE13 $M/hashes.py $C 5; done
echo "== A/B in the image: 0.1.3 manylinux_2_34 (A) vs manylinux2014 (B)"; cpy $SITE13 $AB $C 5 $SITE13 $SITE14
echo done $(date)
