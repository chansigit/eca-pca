#!/bin/bash
#SBATCH -J m2014-build
#SBATCH -p normal
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# the manylinux2014 wheel of v0.1.3 (worktree m2014 = d31536a + tools), and engine.cpp's code by both gcc 14.2 builds
set -euo pipefail
W=/home/groups/lei/chensj16/eca/worktrees/eca-pca-m2014; M=/scratch/users/chensj16/eca-pca-dev/m2014; TC=/scratch/users/chensj16/eca-pca-dev/tc2014
TRIXIE=/home/groups/lei/chensj16/eca/images/base/python312-trixie-20261205.sif
cd $W; git log --oneline -1; git diff --stat d31536a -- src eca_pca setup.py pyproject.toml
STATIC=1 bash tools/build-gpu.sh
rm -f $M/wheel/*.whl 2>/dev/null || true
TC=$TC OUT=$M/wheel bash tools/build-wheel.sh
F="-fno-strict-overflow -Wsign-compare -DNDEBUG -g -O3 -Wall -fPIC -O3 -g0 -std=gnu++17 -pthread -fvisibility=hidden -fno-math-errno -Isrc"
for isa in "-march=x86-64-v3 -mtune=generic" "-march=x86-64-v4 -mtune=sapphirerapids"; do
  apptainer exec --cleanenv --bind $W,$M --pwd $W $TRIXIE g++ $F $isa -S -o $M/deb.s src/engine.cpp
  $TC/bin/x86_64-conda-linux-gnu-g++ $F $isa -S -o $M/cf.s src/engine.cpp
  echo "engine.cpp $isa: asm lines $(wc -l < $M/deb.s), differing $(diff <(grep -vE '^\s*\.(ident|file)' $M/deb.s) <(grep -vE '^\s*\.(ident|file)' $M/cf.s) | grep -c '^[<>]')"
done
cd $M; rm -rf site2014.new; mkdir site2014.new; (cd site2014.new && python3 -m zipfile -e $M/wheel/*.whl .)
for f in site2014.new/eca_pca/*.so; do echo "== $f"; objdump -T $f | grep -oE "GLIBC_[0-9.]+|GLIBCXX_[0-9.]+|CXXABI_[0-9.]+" | sort -uV | tr '\n' ' '; echo; readelf -d $f | grep NEEDED | tr -s ' ' | cut -d' ' -f6 | tr '\n' ' '; echo; done
echo done $(date)
