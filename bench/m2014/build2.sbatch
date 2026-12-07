#!/bin/bash
#SBATCH -J m2014-build2
#SBATCH -p normal
#SBATCH -C CPU_SKU:5118
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/m2014/jobs/%x-%j.log
# the manylinux2014 wheel again, with --exclude-libs ALL (the first one exported the static libstdc++, 5 GNU unique
# symbols included); then on the host: the new wheel into env2014, and scipy as pip gives it on glibc 2.17 into sp/
set -euo pipefail
W=/home/groups/lei/chensj16/eca/worktrees/eca-pca-m2014; M=/scratch/users/chensj16/eca-pca-dev/m2014; TC=/scratch/users/chensj16/eca-pca-dev/tc2014
E=/scratch/users/chensj16/eca-pca-dev/env2014
cd $W; git log --oneline -1; git diff --stat d31536a -- src eca_pca setup.py pyproject.toml
STATIC=1 bash tools/build-gpu.sh
TC=$TC OUT=$M/wheel bash tools/build-wheel.sh
cd $M; mkdir site2014; (cd site2014 && python3 -m zipfile -e $M/wheel/*.whl .)
for f in site2014/eca_pca/*.so; do echo "== $f"; objdump -T $f | grep -oE "GLIBC_[0-9.]+|GLIBCXX_[0-9.]+|CXXABI_[0-9.]+" | sort -uV | tr '\n' ' '; echo
  readelf -d $f | grep NEEDED | tr -s ' ' | cut -d' ' -f6 | tr '\n' ' '; echo; echo "exported, defined:"; nm -D --defined-only $f | sed 's/^/  /'; done
echo "== code unchanged: .text of each .so, old vs new"
for f in _core.abi3.so _core_v4.abi3.so libeca_pca_gpu.so; do
  cmp <(objcopy -O binary --only-section=.text site2014-noexcl/eca_pca/$f /dev/stdout) <(objcopy -O binary --only-section=.text site2014/eca_pca/$f /dev/stdout) && echo "$f .text identical" || echo "$f .text differs"; done
sha256sum $M/wheel/*.whl
env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 $E/bin/python -m pip install -q --no-deps --force-reinstall $M/wheel/*.whl
env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 $E/bin/python -m pip install -q --only-binary=:all: --target $M/sp scipy
ls $M/sp | grep -i scipy
echo done $(date)
