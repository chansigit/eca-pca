# sourced by the m2014 test jobs. hpy: the host (CentOS 7, glibc 2.17) conda env with numpy 2.2.6 and the manylinux2014
# wheel pip-installed; cpy SITE: the compute image (glibc 2.41) with SITE on PYTHONPATH
set -uo pipefail
M=/scratch/users/chensj16/eca-pca-dev/m2014; E=/scratch/users/chensj16/eca-pca-dev/env2014
W=/home/groups/lei/chensj16/eca/worktrees/eca-pca-m2014
SITE13=/scratch/users/chensj16/eca-pca-dev/release-0.1.3/site; SITE14=$M/site2014
WHL13=/scratch/users/chensj16/eca-pca-dev/release-0.1.3/eca_pca-0.1.3-cp311-abi3-manylinux_2_34_x86_64.whl
VM=/scratch/users/chensj16/eca-pca-dev/round2/verify-m3; V2=/scratch/users/chensj16/eca-pca-dev/round2/verify-m2/scripts
R2=/scratch/users/chensj16/eca-pca-dev/round2/r020; AB=/scratch/users/chensj16/eca-pca-dev/round3/ab.py
IMG=/home/groups/lei/chensj16/eca/images/rsi-science-20261204-3.sif
O=$M/out/$SLURM_JOB_NAME-$SLURM_JOB_ID; mkdir -p $O
NV=""; [ -e /dev/nvidiactl ] && NV=--nv
F="FutureWarning|SparseEfficiencyWarning|_set_arrayXarray|^WARNING: |warnings.warn"
hpy() { (cd ${CWD:-.} && env -u PYTHONPATH -u LD_LIBRARY_PATH ${HLD:+LD_LIBRARY_PATH=$HLD} ${HPP:+PYTHONPATH=$HPP} PYTHONNOUSERSITE=1 PKG=$W ${HENV:-X=1} timeout 1200 $E/bin/python "$@") 2>&1 | grep -vE "$F"; echo "  exit ${PIPESTATUS[0]}"; }
cpy() { local s=$1; shift; (cd ${CWD:-.} && timeout 1200 apptainer exec $NV --cleanenv --bind /scratch,/oak,/home,/lscratch --env PYTHONPATH=${NPP:+$NPP:}$s:/opt/rsi-python,PKG=$W${CENV:+,$CENV} $IMG /usr/local/bin/python3 "$@") 2>&1 | grep -vE "$F"; echo "  exit ${PIPESTATUS[0]}"; }
echo "host $(hostname) job $SLURM_JOB_ID cpus $(grep Cpus_allowed_list /proc/self/status | cut -f2) $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) $(date)"
echo "host $(ldd --version | head -1)"; [ -n "$NV" ] && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
sha256sum $M/wheel/*.whl
hpy -c "import eca_pca, numpy, sys; print('host python', sys.version.split()[0], 'numpy', numpy.__version__, 'eca_pca', eca_pca.__version__, eca_pca._core.__file__)"
