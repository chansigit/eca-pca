#!/bin/bash
#SBATCH -J r4-sweep
#SBATCH -p normal
#SBATCH -C CPU_SKU:5118
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/round4/jobs/%x-%j.log
# SETS passed as $1
source /scratch/users/chensj16/eca-pca-dev/round3/common.sh
P=/scratch/users/chensj16/eca-pca-dev/round4/snap/dev1
py /scratch/users/chensj16/eca-pca-dev/round4/sweep.py $P "$1"
echo done $(date)
