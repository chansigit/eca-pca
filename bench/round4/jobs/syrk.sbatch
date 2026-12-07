#!/bin/bash
#SBATCH -J r4-syrk
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/round4/jobs/%x-%j.log
source /scratch/users/chensj16/eca-pca-dev/round3/common.sh
for g in 3000 2000 4096; do py /scratch/users/chensj16/eca-pca-dev/round4/syrkbench.py $g; done
echo done $(date)
