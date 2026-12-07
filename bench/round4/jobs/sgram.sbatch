#!/bin/bash
#SBATCH -J r4-sgram
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH -o /scratch/users/chensj16/eca-pca-dev/round4/jobs/%x-%j.log
source /scratch/users/chensj16/eca-pca-dev/round3/common.sh
for d in lymph pbmc68k scrublet_large; do py /scratch/users/chensj16/eca-pca-dev/round4/sgram.py $d; done
echo done $(date)
