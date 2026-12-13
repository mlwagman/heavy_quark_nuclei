#!/bin/bash
#SBATCH -p h200debugq,h200q
#SBATCH --gres=gpu:h200:1
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -t 00:59:00
#SBATCH -J chk2
#SBATCH -o logs/chk2_%A_%a.out
# dibaryon checks, one line of chk2/jobs.txt per array task: long imaginary time, dt/2, two flavours, outlier reruns
cd /mnt/beegfs/bassi/hqn/v4
mkdir -p gfmclong gfmc3dt2 gfmc3r
export XLA_PYTHON_CLIENT_PREALLOCATE=false
bash -c "$(sed -n ${SLURM_ARRAY_TASK_ID}p chk2/jobs.txt)"
echo "done $(date) $SLURM_ARRAY_TASK_ID"
