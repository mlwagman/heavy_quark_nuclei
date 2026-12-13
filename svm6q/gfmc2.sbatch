#!/bin/bash
#SBATCH -p h200q
#SBATCH --gres=gpu:h200:1
#SBATCH -c 24
#SBATCH --mem=160G
#SBATCH -t 23:00:00
#SBATCH -J gfmc2
#SBATCH -o logs/gfmc2_%j.out
# trial exports on the CPUs (16 at a time, single-threaded: the colour basis depends on the thread count), then GFMC
cd /mnt/beegfs/bassi/hqn/v4
mkdir -p trials2 gfmc2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
CPU=$HOME/hqn/env/bin/python
GPU=/mnt/beegfs/bassi/hqn/envgpu/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
sed "s#\$CPU#$CPU#g" jobsT2.txt > jobsT2.run
JAX_PLATFORMS=cpu xargs -P 16 -I{} bash -c "{}" < jobsT2.run
echo "trials done $(date)"
sed "s#\$GPU#$GPU#g" jobsG2.txt > jobsG2.run
while read -r line; do
  tr=$(echo "$line" | awk '{print $3}')
  if [ -s "$tr" ]; then bash -c "$line"; echo "G: done $(date) $line"; else echo "G: skipped, no trial $tr"; fi
done < jobsG2.run
echo "all done $(date)"
