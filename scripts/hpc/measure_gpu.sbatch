#!/bin/bash -l
# Post-hoc GPU latency measurement (pre-registration, Deviation 6).
# Submit from the directory that holds scripts/measure_gpu_latency.py, e.g.
#   sbatch -p gpuqs --gres=gpu:a100:1 --export=ALL,TAG=a100 scripts/hpc/measure_gpu.sbatch
# The cluster has no internet access; the site's PyTorch module is used.
#SBATCH -J lvtb-gpu-latency
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:50:00
#SBATCH -o lvtb-gpu-%j.out
set -euo pipefail
module load python3/3.12.12 ml/torch/2.6
python scripts/measure_gpu_latency.py --out "results/real_latency_gpu/${TAG}.json"
