#!/bin/bash -l
#SBATCH --job-name=annotations-flux
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=annotations-flux-%j.log

set -e

module load python/3.11.7-gcc-8.5.0-xhbe4xp
source .venv/bin/activate

shard_args=()
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    shard_args=(--shard-index "$SLURM_ARRAY_TASK_ID")
fi

python -u scripts/generate_flux_annotations.py --cpu-offload "${shard_args[@]}" "$@"
