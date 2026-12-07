#!/bin/bash -l
#SBATCH --job-name=synthbuster-recon
#SBATCH --partition=gpu
#SBATCH --gres=gpu:NVIDIAA100-PCIE-40GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.11.7-gcc-8.5.0-xhbe4xp
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

settings="${1:?Pass the settings.json from the selected COCO run.}"
shift
exec .venv/bin/python -u scripts/reconstruct.py \
    --settings-from "$settings" --device cuda --offline \
    --manifest data/synthbuster/prepared/manifest.json \
    --output outputs/reconstruction/synthbuster "$@"
