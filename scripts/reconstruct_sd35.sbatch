#!/bin/bash -l
#SBATCH --job-name=sd35-recon
#SBATCH --partition=gpu
#SBATCH --array=0-2%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [[ ! -r data/prepared/manifest.json ]]; then
    printf 'Prepared manifest missing. Run scripts/prepare_images.py first.\n' >&2
    exit 1
fi

weights="${SD35_WEIGHTS:-/scratch/$USER/SD3.5-medium}"
if [[ ! -r "$weights/model_index.json" ]]; then
    printf 'SD3.5 checkpoint missing at %s. Submit scripts/download_sd35.sbatch first.\n' "$weights" >&2
    exit 1
fi

module load python/3.11.7-gcc-8.5.0-xhbe4xp
methods=(vae one-step ode)
method="${methods[SLURM_ARRAY_TASK_ID]}"
args=(--model sd35 --method "$method" --device cuda --weights "$weights" --offline)
if [[ "${CPU_OFFLOAD:-0}" == 1 && "$method" != vae ]]; then
    args+=(--cpu-offload)
fi
exec .venv/bin/python -u scripts/reconstruct.py "$@" "${args[@]}"
