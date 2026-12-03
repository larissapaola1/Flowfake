#!/usr/bin/env bash
#SBATCH --job-name=genai-recon
#SBATCH --array=0-5%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

models=(sd35 sd35 sd35 flux flux flux)
methods=(vae one-step ode vae one-step ode)
model="${models[SLURM_ARRAY_TASK_ID]}"
method="${methods[SLURM_ARRAY_TASK_ID]}"
if [[ "$model" == sd35 ]]; then
    weights="${SD35_WEIGHTS:-}"
    revision="${SD35_REVISION:-}"
else
    weights="${FLUX_WEIGHTS:-}"
    revision="${FLUX_REVISION:-}"
fi

args=(--model "$model" --method "$method" --device cuda)
if [[ -n "$weights" ]]; then
    args+=(--weights "$weights" --offline)
elif [[ -n "$revision" ]]; then
    args+=(--revision "$revision")
fi
if [[ "${CPU_OFFLOAD:-0}" == 1 && "$method" != vae ]]; then
    args+=(--cpu-offload)
fi
python -u scripts/reconstruct.py "${args[@]}" "$@"
