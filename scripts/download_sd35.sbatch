#!/bin/bash -l
#SBATCH --job-name=sd35-download
#SBATCH --partition=slim
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=sd35-download-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load python/3.11.7-gcc-8.5.0-xhbe4xp
export SD35_WEIGHTS="${SD35_WEIGHTS:-/scratch/$USER/SD3.5-medium}"
export HF_XET_CACHE="${HF_XET_CACHE:-/scratch/$USER/huggingface/xet}"
mkdir -p "$SD35_WEIGHTS" "$HF_XET_CACHE"

.venv/bin/python -u - <<'PY'
import os

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="stabilityai/stable-diffusion-3.5-medium",
    local_dir=os.environ["SD35_WEIGHTS"],
    allow_patterns=[
        "model_index.json", "scheduler/*", "transformer/*", "vae/*",
        "text_encoder/*", "text_encoder_2/*", "text_encoder_3/*",
        "tokenizer/*", "tokenizer_2/*", "tokenizer_3/*",
    ],
    max_workers=2,
)
PY

test -r "$SD35_WEIGHTS/model_index.json"
