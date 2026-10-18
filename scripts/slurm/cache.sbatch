#!/bin/bash
#SBATCH -J clas-cache
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
# Cache per-language mean activations for a small model.
# Usage: sbatch scripts/slurm/cache.sbatch [model]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
python scripts/cache_activations.py --model "${1:-tiny-aya}" \
    --data-dir "$CLAS_DATA" --out "$CLAS_OUT/acts"
