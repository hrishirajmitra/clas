#!/bin/bash
#SBATCH -J clas-smoke
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# One-GPU smoke test of a small model. Usage: sbatch scripts/slurm/smoke.sbatch [model]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python scripts/smoke.py --model "${1:-tiny-aya}" --data-dir "$CLAS_DATA"
