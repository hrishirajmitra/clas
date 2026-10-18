#!/bin/bash
#SBATCH -J clas-steer
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Steered generation with a small model; extra arguments go to run_steering.py.
# Usage: sbatch scripts/slurm/steer.sbatch --model tiny-aya --track t1 --layers 18 ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
python scripts/run_steering.py --data-dir "$CLAS_DATA" --out "$CLAS_OUT/generations" \
    --acts "$CLAS_OUT/acts/tiny-aya-global.pt" "$@"
