#!/bin/bash
#SBATCH -J clas-fit
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:2
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Fit per-target corrections to the language vector (scripts/train_vector.py).
# Usage: sbatch scripts/slurm/train_vector.sbatch <model> <means file> [train_vector.py options]
# Writes into $CLAS_OUT/learned. Sized for Llama (two cards); tiny-aya fits on one.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
model="$1"; acts="$2"; shift 2
python scripts/train_vector.py --model "$model" --acts "$acts" \
    --data-dir "$CLAS_DATA" --work "$CLAS_OUT/learned" "$@"
