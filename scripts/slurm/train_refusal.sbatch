#!/bin/bash
#SBATCH -J clas-rfit
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:2
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Teacher refusals or the fit of a correction to the refusal push (scripts/train_refusal.py).
# Usage: sbatch scripts/slurm/train_refusal.sbatch <teach|fit> <model> [train_refusal.py options]
# Works in $CLAS_OUT/refusal-fit. Sized for Llama (two cards); tiny-aya runs on one.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
stage="$1"; model="$2"; shift 2
python scripts/train_refusal.py "$stage" --model "$model" \
    --data-dir "$CLAS_DATA" --work "$CLAS_OUT/refusal-fit" "$@"
