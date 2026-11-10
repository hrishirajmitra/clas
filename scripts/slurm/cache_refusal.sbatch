#!/bin/bash
#SBATCH -J clas-refusal
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Cache the refusal contrast states (scripts/cache_refusal.py) for the bonus track.
# Usage: sbatch scripts/slurm/cache_refusal.sbatch [model] [cache_refusal.py options]
# An 8B model in fp16 needs two cards: add --gres=gpu:2 --mem=40G on the sbatch command line.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
model="${1:-tiny-aya}"; [ $# -gt 0 ] && shift
python scripts/cache_refusal.py --model "$model" \
    --data-dir "$CLAS_DATA" --out "$CLAS_OUT/acts" "$@"
