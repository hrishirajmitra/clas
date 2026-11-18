#!/bin/bash
#SBATCH -J clas-score
#SBATCH -p u22
#SBATCH -A research
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out
# LFS for every configuration under a generations directory (CPU only).
# Usage: sbatch scripts/slurm/score.sbatch <model-dir-name> <track-dir>   e.g. tiny-aya-global t1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
python scripts/score_lfs.py "$CLAS_OUT/generations/$1/$2"
