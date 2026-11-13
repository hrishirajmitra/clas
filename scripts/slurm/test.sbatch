#!/bin/bash
#SBATCH -J clas-test
#SBATCH -p u22
#SBATCH -A research
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
python -m pytest -q
