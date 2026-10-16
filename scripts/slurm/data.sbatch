#!/bin/bash
#SBATCH -J clas-data
#SBATCH -p u22
#SBATCH -A research
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Fetch FLORES-200 (train) and CLaS-Bench (validation) with the official script.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
OUT="${CLAS_DATA:-/share1/$USER/clas-data}"
cd third_party/CLaS-SemEval-2027
python download_data.py --out "$OUT"
