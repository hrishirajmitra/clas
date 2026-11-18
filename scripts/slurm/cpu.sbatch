#!/bin/bash
#SBATCH -J clas-cpu
#SBATCH -p u22
#SBATCH -A research
#SBATCH --constraint=2080ti
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Run one Python script that needs the environment but no GPU (reports, data fetches).
# Usage: sbatch scripts/slurm/cpu.sbatch scripts/<script>.py [arguments]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
python "$@"
