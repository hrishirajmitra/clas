#!/bin/bash
#SBATCH -J clas-test
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m pytest -q
