#!/bin/bash
#SBATCH -J clas-judge
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:2
#SBATCH --constraint=2080ti
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# LFS + judge relevance + LSS for every configuration under a generations directory.
# The 8B judge in fp16 needs two 11 GB cards; for full-length answers add --gres=gpu:3 on the
# sbatch command line so the long inputs have headroom.
# Usage: sbatch scripts/slurm/judge.sbatch <model-dir-name> <track-dir> [judge.py options]
# Set GEN_ROOT to score another output tree, e.g. --export=ALL,GEN_ROOT=$HOME/clas-out/full
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
model_dir="$1"; track="$2"; shift 2
# As an array job (--array=0-3) each task rates its share of the files; finish with one
# ordinary run, which merges the shares and prints the scores.
shard=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  shard=(--shard "$SLURM_ARRAY_TASK_ID/${SHARDS:-$SLURM_ARRAY_TASK_COUNT}")
fi
python scripts/judge.py "${GEN_ROOT:-$CLAS_OUT/generations}/$model_dir/$track" "${shard[@]}" "$@"
