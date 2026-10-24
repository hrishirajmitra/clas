#!/bin/bash
#SBATCH -J clas-track
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH --array=0-4
#SBATCH -o logs/%x-%A_%a.out
# Full-track generation split over array tasks by source language; each task loads the model
# once. Extra arguments go to run_steering.py. Finished pairs are skipped, so a failed task
# can be resubmitted: pass the same --array indices and keep the split fixed with
# --export=ALL,SHARDS=<original task count>, since a partial array has a different count.
# Usage: sbatch scripts/slurm/track.sbatch --model tiny-aya --track t1 --layers 12 --strengths 2
# An 8B model in fp16 needs two cards: add --gres=gpu:2 --mem=40G on the sbatch command line.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
python scripts/run_steering.py --data-dir "$CLAS_DATA" --out "$CLAS_OUT/full" \
    --acts "$CLAS_OUT/acts" --shard "$SLURM_ARRAY_TASK_ID/${SHARDS:-$SLURM_ARRAY_TASK_COUNT}" "$@"
