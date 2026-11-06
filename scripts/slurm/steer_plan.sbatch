#!/bin/bash
#SBATCH -J clas-plan
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Run several run_steering.py invocations from a plan file in one job (one node, so the model
# is downloaded once). Each non-comment line is a set of arguments; a line starting with
# "common " sets arguments shared by the lines after it. $CLAS_OUT and $CLAS_DATA expand.
# Usage: sbatch scripts/slurm/steer_plan.sbatch configs/plans/<plan>.txt
# As an array job, task I runs only the I-th run line of the plan (counting from 0).
# An 8B model in fp16 needs two cards: add --gres=gpu:2 --mem=40G on the sbatch command line.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
mapfile -t plan < "$1"  # read it all now: the file may be replaced while the job runs
common=""
n=-1
for line in "${plan[@]}"; do
  case "$line" in
    ""|\#*) continue ;;
    common\ *) common="${line#common }"; continue ;;
  esac
  n=$((n + 1))
  if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ "$n" -ne "$SLURM_ARRAY_TASK_ID" ]; then continue; fi
  echo "== $line"
  eval "python scripts/run_steering.py --data-dir \"\$CLAS_DATA\" --out \"\$CLAS_OUT/generations\" --acts \"\$CLAS_OUT/acts\" $common $line < /dev/null"
done
