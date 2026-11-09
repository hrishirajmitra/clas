#!/bin/bash
# Submit a sharded judge run and the merge run that scores it, from the repo root on Ada.
# Usage: scripts/slurm/judge_sharded.sh <shards> <gen-root> <model-dir> <track> [judge.py options]
# Environment: ACCOUNT (default research), AFTER (job id the shards wait for, optional),
# NICE (optional priority offset), TIME (per-job limit, default 4:00:00).
# Prints "<shards job id> <merge job id>".
set -euo pipefail
n=$1; root=$2; shift 2
opts=(-A "${ACCOUNT:-research}" -t "${TIME:-4:00:00}" --exclude="$(paste -sd, scripts/slurm/bad_nodes.txt)"
      --export="ALL,PYTHONPATH=$PWD/src,PYTORCH_ALLOC_CONF=expandable_segments:True,GEN_ROOT=$root")
[ -n "${NICE:-}" ] && opts+=(--nice="$NICE")
dep=()
[ -n "${AFTER:-}" ] && dep=(-d "afterany:$AFTER")
shards=$(sbatch --parsable "${opts[@]}" "${dep[@]}" --array=0-$((n - 1)) \
         scripts/slurm/judge.sbatch "$@")
merge=$(sbatch --parsable "${opts[@]}" -d "afterany:$shards" scripts/slurm/judge.sbatch "$@")
echo "$shards $merge"
