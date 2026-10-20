#!/bin/bash
# sbatch wrapper that skips nodes known to misbehave (full local disk, GPU that fails to
# initialise or faults mid-run). Usage: scripts/slurm/submit.sh [sbatch options] script [args]
here="$(cd "$(dirname "$0")" && pwd)"
exec sbatch --exclude="$(grep -v '^#' "$here/bad_nodes.txt" | paste -sd, -)" "$@"
