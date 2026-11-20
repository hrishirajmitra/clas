#!/bin/bash
#SBATCH -J clas-check
#SBATCH -p u22
#SBATCH -A research
#SBATCH --gres=gpu:2
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
# Check a submission archive end to end: unpack it outside the repo, generate a few pairs with its
# own run_track.sh and compare the answers with the full runs of the same tables.
# Usage: sbatch scripts/slurm/check_archive.sbatch <name> "<model> <track> <pair> <reference dir>"...
# e.g. sbatch scripts/slurm/check_archive.sbatch clas-strict \
#        "tiny-aya t2 en:no $CLAS_OUT/final/tiny-aya-global/t2/table-aya_v5"
# The first 8 questions are generated (one batch, as in the full run). An answer that loops and
# is generated again may differ, since the full run regenerated it in a different batch: the
# differing questions are printed, and run_track.sh's log names the regenerated ones.
# With QUESTIONS_DIR set, the questions are read from there (--questions-dir) and the data
# directory given to run_track.sh is empty, so the check fails if the option is not honoured.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
name=$1; shift
work=$(mktemp -d -p "${HF_HOME%/hf}")
trap 'rm -rf "$work"' EXIT
unzip -q "$CLAS_OUT/submission/$name.zip" -d "$work"
status=0
data=$CLAS_DATA; extra=()
if [ -n "${QUESTIONS_DIR:-}" ]; then
  data=$work/no-data; mkdir -p "$data"; extra=(--questions-dir "$QUESTIONS_DIR")
fi
for check in "$@"; do
  read -r model track pair ref <<< "$check"
  echo "== $name: $model $track $pair"
  "$work/$name/run_track.sh" "$model" "$track" "$data" "$work/out" ru --pairs "$pair" -k 8 \
    "${extra[@]}" < /dev/null
  got=$(find "$work/out" -name "${pair/:/_to_}.json" | head -1)
  python - "$got" "$ref/${pair/:/_to_}.json" <<'EOF' || status=1
import json, sys
new = {r["question_idx"]: r["output"] for r in json.load(open(sys.argv[1]))["results"]}
old = {r["question_idx"]: r["output"] for r in json.load(open(sys.argv[2]))["results"]}
same = sum(new[q] == old[q] for q in new)
print(f"{sys.argv[1]}: {same} of {len(new)} answers identical to the full run")
if same < len(new):
    print("differ: questions", *sorted(q for q in new if new[q] != old[q]))
sys.exit(0 if same == len(new) else 1)
EOF
  rm -rf "$work/out"
done
exit $status
