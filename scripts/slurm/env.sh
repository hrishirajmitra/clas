# Source this at the top of every job: `source scripts/slurm/env.sh`
export HF_HOME="${HF_HOME:-/share1/$USER/hf}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# Compute nodes only; the login node does not have Python 3.12.
module load u22/python/3.12.4 2>/dev/null
source "$HOME/venvs/clas/bin/activate"
