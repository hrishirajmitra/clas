# Source this at the top of every job: `source scripts/slurm/env.sh`
#
# Compute nodes do not mount /share1, so models are cached on the node-local
# /ssd_scratch (downloaded on first use, reused when a job lands on the same node).
# Small artefacts (data, activations, generations) live in the home directory.
export HF_HOME="${HF_HOME:-/ssd_scratch/$USER/hf}"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
mkdir -p "$HF_HOME"
export CLAS_DATA="${CLAS_DATA:-$HOME/clas-data}"
export CLAS_OUT="${CLAS_OUT:-$HOME/clas-out}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# Compute nodes only; the login node does not have Python 3.12.
module load u22/python/3.12.4 2>/dev/null
source "$HOME/venvs/clas/bin/activate"
