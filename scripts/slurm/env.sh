# Source this at the top of every job: `source scripts/slurm/env.sh`
#
# Compute nodes do not mount /share1, so models are cached on the node-local
# /ssd_scratch (downloaded on first use, reused when a job lands on the same node).
# Small artefacts (data, activations, generations) live in the home directory.
# The local disks are shared with other users and some nodes have a full one, so pick
# the first candidate with enough free space (override the need with MIN_FREE_GB).
if [ -z "${HF_HOME:-}" ]; then
  _need_kb=$(( ${MIN_FREE_GB:-30} * 1024 * 1024 ))
  for _d in /ssd_scratch /tmp; do
    _free_kb=$(df -Pk "$_d" 2>/dev/null | awk 'NR==2 {print $4}')
    if [ -n "$_free_kb" ] && [ "$_free_kb" -ge "$_need_kb" ] && mkdir -p "$_d/$USER/hf" 2>/dev/null; then
      export HF_HOME="$_d/$USER/hf"; break
    fi
  done
  if [ -z "${HF_HOME:-}" ]; then
    echo "env.sh: no local disk with ${MIN_FREE_GB:-30} GB free on $(hostname); resubmit or use --exclude=$(hostname)" >&2
    return 1 2>/dev/null || exit 1
  fi
fi
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
mkdir -p "$HF_HOME"
echo "HF_HOME=$HF_HOME on $(hostname)"
export CLAS_DATA="${CLAS_DATA:-$HOME/clas-data}"
export CLAS_OUT="${CLAS_OUT:-$HOME/clas-out}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# Compute nodes only; the login node does not have Python 3.12.
module load u22/python/3.12.4 2>/dev/null
source "$HOME/venvs/clas/bin/activate"
