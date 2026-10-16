#!/bin/bash
# Build ~/venvs/clas on a compute node, reusing torch from an existing venv.
#   srun -p u22 -A research -c 4 --mem=8G scripts/slurm/setup_env.sh
set -euo pipefail
BASE="${BASE_VENV:-$HOME/venvs/interference-unlearning}"

module load u22/python/3.12.4
python3 -m venv "$HOME/venvs/clas"
source "$HOME/venvs/clas/bin/activate"

SITE_NEW=$(python -c "import site; print(site.getsitepackages()[0])")
SITE_BASE=$(ls -d "$BASE"/lib/python3.12/site-packages)
echo "$SITE_BASE" > "$SITE_NEW/base_env.pth"

pip install --quiet --upgrade pip
pip install --quiet pytest
pip install --quiet --no-deps -e "$(dirname "$0")/../.."

python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
