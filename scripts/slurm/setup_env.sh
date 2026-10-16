#!/bin/bash
# Build ~/venvs/clas on a compute node, reusing torch from an existing venv.
#   sbatch -p u22 -A research -c 4 --mem=8G --wrap="bash scripts/slurm/setup_env.sh"
set -euo pipefail
BASE="${BASE_VENV:-$HOME/venvs/interference-unlearning}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

module load u22/python/3.12.4
rm -rf "$HOME/venvs/clas"
python3 -m venv "$HOME/venvs/clas"
source "$HOME/venvs/clas/bin/activate"

python -m pip install --quiet pytest
python -m pip install --quiet --no-deps -e "$REPO"

# Link the existing torch/transformers install last, so it cannot shadow
# this venv's own pip during the installs above.
SITE_NEW=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$BASE/lib/python3.12/site-packages" > "$SITE_NEW/base_env.pth"

python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
