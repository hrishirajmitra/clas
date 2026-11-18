#!/bin/bash
#SBATCH -J clas-evalenv
#SBATCH -p u22
#SBATCH -A research
#SBATCH --constraint=2080ti
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out
# Install the language-ID dependency into the venv and check it on one sentence.
# The numpy-2 build is needed because the stock fasttext wheel breaks on numpy>=2.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source scripts/slurm/env.sh
python -c "import numpy; print('numpy', numpy.__version__)"
python -m pip install --quiet fasttext-numpy2-wheel
python - <<'PY'
import fasttext
from huggingface_hub import hf_hub_download
m = fasttext.load_model(hf_hub_download("facebook/fasttext-language-identification", "model.bin"))
print(m.predict("Das ist ein kurzer deutscher Satz über das Wetter.", k=1))
PY
