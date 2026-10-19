# clas-steering

Inference-time language steering for the
[CLaS shared task](https://clas-semeval2027.github.io/clas.semeval2027/) (SemEval-2027 Task 7).

The task: make an LLM answer in a chosen target language by intervening on its
internal activations, without putting a target-language instruction in the prompt.
Official models are `meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global`.
Systems are scored on language forcing success (LFS, fastText language ID), output
relevance (OR, LLM judge) and their harmonic mean (LSS).

## Status

Done:
- [x] Residual-stream steering hooks, with unit tests in `tests/`
- [x] Model loading and chat generation (tiny-aya-global verified on a 2080 Ti)
- [x] FLORES+ and CLaS-Bench data download
- [x] Per-language activation caching
- [x] Difference-of-means steering
- [x] Layer x strength sweep (`scripts/run_steering.py --per-layer --strengths`; strength 0 is the unsteered baseline)
- [x] Language-forcing scoring (`scripts/score_lfs.py`)
- [x] First tiny-aya sweep on a 6-pair T1 subset; see [docs/results.md](docs/results.md)

In progress or not done:
- [ ] Local relevance judge (`scripts/judge.py` is written, not yet validated)
- [ ] Prompt baseline reproduced with the official evaluator
- [ ] Llama-3.1-8B-Instruct runs
- [ ] Full T1/T2/T3 validation runs
- [ ] Stronger methods: language neurons, subspace projection, multi-layer steering
- [ ] Bonus refusal track
- [ ] Submission packaging

## Layout

| Path | Contents |
|---|---|
| `src/steer/` | Model loading, steering hooks, generation, vectors |
| `scripts/` | Entry points; `scripts/slurm/` has the cluster job scripts |
| `tests/` | Unit tests (run on CPU with a tiny random model) |
| `third_party/CLaS-SemEval-2027/` | Official starter kit (git submodule) |
| `docs/` | Environment notes, results, leaderboard notes |

## Setup

```bash
git clone --recurse-submodules <this repo>
pip install -e ".[dev,eval]"
pytest
```

Both official models are gated on Hugging Face: accept their licences, then `hf auth login`.
Cluster setup is in [docs/environment.md](docs/environment.md).

## Usage

Each script's header comment has its full argument list. Steered generations for a track,
with one model load for all configurations:

```bash
python scripts/run_steering.py --model tiny-aya --track t1 --layers 20 --strengths 0 1 2 \
    --acts $ACTS/tiny-aya-global.pt --data-dir $CLAS_DATA --out generations
```

## Workflow

Run from the repository root, in this order:

1. `setup_env.sh`: builds the `~/venvs/clas` venv. `sbatch -p u22 -A research -c 4 --mem=8G --wrap="bash scripts/slurm/setup_env.sh"`
2. `install_eval.sbatch`: installs the language-ID dependency and checks it. `sbatch scripts/slurm/install_eval.sbatch`
3. `data.sbatch`: fetches FLORES+ and CLaS-Bench. `sbatch scripts/slurm/data.sbatch`
4. `test.sbatch`: runs the unit tests on a GPU node. `sbatch scripts/slurm/test.sbatch`
5. `smoke.sbatch`: steered and unsteered generation on one model. `sbatch scripts/slurm/smoke.sbatch [model]`
6. `cache.sbatch`: caches per-language mean activations. `sbatch scripts/slurm/cache.sbatch [model]`
7. `steer.sbatch`: steered generation, extra arguments go to `run_steering.py`. `sbatch scripts/slurm/steer.sbatch --model tiny-aya --track t1 --layers 18 ...`
8. `score.sbatch`: LFS for a generations directory (CPU). `sbatch scripts/slurm/score.sbatch <model-dir-name> <track-dir>`
9. `judge.sbatch`: LFS, judge relevance and LSS for a generations directory. `sbatch scripts/slurm/judge.sbatch <model-dir-name> <track-dir> [judge.py options]`

Llama-3.1-8B needs two GPUs in fp16: for `cache.sbatch` and `steer.sbatch`, add
`--gres=gpu:2 --mem=40G` on the sbatch command line.

## Documentation

- [docs/environment.md](docs/environment.md): cluster hardware, Python, storage, network
- [docs/results.md](docs/results.md): experiment log
- [docs/leaderboard.md](docs/leaderboard.md): leaderboard status, reference numbers, task rules

## Licence

MIT. The starter kit under `third_party/` is MIT, copyright Daniil Gurgurov.
