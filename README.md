# clas-steering

Inference-time language steering for the
[CLaS shared task](https://clas-semeval2027.github.io/clas.semeval2027/) (SemEval-2027 Task 7).

The task: make an LLM answer in a chosen target language by intervening on its
internal activations, without putting a target-language instruction in the prompt.
Official models are `meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global`.
Systems are scored on language forcing success (LFS, fastText language ID), output
relevance (OR, LLM judge) and their harmonic mean (LSS).

## Status

Early setup. Nothing here has produced a steering result yet.

- [x] Residual-stream steering hooks (4 unit tests pass on Ada)
- [ ] Model loading and deterministic chat generation
- [ ] Prompt baseline reproduced with the official evaluator
- [ ] Difference-of-means steering vectors from FLORES-200
- [ ] Layer and strength sweeps on CLaS-Bench

## Layout

| Path | Contents |
|---|---|
| `src/steer/` | Model loading, steering hooks, generation |
| `scripts/` | Entry points; `scripts/slurm/` has the cluster job scripts |
| `tests/` | Unit tests (run on CPU with a tiny random model) |
| `third_party/CLaS-SemEval-2027/` | Official starter kit (git submodule): data download, language registry, evaluator |
| `docs/` | Environment notes and experiment logs |

## Setup

```bash
git clone --recurse-submodules <this repo>
pip install -e ".[dev,eval]"
pytest
```

Both official models are gated on Hugging Face: accept their licences, then `hf auth login`.
Cluster-specific setup is in [docs/environment.md](docs/environment.md).

## Licence

MIT. The starter kit under `third_party/` is MIT, copyright Daniil Gurgurov.
