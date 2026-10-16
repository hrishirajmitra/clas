# Running on Ada (IIIT-H HPC)

Notes from setting this project up. Checked 11 Nov 2026.

## Hardware and limits
- Partition `u22`, account `research`, QoS `medium`: up to 4 GPUs, 40 CPUs, 125 GB RAM, 4-day wall time.
- Nodes carry 3-4 GPUs of 11 GB each. About 45 nodes are tagged with the Slurm feature `2080ti`
  (use `--constraint=2080ti`); the other ~31 are untagged. The one untagged node I ran on (gnode004) had a
  GTX 1080 Ti, so untagged nodes are probably older cards (inferred from a single sample).
  Neither card supports bf16 or FlashAttention 2, and the 1080 Ti (Pascal) has no tensor cores, so fp16
  is slow there. Load models in fp16.
- Llama-3.1-8B is ~16 GB in fp16, so it needs 2 GPUs (`device_map="auto"`). tiny-aya fits on one.
- The organisers evaluate on A100/H100, so nothing in the method may depend on the 2-GPU split.

## Python
- Python 3.12 (`module load u22/python/3.12.4`) exists only on compute nodes. The login node has
  system Python 3.9, so venvs built on 3.12 do not run there (`bad interpreter`).
- `~/venvs/clas` is a small venv that points at the torch/transformers install of another venv through
  a `.pth` file, to avoid a second ~6 GB torch install in a nearly full home directory.
  Build it with `scripts/slurm/setup_env.sh` on a compute node.

## Storage
- Home quota is 50 GB and nearly full. Large files go to `/share1/<user>`.
- `/share1` has a 100 GB space quota and a ~3000 file quota. Keep activations and results as a few large
  files, and never put a venv there.
- `HF_HOME=/share1/<user>/hf` (set in `scripts/slurm/env.sh`). The Hugging Face token lives there too.

## Network
- Login node reaches huggingface.co. Not yet verified for compute nodes, so download models from the
  login node.
- tiny-aya: ~6.7 GB, 18 files. Llama-3.1-8B: download without `original/` (the `.pth` copy is 16 GB
  and unused) to save space and files.
