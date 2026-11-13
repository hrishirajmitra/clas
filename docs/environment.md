# Running on Ada (IIIT-H HPC)

Notes from setting this project up on the cluster.

## Hardware and limits
- Partition `u22`, account `research`, QoS `medium`: up to 4 GPUs, 40 CPUs, 125 GB RAM, 4-day wall time.
- Nodes carry 3-4 GPUs of 11 GB each. About 45 nodes are tagged with the Slurm feature `2080ti`; the other
  ~31 are untagged, and the one I landed on (gnode004/006) had a GTX 1080 Ti (inferred from a few samples).
- **Always submit GPU jobs with `--constraint=2080ti`.** The installed PyTorch (2.10.0+cu128) ships kernels
  for sm_70 and newer only, so on a Pascal GTX 1080 Ti (sm_61) it fails with
  `CUDA error: no kernel image is available for execution on the device`. The 2080 Ti (sm_75) works.
- No bf16 and no FlashAttention 2 on these cards: load models in fp16.
- Llama-3.1-8B is ~16 GB in fp16, so it needs 2 GPUs (`device_map="auto"`). tiny-aya fits on one.
- The organisers evaluate on A100/H100, so nothing in the method may depend on the 2-GPU split.

## Python
- Python 3.12 (`module load u22/python/3.12.4`) exists only on compute nodes. The login node has
  system Python 3.9, so venvs built on 3.12 do not run there (`bad interpreter`).
- `~/venvs/clas` is a small venv that points at the torch/transformers install of another venv through
  a `.pth` file, to avoid a second ~6 GB torch install in a nearly full home directory.
  Build it with `scripts/slurm/setup_env.sh` on a compute node.

## Storage
- **Compute nodes do not mount `/share1`.** It is visible only from the login node, so nothing a job needs
  can live there. (Found out the hard way: a job failed with `No such file or directory: '/share1/...'`.)
- Home is 50 GB and shared by everything, so keep it for small artefacts: data (`~/clas-data`), cached
  activations and generations (`~/clas-out`), and the venv.
- Models go to the node-local `/ssd_scratch/$USER/hf` (writable, ~880 GB per node). Jobs download them on
  first use (the nodes can reach huggingface.co) and reuse them if a later job lands on the same node.
- The Hugging Face token is read from `~/.cache/huggingface/token` (mode 600) via `HF_TOKEN_PATH`.
- `/data3/u22` is shared across nodes but read-only for users.
- Llama-3.1-8B: download without `original/` (the `.pth` copy is 16 GB and unused).

## Network
- Compute nodes can reach huggingface.co and PyPI, so jobs can download models and install packages.
- tiny-aya is ~6.7 GB (18 files); Llama-3.1-8B is ~16 GB without `original/`.

## Unreliable nodes

Some nodes fail in ways that waste a job: a full local disk, a GPU that does not initialise
(PyTorch then sees no CUDA device), or a GPU that faults mid-run with an illegal memory access.
They are listed in `scripts/slurm/bad_nodes.txt`; submit with `scripts/slurm/submit.sh`, which
excludes them. Model loading raises if no GPU is usable instead of falling back to the CPU.

## Submission archive
`scripts/package_submission.sh <name> [llama table] [tiny-aya table] [llama bonus table]
[tiny-aya bonus table]`, run from the repo root on Ada, writes `$CLAS_OUT/submission/<name>.zip`
(about 24 MB unpacked): the steering code, the kit's `clas/` package, the six mean files, the
four tables with any fitted-vector file copied in beside them, `requirements.txt`, a README and
`run_track.sh <llama|tiny-aya> <t1|t2|t3|bonus> <data-dir> <out-dir> [ja|ru|de]`. Nothing is
written to the repo. Checked by unpacking the archive in an empty directory on a 2080 Ti node and
running two short tracks from it (Llama T2 with the fitted Maltese vector, tiny-aya bonus): both
wrote answers in the kit's format.
