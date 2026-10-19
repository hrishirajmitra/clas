# Related work and experiment queue

Notes from a literature pass. Apart from CLaS-Bench, entries are second-hand summaries: check the
paper before citing a number or relying on an implementation detail.

## What the benchmark paper does (CLaS-Bench, arXiv 2601.08331)
- DiffMean there is `h + alpha * d / ||d||` with `d = mean_target - mean_source`: a unit vector
  times alpha, estimated from far more text than we use. Our strength multiplies the raw
  difference, so the two scales are not comparable.
- Selected settings: Llama-3.1-8B layer 20, alpha 5. Chosen by inspecting sweeps.
- Early layers switch language at small alpha but lose coherence quickly; later layers need a
  larger alpha and degrade more slowly.
- DiffMean fails on low-resource targets (Maltese, Swahili, Georgian are far below the average),
  where prompting does much better. Prompting is not allowed here, so that is where the headroom is.
- LAPE neurons: set target-language neurons to their target mean and switch off source-language
  neurons; activate plus deactivate beats activate alone. Slightly below DiffMean on Llama.

## Ideas worth testing, in order
1. **Estimation hygiene.** Exclude the first (BOS) token from the means, use all training
   sentences rather than 500, and centre vectors on the all-language mean. The BOS state has a very
   different norm from other tokens, and languages tokenise to different lengths, so the share of
   BOS in each mean differs and leaks into the difference vector.
2. **Many layers, small strength** (ReCoVeR, arXiv 2509.14814): unit-normalised centred vectors
   added at all layers and all non-first positions with a small alpha, optionally restoring the
   original hidden norm. Reported to keep task accuracy nearly unchanged.
3. **Norm handling.** Restore or mildly rescale the hidden norm after the edit; strict
   preservation is reported to hurt at high strength, so it stays a tunable flag.
4. **Per-target layer and strength**, selected on validation by LSS.
5. **Gated or capped strength per token**: a small probe for "already in the target language", or
   a cap that keeps the edited state inside the target language's activation distribution.
   Our subspace clamp (`exp/clamp-schedule`) is a parameter-free version of the same idea.
6. **Fitted affine map** between source and target activation distributions (mean and covariance)
   instead of a constant shift; FLORES is parallel, so paired fitting is possible.
7. **Source-neuron deactivation** on top of DiffMean.
8. **Rotation instead of addition** (norm-preserving by construction); untested for language and
   reported fragile on small models, so only if a coherence gap remains.

Not planned: SAE-based variants (no SAE for tiny-aya, weak in the benchmark paper) and trained
low-rank adapters (reported to hurt unseen languages).

## Open questions nobody seems to have answered
- Does steering only the first few generated tokens keep the language? No published comparison
  found; `exp/clamp-schedule` adds the schedule to test it.
- Reported best layers disagree between papers (early versus about two thirds depth), so the
  layer has to be measured per model.
