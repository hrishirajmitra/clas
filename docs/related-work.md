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

## Later reading: methods for the open problems
Read at abstract level unless noted; numbers are the papers' own.
- **Fitted steering vectors.** BiPO (Cao et al., NeurIPS 2024, arXiv 2406.00045) and Mahmoud et
  al. (arXiv 2505.12584) treat the vector as the only trainable parameter. Our version
  (`scripts/train_vector.py`, round eighteen) fits a correction on top of DiffMean so the steered
  model reproduces its own instructed replies; it targets Llama's Maltese, where every mean-based
  vector failed.
- **Sparse dimensions** (Zhong et al., EACL 2026, arXiv 2510.07213): overwrite only the K=400
  dimensions where the target and reference means differ most. Llama-3.1-8B, layer 21: language
  accuracy 93.9 on high-resource targets. One hook; a candidate for fewer loops.
- **Norm-preserving edits.** Angular Steering (Vu and Nguyen, NeurIPS 2025, arXiv 2510.26243)
  rotates in a 2-D plane; Selective Steering (Dang and Ngo, arXiv 2601.19375) reports that
  Angular Steering's implementation does not keep the norm and breaks models under 7B.
- **Adaptive strength**: Dynamically Scaled Activation Steering (Ferrando et al., arXiv
  2512.03661) and EnSToM (Suh et al., Findings ACL 2025, arXiv 2505.16526) scale the edit per
  token; our gate is a parameter-free relative.
- **Language neurons** (Gurgurov et al., AACL 2025, arXiv 2507.22608): reported to work less well
  for low-resource languages, so unlikely to help Maltese.
- **Refusal across languages**: the refusal direction transfers across 14 languages (Wang et al.,
  arXiv 2505.17306); Aziz et al. (arXiv 2606.01196) find Llama needs target-language calibration.
  Candidate changes for the bonus track: make the refusal direction orthogonal to the language
  direction, and apply it only over the first tokens, where refusal is decided.

## Open questions nobody seems to have answered
- Does steering only the first few generated tokens keep the language? No published comparison
  found; `exp/clamp-schedule` adds the schedule to test it.
- Reported best layers disagree between papers (early versus about two thirds depth), so the
  layer has to be measured per model.
