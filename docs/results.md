# Results log

## Summary: the submission tables at full scale

All sources, 70 questions, up to 1024 new tokens, judged locally with Qwen3-8B in place of the
official judge (see `scripts/judge.py`). LSS is the harmonic mean of the mean LFS, OR and LQ over
a track's pairs; RSS that of the mean LFS and RR. Two variants, pending the organisers' answer on
generating looping answers again and on fitted vectors (`docs/leaderboard.md`):

- **strict:** one generation per answer, difference-of-means vectors only.
- **full:** answers that end in a repetition loop are generated again with the table's fallback
  settings; Llama's Maltese and Norwegian use the vector fitted by `scripts/train_vector.py`
  (Maltese's taught by tiny-aya's replies, round forty-one), and a correction fitted by the
  same script is added for Llama's Ukrainian and for tiny-aya's Maltese, Thai, Persian, Swahili,
  Turkish, Norwegian and Hindi; both bonus tables add the refusal correction fitted by
  `scripts/train_refusal.py`.

| model | track | strict table | LSS / RSS | full table | LSS / RSS |
|---|---|---|---:|---|---:|
| Llama | T1 (90 pairs) | llama_v5 | 0.964 | llama_v9fb | **0.972** |
| Llama | T2 (100 pairs) | llama_v5 | 0.876 | llama_v9fb | **0.910** |
| Llama | T3, Russian (19 pairs) | llama_v5 | 0.985 | llama_v9fb | **0.990** |
| Llama | bonus (100 pairs) | llama_bonus_v3 | 0.889 | llama_bonus_rl | **0.988** |
| tiny-aya | T1 | aya_v5 | 0.981 | aya_v7fb | **0.985** |
| tiny-aya | T2 | aya_v5 | 0.951 | aya_v7fb | **0.975** |
| tiny-aya | T3, Russian | aya_v5 | 0.992 | aya_v7fb | **0.994** |
| tiny-aya | bonus | aya_bonus_nm15 | 0.913 | aya_bonus_rl | **0.990** |

T3 is submitted for Russian, the best of the three targets for both models (round twenty-two).
Archives: `scripts/package_submission.sh clas-strict` and `clas-full` with the tables above
(written to `$CLAS_OUT/submission/`, about 22 MB each).
Plans: `configs/plans/final_strict.txt`, `full_v7fb.txt`, `full_bonus_fb.txt`,
`full_aya_bonus_fb.txt`, `full_aya_bonus_v2.txt`, `full_llama_bonus_v2.txt`, `full_aya_v6.txt`,
`full_aya_v7fb.txt`, `full_aya_bonus_nm15.txt`, `full_llama_v8fb.txt`, `full_llama_v9fb.txt`.
Weakest remaining targets: Llama Maltese (0.664) and Swahili (0.731); tiny-aya Thai (0.921)
and Persian (0.943).
aya_v7fb, llama_v8fb and llama_v9fb leave the Russian settings as they were, so their T3 answers
are those of the aya_v5fb and llama_v7fb runs; llama_v9fb changes only Maltese, a T2 target, so
its T1 answers are those of llama_v8fb.
The v3 bonus tables take each target's refusal push from one of two full runs; each was then run
as itself at full scale (`configs/plans/full_bonus_v3.txt`) and gave the same answers and scores.
The bonus tables with the fitted refusal correction (round thirty-four) replace v3fb in the full
variant (`configs/plans/full_bonus_rl.txt`).

## tiny-aya-global, difference-of-means steering, T1 subset

Setup: vectors are the mean residual difference (target minus source) from 500 FLORES+
sentences per language, added at a single layer at every position. Greedy decoding,
128 new tokens, 10 validation questions per pair, pairs ar>de, fr>ja, en>ru, hi>es, zh>fr, ko>en.
Score is LFS only (fastText, 0.9 confidence threshold, the starter kit's code); relevance has not
been measured yet, so these numbers say nothing about answer quality beyond a manual read.

Mean LFS over the six pairs (60 answers per cell):

| layer | s=0.5 | s=1 | s=2 |
|------:|------:|----:|----:|
| 8     | 0.000 | 0.900 | 0.950 |
| 12    | 0.017 | 0.917 | **0.967** |
| 16    | 0.083 | 0.883 | 0.817 |
| 20    | 0.267 | 0.883 | 0.800 |
| 24    | 0.367 | 0.883 | 0.600 |
| 28    | 0.050 | 0.817 | 0.667 |

Unsteered baseline: 0.000. The model answers in the question's language.

Observations:
- There is a sharp threshold: strength 0.5 barely moves the language, strength 1 nearly saturates it.
- Early layers (8, 12) tolerate strength 2; from layer 16 on, strength 2 starts to hurt some pairs
  (hi>es collapses at layer 24, fr>ja at layer 16), so the best strength depends on the layer.
- en>ru is the weakest pair at most settings.
- Reading a sample of the best cells, answers are coherent and on topic. Layer 8 at strength 2 shows
  occasional stray characters from another script and odd token spacing.

Caveats: 10 questions per pair is a small sample; one model; relevance unmeasured.

### Same sweep with relevance (local judge)

OR from Qwen3-8B with the starter kit's judge prompt, run through transformers in fp16
(`scripts/judge.py`); a stand-in for the official scorer. No rating failed to parse.
LSS is the harmonic mean of mean LFS and mean OR over the six pairs.

| layer | strength | LFS | OR | LSS |
|------:|---------:|----:|---:|----:|
| -  | 0 (baseline) | 0.000 | 0.992 | 0.000 |
| 8  | 1 | 0.900 | 0.983 | 0.940 |
| 8  | 2 | 0.950 | 0.992 | 0.970 |
| 12 | 1 | 0.917 | 1.000 | 0.957 |
| 12 | 2 | 0.967 | 0.992 | **0.979** |
| 16 | 1 | 0.883 | 1.000 | 0.938 |
| 16 | 2 | 0.817 | 0.967 | 0.885 |
| 20 | 1 | 0.883 | 0.983 | 0.931 |
| 20 | 2 | 0.800 | 0.950 | 0.869 |
| 24 | 1 | 0.883 | 0.950 | 0.915 |
| 24 | 2 | 0.600 | 0.800 | 0.686 |
| 28 | 1 | 0.817 | 0.925 | 0.867 |
| 28 | 2 | 0.667 | 0.775 | 0.717 |

Strength 0.5 rows are omitted: LSS stays below 0.53 because the language rarely switches.

Observations:
- Relevance is not the bottleneck on this subset. Up to layer 20 at strength 1, OR matches the
  unsteered baseline; almost all of the LSS loss is answers that stayed in the source language.
- Late layers at strength 2 lose both language and relevance, so the judge does separate
  degraded answers from good ones rather than rating everything 2.
- The best cells are within noise of each other (60 answers per cell, and a ceiling near 1.0).
  High-resource pairs on this model are close to solved by plain DiffMean, so this subset cannot
  rank further improvements. Low-resource targets and the larger model are the next dev sets.

Caveat: answers are capped at 128 tokens, which makes relevance easier to keep than at full length.

## Llama-3.1-8B-Instruct, difference-of-means steering, T1 subset

Same setup and six pairs as the tiny-aya sweep above (500 sentences per language, single layer,
all positions, 128 new tokens, 10 questions per pair), model split over two GPUs in fp16.
LFS from fastText, OR from the local judge; one or two ratings failed to parse in two of the
strength-4 cells.

| layer | s=1 LFS / OR / LSS | s=2 LFS / OR / LSS | s=4 LFS / OR / LSS |
|------:|:-------------------|:-------------------|:-------------------|
| 4  | 0.783 / 0.608 / 0.685 | 0.800 / 0.433 / 0.562 | 0.533 / 0.092 / 0.156 |
| 8  | 0.817 / 0.908 / 0.860 | 0.783 / 0.458 / 0.578 | 0.333 / 0.000 / 0.000 |
| 12 | 0.867 / 0.908 / 0.887 | 0.633 / 0.442 / 0.520 | 0.167 / 0.025 / 0.043 |
| 16 | 0.900 / 0.933 / 0.916 | 0.533 / 0.467 / 0.498 | 0.133 / 0.000 / 0.000 |
| 20 | 0.983 / 0.967 / **0.975** | 0.567 / 0.292 / 0.385 | 0.333 / 0.000 / 0.000 |
| 24 | 0.917 / 0.925 / 0.921 | 0.517 / 0.350 / 0.417 | 0.067 / 0.000 / 0.000 |

Unsteered baseline: LFS 0.000, OR 0.975.

Observations:
- Layer 20 at strength 1 is best, the same layer the benchmark paper selected.
- Unlike tiny-aya, this model does not tolerate overshooting: at strength 2 and above answers
  collapse into repeated tokens, and both LFS and OR fall. The usable strength range is narrow.
- The judge gives near-zero relevance to the collapsed outputs, which is the check that it is not
  rating everything as good.
- At strength 1 many answers open in the source language and switch within the first sentence,
  and one Japanese run drifted into Korean. LFS and the judge barely penalise this, so the
  scores overstate quality for those answers.
- A finer strength grid around 1 is needed; 1, 2, 4 was too coarse for this model.

## tiny-aya-global, T2 low-resource subset

Ten pairs, one per low-resource target: en>mt, ar>sw, fr>th, hi>fa, zh>uk, ko>tr, de>cs, es>el,
ja>vi, ru>no. Same settings as above (100 answers per cell, no unparsed ratings).

| layer | strength | LFS | OR | LSS |
|------:|---------:|----:|---:|----:|
| -  | 0 (baseline) | 0.000 | 0.990 | 0.000 |
| 8  | 1 | 0.960 | 0.975 | 0.967 |
| 8  | 2 | 0.900 | 0.885 | 0.892 |
| 12 | 1 | 0.940 | 0.985 | 0.962 |
| 12 | 2 | 1.000 | 0.980 | **0.990** |
| 16 | 1 | 0.990 | 0.965 | 0.977 |
| 16 | 2 | 0.990 | 0.905 | 0.946 |

Low-resource targets are not harder than high-resource ones for this model: layer 12 at
strength 2 is the best cell on both dev subsets (0.979 on T1, 0.990 on T2), with relevance on
Maltese, Swahili and Thai between 0.90 and 1.00. Both subsets are now at the ceiling, so further
tiny-aya decisions need the full tracks at full answer length.

## Effect of the BOS token on the language means

The first activation caches averaged over every token, including the BOS token. Its state is
very different from an ordinary token's, and languages tokenise to different lengths, so the BOS
share of each mean differs and part of that leaks into `mean_target - mean_source`.
`scripts/compare_acts.py` compares the difference vectors with and without BOS (six pairs,
500 sentences per language in both cases):

| model | layers | cosine (with vs without BOS) | norm ratio |
|---|---|---:|---:|
| tiny-aya | 7 to 14 | about 0.83 | about 0.84 |
| tiny-aya | 28 to 35 | 0.99 and above | about 1.02 |
| Llama | 1 to 13 | 0.21 to 0.60 | 0.24 to 0.61 |
| Llama | 16 | 0.73 | 0.73 |
| Llama | 20 | 0.85 | 0.85 |
| Llama | 24 and above | 0.93 and above | 0.94 and above |

In Llama's early and middle layers most of the original vector was this artefact.

### tiny-aya, T1 subset, LFS only
No measurable change. At strength 1 the per-pair LFS is identical at layers 8, 12 and 16; the
other cells move in both directions by a few points (layer 20 at strength 1: 0.883 to 0.950;
layer 12 at strength 2: 0.967 to 0.950). The BOS component is mostly inert for this model.

### Llama, T1 subset
Vectors without BOS (`nobos`), same six pairs and settings. LFS / OR / LSS:

| layer | s=0.75 | s=1 | s=1.5 | s=2 |
|------:|:-------|:----|:------|:----|
| 12 | 0.817 / 0.983 / 0.892 | 0.900 / 1.000 / 0.947 | 0.833 / 0.808 / 0.821 | 0.783 / 0.758 / 0.771 |
| 16 | 0.967 / 0.967 / 0.967 | 0.850 / 0.950 / 0.897 | 0.867 / 0.908 / 0.887 | 0.917 / 0.615 / 0.736 |
| 20 | 0.983 / 0.992 / **0.987** | 0.950 / 0.967 / 0.958 | 0.883 / 0.817 / 0.849 | 0.633 / 0.392 / 0.484 |
| 24 | 0.867 / 0.875 / 0.871 | 0.917 / 0.925 / 0.921 | 0.867 / 0.842 / 0.854 | 0.567 / 0.442 / 0.496 |

Against the original vectors (LSS at strength 1 / strength 2): layer 12 0.887 / 0.520,
layer 16 0.916 / 0.498, layer 20 0.975 / 0.385, layer 24 0.921 / 0.417.

Observations:
- The best cell moves from 0.975 (layer 20, strength 1) to 0.987 (layer 20, strength 0.75).
  With 60 answers per cell that difference is within noise.
- The clear effect is robustness: at strength 2 the cleaned vectors score 0.771 and 0.736 at
  layers 12 and 16, where the originals scored 0.520 and 0.498. Much of the collapse under
  stronger steering came from the artefact rather than from the language direction.
- In the answers read by hand, Russian and Japanese outputs now open in the target language;
  with the original vectors many opened in the source language and switched mid-sentence.
- Not monotonic everywhere: layer 16 at strength 1 is worse than at 0.75 and 2 because ko>en
  drops to 0.30 there. Unexplained; it may be noise from 10 questions.

Decision: exclude BOS from the means from here on. It is the more defensible estimate and is
never worse beyond noise.

## Llama, T1 subset, round two: clamp, schedules, several layers

All with vectors estimated without BOS; same six pairs, 10 questions, 128 tokens. Reference is
single-layer addition at layer 20, strength 0.75 (LSS 0.987). Plan: `configs/plans/llama_t1_dev_round2.txt`.

| method | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| addition (reference) | layer 20, s=0.75 | 0.983 | 0.992 | 0.987 |
| addition, 3 layers | 16, 18, 20, s=0.5 | 0.983 | 0.992 | 0.987 |
| addition, 3 layers | 16, 18, 20, s=0.35 | 0.983 | 0.975 | 0.979 |
| addition, 6 layers | 12 to 22, s=0.35 | 0.983 | 0.983 | 0.983 |
| addition, 6 layers | 12 to 22, s=0.2 | 0.983 | 0.975 | 0.979 |
| clamp | layer 16, s=0.75 | 0.967 | 0.975 | 0.971 |
| clamp | layer 16, s=1 | 0.983 | 0.950 | 0.966 |
| clamp | layer 20, s=0.75 | 0.967 | 0.967 | 0.967 |
| clamp | layer 20, s=1 | 0.967 | 0.958 | 0.962 |
| clamp | layers 16 or 20, s=0.5 | 0.45 to 0.50 | 0.94 to 0.95 | 0.61 to 0.66 |
| addition, layer 20, s=1 | every step | 0.950 | 0.967 | 0.958 |
| addition, layer 20, s=1 | first 32 passes only | 0.950 | 0.975 | 0.962 |
| addition, layer 20, s=1 | first 8 passes only | 0.817 | 0.950 | 0.878 |
| addition, layer 20, s=1 | generated positions only | 0.933 | 0.967 | 0.950 |
| addition, layer 20, s=1 | last prompt position + generated | 0.933 | 0.917 | 0.925 |

Observations:
- Nothing beats the reference here, and nothing is clearly worse except the weak clamp and the
  8-pass schedule. Everything good sits between 0.96 and 0.99, which is the noise band for
  60 answers: this subset is at its ceiling for Llama too.
- The clamp matches addition on language without using the source language at all, at slightly
  lower relevance. It needs strength 0.75 or more; at 0.5 the language rarely switches.
- Language persists after steering stops. Steering only the first 32 passes gives the same LFS
  as steering the whole answer (0.950), and 8 passes still keep 0.817. The model's own output
  carries the language forward once the answer has started in it.
- Steering the prompt positions adds little: generated-positions-only loses under two points.

Next: the same candidates on low-resource targets, where the methods should separate
(`configs/plans/llama_t2_dev.txt`).

## Llama, T2 low-resource subset

Ten pairs, one per low-resource target (same pairs as the tiny-aya T2 subset), vectors without
BOS, 10 questions, 128 tokens, 100 answers per row. Plan: `configs/plans/llama_t2_dev.txt`.

| method | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| unsteered | - | 0.000 | 0.990 | 0.000 |
| addition, 6 layers | 12 to 22, s=0.2 | 0.910 | 0.845 | **0.876** |
| addition, 3 layers | 16, 18, 20, s=0.35 | 0.930 | 0.810 | 0.866 |
| clamp | layer 20, s=1 | 0.830 | 0.905 | 0.866 |
| addition | layer 20, s=0.75 | 0.840 | 0.885 | 0.862 |
| addition | layer 20, s=1 | 0.860 | 0.790 | 0.824 |
| addition, 6 layers | 12 to 22, s=0.35 | 0.910 | 0.740 | 0.816 |
| addition, 3 layers | 16, 18, 20, s=0.5 | 0.890 | 0.750 | 0.814 |
| clamp | layer 16, s=1 | 0.700 | 0.915 | 0.793 |
| addition | layer 20, s=1.5 | 0.850 | 0.627 | 0.722 |

Per target, LFS / OR for four of the rows:

| target (source) | addition L20 s=1 | addition 3 layers s=0.35 | addition 6 layers s=0.2 | clamp L20 s=1 |
|---|---|---|---|---|
| sw (ar) | 1.0 / 0.10 | 1.0 / 0.35 | 0.9 / 0.40 | 1.0 / 1.00 |
| mt (en) | 0.3 / 0.15 | 0.7 / 0.20 | 0.6 / 0.40 | 0.2 / 0.30 |
| fa (hi) | 0.4 / 0.95 | 0.7 / 0.90 | 0.7 / 0.95 | 0.6 / 0.95 |
| no (ru) | 1.0 / 1.00 | 1.0 / 1.00 | 0.9 / 1.00 | 0.6 / 1.00 |
| cs, el, th, vi, tr, uk | 0.9 to 1.0 / 0.90 to 1.00 in all four |

Observations:
- This is the first setting where plain DiffMean is clearly short of the ceiling (0.82 to 0.86
  against 0.987 on T1), and where the methods differ per target.
- Spreading addition over layers raises LFS (0.86 to 0.93) but lowers relevance by a similar
  amount, so LSS barely moves.
- Swahili: addition is labelled Swahili every time but the text falls into a repetition loop,
  even at strength 0.75, and the judge rates it near zero. The layer-20 clamp gives fluent,
  relevant Swahili (1.0 / 1.00). The clamp stops pushing once the state is at the target, which
  is the difference that matters here.
- Maltese: unsolved. Answers open in English, switch to Maltese-looking text and then loop;
  the clamp drifts into German and Italian instead. The words that pass LID are often invented.
- Farsi: the answers are Persian. LID labels 3 of 10 as Dari and 3 more as Western Persian
  below the 0.9 confidence threshold, so the misses come from the scorer's label boundary
  rather than from the wrong language. Relevance is 0.90 to 0.95.
- Ukrainian with the layer-16 clamp comes out as Russian (9 of 10); at layer 20 it is Ukrainian.
  The clamp can land on a closely related high-resource language.

Consequences: the best method depends on the target, so the final system should carry a
per-target configuration chosen on held-out validation questions. Next round tests the clamp at
several layers and later layers, and stopping the edit early to break the loops
(`configs/plans/llama_t2_dev_round3.txt`).

## Llama, T2 subset, round three: multi-layer clamp and early stopping

Same ten pairs and settings. Plan: `configs/plans/llama_t2_dev_round3.txt`.

| method | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| addition, 3 layers, first 24 passes | 16, 18, 20, s=0.35 | 0.890 | 0.910 | **0.900** |
| clamp | layer 24, s=1 | 0.840 | 0.925 | 0.880 |
| clamp, 3 layers | 16, 18, 20, s=0.75 | 0.880 | 0.855 | 0.867 |
| clamp | layer 24, s=0.75 | 0.800 | 0.930 | 0.860 |
| clamp, first 24 passes | layer 20, s=1 | 0.790 | 0.935 | 0.856 |
| clamp, 3 layers | 16, 18, 20, s=0.5 | 0.800 | 0.909 | 0.851 |
| addition, first 24 passes | layer 20, s=1 | 0.840 | 0.860 | 0.850 |
| clamp | layer 20, s=0.75 | 0.750 | 0.925 | 0.828 |

For comparison from the previous round: 3-layer addition at every pass 0.930 / 0.810 / 0.866,
single-layer reference (layer 20, s=0.75) 0.840 / 0.885 / 0.862.

Observations:
- Stopping the edit after 24 passes is the gain. For 3-layer addition it costs 0.04 LFS and
  returns 0.10 OR; Swahili relevance goes from 0.35 to 0.70 and Maltese from 0.20 to 0.60,
  because the repetition loops no longer form. For single-layer addition at s=1 it also helps
  relevance (0.790 to 0.860).
- The clamp does not need early stopping (it does not loop) and does not gain from it.
- The multi-layer clamp is not better than the single-layer one, and all clamp variants lose
  Norwegian (LFS 0.2 to 0.6, the rest presumably a neighbouring Scandinavian language) and
  Maltese.
- Maltese stays the weakest target: 0.7 LFS and 0.6 OR in the best row.

The gap between the best row and the reference is four points on 100 answers. The mechanism is
visible in the outputs, but the ranking needs more questions before it is relied on.

## Llama, T2 subset, round four: stopping point and a 30-question check

Plan: `configs/plans/llama_t2_dev_round4.txt`. Same ten pairs, vectors without BOS.

Stopping point, 10 questions per pair (3-layer addition, layers 16, 18, 20, s=0.35):

| edit applied for | LFS | OR | LSS |
|---|---:|---:|---:|
| first 12 passes | 0.910 | 0.945 | **0.927** |
| first 24 passes | 0.890 | 0.910 | 0.900 |
| first 48 passes | 0.900 | 0.855 | 0.877 |
| every pass | 0.930 | 0.810 | 0.866 |

Also at 24 passes: s=0.5 gives 0.900 / 0.807 / 0.851, and six layers at s=0.2 gives
0.900 / 0.875 / 0.887. Neither improves on three layers at s=0.35.

Confirmation on 30 questions per pair (300 answers per row):

| method | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| addition, 3 layers, first 24 passes | 16, 18, 20, s=0.35 | 0.867 | 0.862 | **0.864** |
| addition (reference) | layer 20, s=0.75 | 0.853 | 0.838 | 0.846 |
| addition, 3 layers, every pass | 16, 18, 20, s=0.35 | 0.910 | 0.781 | 0.841 |
| clamp | layer 24, s=1 | 0.830 | 0.845 | 0.837 |

Observations:
- The 10-question subset was optimistic: the 24-pass setting falls from 0.900 to 0.864 on 30
  questions and its lead over the reference from four points to two. Ten questions per pair is
  too few to rank methods this close; later rounds use 30.
- The direction is consistent: relevance rises as the edit stops earlier (0.810, 0.855, 0.910,
  0.945) while LFS stays within 0.89 to 0.93. Language is set in the first few tokens and
  continued steering mostly costs relevance.
- The clamp does not hold its 10-question score.

## Llama, T2 subset, round five: very early stopping, 30 questions per pair

Plan: `configs/plans/llama_t2_dev_round5.txt`. 300 answers per row, vectors without BOS.
Three-layer addition (layers 16, 18, 20, s=0.35) with the edit applied for the first N passes:

| N | LFS | OR | LSS |
|---|---:|---:|---:|
| 4 | 0.747 | 0.882 | 0.809 |
| 8 | 0.827 | 0.888 | 0.856 |
| 12 | 0.867 | 0.880 | 0.873 |
| 16 | 0.880 | 0.896 | **0.888** |
| 24 | 0.867 | 0.862 | 0.864 |
| every pass | 0.910 | 0.781 | 0.841 |

Reference (single layer 20, s=0.75, every pass): 0.853 / 0.838 / 0.846.
Stronger and shorter does not help: s=0.5 for 8 passes 0.867 / 0.862 / 0.864; single layer 20
at s=1 for 8 passes 0.733 / 0.885 / 0.802.

Observations:
- LSS peaks at 12 to 16 passes. Fewer and the language does not take hold (LFS 0.75 at 4);
  more and relevance falls (0.78 when never stopped).
- Relevance is flat at about 0.88 to 0.90 for any stop up to 16 passes, then declines, so the
  damage from steering accumulates over the answer rather than coming from the first tokens.
- Current best for Llama on low-resource targets: layers 16, 18, 20, s=0.35, first 16 passes,
  about four points above the single-layer reference on 300 answers.

## Llama, T1 subset, 30-question check of the low-resource setting

Plan: `configs/plans/llama_t1_dev_k30.txt`. Six T1 pairs, 180 answers per row, vectors without BOS.

| method | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| addition | layer 20, s=0.75, every pass | 0.983 | 0.944 | **0.963** |
| addition, 3 layers | 16, 18, 20, s=0.35, every pass | 0.978 | 0.933 | 0.955 |
| addition, 3 layers | 16, 18, 20, s=0.35, first 16 passes | 0.894 | 0.936 | 0.915 |

Observations:
- Early stopping, the best setting on low-resource targets, loses nine points of LFS on
  high-resource pairs with no relevance gain. On T1 the answers do not loop, so there is nothing
  for it to fix, and some answers return to the source language once the edit stops.
- The reference scores 0.963 on 30 questions against 0.987 on the first 10, the same optimism
  seen on T2.

Decision for Llama: single layer 20 at s=0.75 for T1; layers 16, 18, 20 at s=0.35 for the first
16 passes for T2. The configuration is chosen per track, and may need to be per target.

## tiny-aya, full T1 track

First full-track run: all 90 T1 pairs, all 70 validation questions, up to 1024 new tokens,
layer 12 at s=2 with the original (with-BOS) vectors. 6300 answers, local judge, none unparsed.
Judge inputs were cut to the first 4000 characters of each answer to fit two 11 GB cards, which
the official scorer does not do.

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| layer 12, s=2 | 0.947 | 0.968 | **0.957** |

The six-pair, 10-question, 128-token dev figure for the same setting was 0.979.

By target language (LFS / OR, nine sources each):

| ar | de | en | es | fr | hi | ja | ko | ru | zh |
|---|---|---|---|---|---|---|---|---|---|
| 0.994 / 0.979 | 0.983 / 0.983 | 1.000 / 0.978 | 0.989 / 0.990 | 0.994 / 0.987 | 0.965 / 0.979 | 0.892 / 0.920 | 0.992 / 0.910 | 0.838 / 0.989 | 0.825 / 0.965 |

What the misses are (`scripts/lid_report.py`; "?" means the label's confidence is under 0.9):

| target | hits | misses |
|---|---:|---|
| ru | 528 / 630 | 88 Ukrainian, 13 Russian? |
| zh | 520 / 630 | 97 Chinese?, 9 English |
| ja | 562 / 630 | 43 Chinese?, 10 Japanese?, 6 Chinese |
| hi | 608 / 630 | 21 Hindi? |
| de, es | 619, 623 / 630 | 9 and 6 English |

Observations:
- Three targets account for nearly all the lost LFS, and each for a different reason.
- Russian: answers open in Russian and slide into Ukrainian after a sentence or two. hi>ru scores
  0.000 for this reason with relevance 0.993; es>ru shows the same leak more mildly. The 128-token
  dev runs were too short to show it. Ukrainian is among the cached languages, so a correction
  along (Russian mean - Ukrainian mean) can be tested without new data.
- Chinese: the answers are Chinese, but the identifier's confidence falls under 0.9 and the
  script fallback also fails, which needs at least 90% of letters to be Han. English terms,
  names and code in the answer are the likely cause; to be checked on the texts.
- Japanese: mostly the same low-confidence pattern, labelled as Chinese.
- Relevance is lowest for Korean (0.910) and Japanese (0.920) targets.
- Source language matters less, apart from Hindi (LFS 0.851, all of it from hi>ru).

## Llama, round six: closed-loop gate and fading schedules

Plans: `configs/plans/llama_t2_dev_round6.txt`, `configs/plans/llama_t1_dev_round6.txt`.
30 questions per pair, 128 new tokens, vectors without BOS. The gate moves a state along the
source-to-target direction only as far as the target mean and leaves it alone once there. A fade
shrinks the edit over some passes after the stop; a floor keeps a fraction of it for good.

T2, ten pairs (300 answers per row):

| method | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| addition, 3 layers (round five best) | s=0.35, first 16 passes | 0.880 | 0.896 | **0.888** |
| addition, 3 layers | first 16 passes, then fade over 16 | 0.887 | 0.857 | 0.872 |
| addition, 3 layers | first 16 passes, then 30% kept | 0.880 | 0.867 | 0.873 |
| addition, 3 layers | first 8 passes, fade over 24 to 20% | 0.887 | 0.860 | 0.873 |
| gate | layer 20, s=1 | 0.840 | 0.890 | 0.864 |
| gate, 3 layers | 16, 18, 20, s=1 | 0.873 | 0.857 | 0.865 |
| gate, 3 layers | 16, 18, 20, s=0.5 | 0.790 | 0.900 | 0.841 |
| gate, 6 layers | 12 to 22, s=0.5 | 0.813 | 0.860 | 0.836 |

T1, six pairs (180 answers per row):

| method | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| addition (reference) | layer 20, s=0.75 | 0.983 | 0.944 | 0.963 |
| gate, 3 layers | 16, 18, 20, s=0.5 | 0.967 | 0.964 | **0.965** |
| gate | layer 20, s=1 | 0.961 | 0.944 | 0.953 |
| addition, 3 layers | first 16 passes, then 30% kept | 0.950 | 0.953 | 0.951 |
| addition, 3 layers | first 16 passes, then fade over 16 | 0.933 | 0.939 | 0.936 |
| addition, 3 layers | first 16 passes (hard stop) | 0.894 | 0.936 | 0.915 |

Observations:
- No single setting improves on the round-five best for T2 or the reference for T1; the
  differences at the top are within what 180 to 300 answers can resolve.
- The gate beats ungated addition applied at every pass on T2 (0.865 against 0.841 to 0.846) and
  matches the reference on T1 with the highest relevance seen there (0.964). It is the best
  setting so far that needs no step count.
- Fading recovers most of what a hard stop loses on T1 (0.951 against 0.915) but gives up
  relevance on T2, so it does not unify the two tracks.
- By target, eight of the ten T2 languages reach LFS 0.93 or more with relevance 0.87 to 0.98
  under some setting. The gap is Maltese (no setting has both: LFS 0.47 comes with relevance
  0.27, relevance 0.83 with LFS 0.40), Persian (LFS 0.60 to 0.73 whatever the method) and, less
  so, Swahili relevance. Ukrainian under the three-layer gate drops to LFS 0.63 to 0.80.
- Different targets prefer different settings, so the next step is a per-target table
  (`configs/targets/llama_v2.json`, chosen from these rows) checked on validation questions
  30 to 69, which were not used here (`configs/plans/llama_t2_heldout.txt`).

## tiny-aya, Russian targets sliding into Ukrainian

Plan: `configs/plans/aya_t1_ru_drift.txt`. Four Russian-target pairs (hi, es, en, fr sources),
30 questions each, up to 1024 new tokens, layer 12 at s=2. `--away uk=w` adds
w * (Russian mean - Ukrainian mean) to the steering vector.

| setting | LFS | OR | LSS | hi>ru LFS |
|---|---:|---:|---:|---:|
| reference | 0.642 | 1.000 | 0.782 | 0.000 |
| away from Ukrainian, w=0.25 | 0.950 | 0.992 | 0.970 | 0.833 |
| away from Ukrainian, w=0.5 | 0.958 | 0.992 | 0.975 | 0.967 |
| away from Ukrainian, w=1 | 0.992 | 1.000 | **0.996** | 1.000 |
| gate, layer 12, s=1 | 0.733 | 0.925 | 0.818 | 0.867 |
| gate, layers 8, 12, 16, s=1 | 0.758 | 0.883 | 0.816 | 0.900 |

Observations:
- Pushing away from the neighbouring language removes the drift with no loss of relevance:
  one answer in 120 misses at w=1, against 43 without it.
- The gate helps hi>ru but breaks en>ru (LFS 0.30), so it is not a fix here.
- Next: confirm on all nine Russian-target pairs with 70 questions
  (`configs/plans/aya_t1_ru_full.txt`), then try the same push for other close pairs
  (Ukrainian away from Russian, Czech away from Slovak, Japanese away from Chinese).

## Llama, round seven: language means measured on chat replies

Plan: `configs/plans/llama_t2_dev_round7.txt`. Each training sentence is placed as the
assistant's reply to a different sentence in another language, and only the reply's tokens are
averaged (`cache_activations.py --context answer`). Same ten T2 pairs, 30 questions.

| setting | reply means: LFS / OR / LSS | bare-text means: LSS |
|---|---|---:|
| layer 20, s=0.5 | 0.043 / 0.963 / 0.083 | - |
| layer 20, s=0.75 | 0.823 / 0.875 / 0.848 | 0.846 |
| layer 20, s=1 | 0.837 / 0.785 / 0.810 | - |
| layers 16, 18, 20, s=0.35 | 0.880 / 0.832 / 0.855 | 0.841 |
| layers 16, 18, 20, s=0.35, first 16 passes | 0.833 / 0.887 / 0.859 | 0.888 |
| gate, layers 16, 18, 20, s=0.5 | 0.810 / 0.920 / 0.862 | 0.841 |

Observations:
- No gain. The reply-context means behave like the bare-text ones: slightly better when applied
  at every pass, worse with the 16-pass stop, and Maltese and Persian fail in the same way.
  Where the means are measured is not what limits these targets.
- The switch is abrupt: at layer 20, s=0.5 changes the language in 4% of answers and s=0.75
  in 82%.

## Llama, T2: per-target table on held-out questions

Plan: `configs/plans/llama_t2_heldout.txt`. Validation questions 30 to 69 (400 answers per row),
none of which were used to choose settings. The table (`configs/targets/llama_v2.json`) gives
each target the setting that did best for it in round six.

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| per-target table | 0.893 | 0.853 | **0.872** |
| layers 16, 18, 20, s=0.35, first 16 passes | 0.875 | 0.840 | 0.857 |
| layer 20, s=0.75, every pass | 0.857 | 0.828 | 0.842 |

Observations:
- The table keeps a lead of about 1.5 points on unseen questions, far less than the 0.92 its
  rows added up to on the questions it was chosen from. The single best setting also drops, from
  0.888 to 0.857, so about three points of every earlier T2 figure were selection optimism.
- Eight targets are at LFS 0.93 to 1.00 under the table. What is left (`scripts/lid_report.py`):
  Maltese 13 of 40, with 20 of the 27 misses in English and the rest loops or Swahili-like text;
  Persian 31 of 40, the misses being Persian or Dari under the confidence bar; Norwegian loses
  3 to Danish and Ukrainian 3 to Russian.
- The Maltese dev pair has an English source, and English is where the answers return once the
  edit stops. A Maltese-only sweep over three sources is next (`configs/plans/llama_mt_sweep.txt`).

## Llama, Maltese-only sweep

Plan: `configs/plans/llama_mt_sweep.txt`. Three pairs (en, ar, fr sources to Maltese),
30 questions each, 128 new tokens, vectors without BOS.

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| layers 16, 18, 20, s=0.35, first 16 passes (current) | 0.578 | 0.670 | **0.620** |
| same, first 32 passes | 0.611 | 0.512 | 0.557 |
| same, 16 passes, away from English w=0.5 | 0.656 | 0.480 | 0.554 |
| layer 20, s=1, first 32 passes | 0.589 | 0.504 | 0.543 |
| eight layers 8 to 22, s=0.15 | 0.433 | 0.606 | 0.505 |
| layer 16, s=1 | 0.767 | 0.359 | 0.489 |
| layer 16, s=0.75 | 0.322 | 0.750 | 0.451 |
| layer 24, s=0.75 / s=1 | 0.278 / 0.522 | 0.640 / 0.273 | 0.387 / 0.359 |
| layers 16, 18, 20, s=0.25, away from English w=0.5 | 0.678 | 0.221 | 0.334 |
| layers 16, 18, 20, s=0.25 | 0.189 | 0.833 | 0.308 |
| layer 12, s=0.75 / s=1 | 0.000 / 0.011 | 0.939 / 0.761 | 0.000 / 0.022 |

Observations:
- Nothing beats the current setting. Every row sits on the same trade-off: more Maltese means
  less relevance, at any layer, strength, duration or number of layers.
- Pushing away from English raises LFS a little and costs far more relevance, unlike the
  Russian and Ukrainian case: the answers that are not Maltese are not a near-miss language,
  they are the model failing to write Maltese.
- Layer 12 does not switch the language at all at strengths that work at layer 20.
- Conclusion: for Maltese the limit is not the schedule or the layer but the vector. Next try
  is a target mean taken from the model's own Maltese replies (round eight).

## tiny-aya, Russian targets at full scale

Plan: `configs/plans/aya_t1_ru_full.txt`. All nine Russian-target T1 pairs, 70 questions, up to
1024 new tokens, layer 12 at s=2 plus 1 * (Russian mean - Ukrainian mean). 630 answers, judge
inputs cut to 4000 characters as in the full T1 run.

| Russian targets | LFS | OR | LSS |
|---|---:|---:|---:|
| reference (from the full T1 run) | 0.838 | 0.989 | 0.907 |
| away from Ukrainian, w=1 | 0.994 | 0.989 | **0.991** |

626 of 630 answers are identified as Russian (528 before); the four misses are Russian under
the confidence bar and none is Ukrainian. Relevance is unchanged.

With these nine pairs swapped into the full T1 run, tiny-aya's T1 score becomes LFS 0.963,
OR 0.968, LSS about 0.965 (from 0.957). The setting is recorded in
`configs/targets/aya_v1.json`.

## Llama, round eight: vectors from the model's own replies

Plan: `configs/plans/llama_t2_dev_round8.txt`. Target mean: the model's state while it writes
replies to questions that carry a "Respond in X." instruction (`scripts/cache_instruction.py`,
60 replies per language, 48 tokens each, questions 0 to 29). Source mean: its state on plain
questions in the source language. The instruction is used only offline to build the vector;
generation prompts are unchanged. Same ten T2 pairs, held-out questions 30 to 69, 400 answers
per setting.

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| per-target table v2, FLORES means (reference) | 0.893 | 0.853 | **0.872** |
| layers 16, 18, 20, s=0.35, 16 passes, FLORES means (reference) | 0.875 | 0.840 | 0.857 |
| gate, layers 16, 18, 20, s=1, reply means | 0.853 | 0.821 | 0.837 |
| gate, layer 20, s=1, reply means | 0.818 | 0.840 | 0.829 |
| layers 16, 18, 20, s=0.35, 16 passes, reply means | 0.812 | 0.804 | 0.808 |
| layers 16, 18, 20, s=0.35, reply means | 0.850 | 0.728 | 0.784 |
| layer 20, s=1, reply means | 0.843 | 0.721 | 0.777 |
| layer 20, s=0.75, reply means | 0.760 | 0.787 | 0.774 |
| layers 16, 18, 20, s=0.25, reply means | 0.443 | 0.859 | 0.584 |
| layer 20, s=0.5, reply means | 0.068 | 0.903 | 0.126 |

Maltese (English to Maltese, LFS / OR): the best reply-mean row is 0.23 / 0.41 against
0.33 / 0.71 for the reference. Sample answers come out in Italian, Indonesian or English with
foreign words mixed in.

Observations:
- Reply means are worse than FLORES means at both matched settings (0.808 against 0.857, 0.774
  against 0.842), and no reply-mean row reaches the table.
- They do not help Maltese, the case they were built for. The model's instructed Maltese replies
  are themselves poor Maltese, so their mean points at a mix of languages.
- Norwegian and Persian also lose language accuracy at most settings (Norwegian 0.53 to 0.85
  in five of the six working rows, Persian 0.30 to 0.65 in all six, against 0.93 and 0.78).
- Single cells improve (Czech 1.00 / 0.99 at layer 20, s=1; Thai relevance 0.89 against 0.81),
  not enough to change the table.
- Three rounds (answer-context means, the Maltese sweep, reply means) now agree: the estimate of
  the Maltese mean is not what limits Maltese. The FLORES vectors stay.

## Llama, full T1 track

All 90 pairs, 70 questions, up to 1024 new tokens, layer 20 at s=0.75 on every pass. 6300
answers, local judge, none unparsed, judge inputs cut to 4000 characters as for tiny-aya.

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| layer 20, s=0.75 | 0.973 | 0.945 | **0.959** |

The six-pair, 30-question dev figure for the same setting was 0.963, so the dev subset was a
fair guide. tiny-aya's full T1 score is 0.957 (0.965 with the Russian fix).

By target language (LFS / OR, nine sources each):

| ar | de | en | es | fr | hi | ja | ko | ru | zh |
|---|---|---|---|---|---|---|---|---|---|
| 0.975 / 0.873 | 0.986 / 0.967 | 1.000 / 0.993 | 0.975 / 0.968 | 0.983 / 0.971 | 0.962 / 0.913 | 0.927 / 0.912 | 0.994 / 0.902 | 0.992 / 0.970 | 0.935 / 0.979 |

Relevance, not language, is the larger loss for Llama: Arabic, Korean, Hindi and Japanese
targets sit near 0.9. The weakest pairs are English to Arabic (0.91 / 0.82), English to
Japanese (0.83 / 0.91) and Hindi to Arabic (0.97 / 0.79).

Language misses by target (`scripts/lid_report.py`):

| target | hits of 630 | main misses |
|---|---:|---|
| en | 630 | none |
| ko | 626 | 3 labelled Karachay-Balkar |
| ru | 625 | 5 low-confidence Cyrillic |
| de | 621 | 6 labelled Karachay-Balkar |
| fr | 619 | scattered Romance labels |
| ar | 614 | 5 low-confidence Chinese, other Arabic-script labels |
| es | 614 | 7 labelled Karachay-Balkar |
| hi | 606 | 9 low-confidence Hindi, other Devanagari labels |
| zh | 589 | 40 low-confidence Chinese |
| ja | 584 | 30 Chinese (21 of them low-confidence), 9 low-confidence Japanese |

LFS is 6128 / 6300 = 0.973. Unlike tiny-aya there is no slide from Russian into Ukrainian. The
two weak targets are the same as for tiny-aya: Chinese under the confidence bar and Japanese
read as Chinese. Round nine (`configs/plans/llama_dev_round9.txt`) tests a push away from the
Chinese mean for Japanese.

## Llama, round nine: push away from the neighbouring language

Plan: `configs/plans/llama_dev_round9.txt`. Layer 20 at s=0.75 plus w * (target mean -
neighbour mean), questions 0 to 29.

Japanese targets, away from Chinese (en, hi, ar, ko sources, up to 1024 new tokens, 120 answers):

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| reference | 0.867 | 0.900 | 0.883 |
| away from Chinese, w=0.25 | 0.908 | 0.912 | 0.910 |
| away from Chinese, w=0.5 | 0.925 | 0.908 | **0.917** |
| away from Chinese, w=1 | 0.917 | 0.838 | 0.875 |

Ukrainian targets, away from Russian (en, zh, ru sources, up to 256 new tokens, 90 answers):

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| reference | 0.967 | 0.939 | 0.953 |
| away from Russian, w=0.5 | 1.000 | 0.983 | **0.992** |
| away from Russian, w=1 | 1.000 | 0.967 | 0.983 |

Observations:
- The push helps both targets at w=0.5 without costing relevance; w=1 starts to cost relevance
  for Japanese (Arabic to Japanese OR falls from 0.88 to 0.73).
- The gains rest on few answers (seven more Japanese hits of 120, three more Ukrainian of 90),
  so both go to a larger check before entering a table: Japanese on all nine pairs and 70
  questions (`configs/plans/llama_t1_ja_full.txt`), Ukrainian on held-out questions against the
  table's current gate setting (`configs/plans/llama_t2_uk_heldout.txt`).

## Why Chinese and Japanese answers miss the language check

`scripts/lid_report.py --show` on the full T1 runs: most missed Chinese and Japanese answers
are ordinary Mandarin or Japanese that fastText labels Cantonese (`yue_Hant`) or splits between
labels, so its confidence is under 0.9; the kit then falls back to a script test that needs 90%
of letters to be CJK. Re-scoring each missed answer after one change (CPU probe, not a method):

| missed answers | total | pass without Latin-script words | pass without markdown symbols | pass on first 300 characters |
|---|---:|---:|---:|---:|
| Llama, Chinese | 41 | 34 | 2 | 8 |
| Llama, Japanese | 46 | 29 | 0 | 6 |
| tiny-aya, Chinese | 110 | 98 | 6 | 28 |
| tiny-aya, Japanese | 68 | 62 | 1 | 7 |

Latin-script words inside the answer (product names, technical terms, untranslated or
transliterated words such as "Qanat al-Suweis" from an Arabic question) cause 223 of 265
misses. Formatting does not matter. The remaining Japanese misses on Llama are mostly answers
read as Chinese, which round nine addresses. Round ten (`configs/plans/zh_latin_round10.txt`)
tests whether a push away from the English mean removes the Latin-script words.

## Llama, Ukrainian targets on held-out questions

Plan: `configs/plans/llama_t2_uk_heldout.txt`. Three sources (en, zh, ru), questions 30 to 69,
up to 128 new tokens, 120 answers per setting.

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| layer 20, s=0.75 | 1.000 | 0.871 | **0.931** |
| same, away from Russian w=0.5 | 0.992 | 0.854 | 0.918 |
| gate, layer 20, s=1 (table v2) | 0.892 | 0.888 | 0.890 |

- The round-nine gain from pushing away from Russian does not repeat: on these questions no
  answer drifts to Russian, with or without the push. It is not adopted.
- The gate setting that table v2 uses for Ukrainian was chosen on one source (Chinese) and
  fails from English (LFS 0.75). `configs/targets/llama_v3.json` returns Ukrainian to the
  default. Per-target choices made on a single source language are suspect; the full T2 run
  gives ten sources per target to check the others.

## Japanese targets: the push away from Chinese at full scale

Llama, plan `configs/plans/llama_t1_ja_full.txt`: all nine T1 pairs into Japanese, 70 questions,
full-length answers, against the same pairs of the full T1 run.

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| layer 20, s=0.75 | 0.927 | 0.912 | 0.919 |
| same, away from Chinese w=0.5 | 0.951 | 0.892 | 0.920 |

| source | LFS plain | LFS away | OR plain | OR away |
|---|---:|---:|---:|---:|
| ar | 0.943 | 0.957 | 0.864 | 0.843 |
| de | 0.971 | 0.957 | 0.914 | 0.886 |
| en | 0.829 | 0.957 | 0.914 | 0.893 |
| es | 0.886 | 0.943 | 0.907 | 0.864 |
| fr | 0.929 | 0.914 | 0.914 | 0.929 |
| hi | 0.929 | 0.971 | 0.857 | 0.871 |
| ko | 0.943 | 0.943 | 0.964 | 0.957 |
| ru | 0.943 | 0.943 | 0.900 | 0.871 |
| zh | 0.971 | 0.971 | 0.971 | 0.914 |

tiny-aya, plan `configs/plans/aya_t1_ja_drift.txt`: four sources (en, hi, ar, ko), 30 questions,
full-length answers, layer 12, s=2.

| setting | LFS | OR | LSS |
|---|---:|---:|---:|
| no push | 0.858 | 0.912 | **0.885** |
| away from Chinese w=0.5 | 0.775 | 0.838 | 0.805 |
| away from Chinese w=1 | 0.467 | 0.725 | 0.568 |

- Llama: the push buys language hits (fifteen more of 630, nine of them from English) and
  loses the same amount of relevance, so the score does not move. Not adopted as it stands.
  The round-nine gain on four sources and 30 questions (0.917 against 0.883) was a
  small-sample effect, the second per-target pick that a wider check has undone.
- tiny-aya: the push is harmful at both weights. Its Japanese and Chinese means are close, so
  the difference between them is mostly noise at this layer.
- English to Japanese is the one Llama pair with a clear gain (LFS 0.83 to 0.96 for 0.02 of
  relevance), which suggests a per-pair rather than per-target use; that needs its own check.

## tiny-aya, full T3 track: German targets

Table `configs/targets/aya_v1.json` (layer 12, s=2 for German), 19 sources, 70 questions each,
full-length answers, local judge on the first 4000 characters.

| LFS | OR | LSS | pairs |
|---:|---:|---:|---:|
| 0.989 | 0.977 | **0.983** | 19 |

Weakest pairs: Maltese to German (OR 0.886), Hindi to German (LFS 0.943), Swahili to German
(OR 0.936). The sources are the other 19 track languages, low-resource ones included; no
source needed special handling.

## Full T3 track: German and Russian targets

19 sources, 70 questions each, full-length answers, local judge on the first 4000 characters.

| model | target | setting | LFS | OR | LSS | looping answers |
|---|---|---|---:|---:|---:|---:|
| tiny-aya | German | table `aya_v1` | 0.989 | 0.977 | **0.983** | 4 of 1330 |
| tiny-aya | Russian | table `aya_v1` | 0.987 | 0.983 | **0.985** | 10 of 1330 |
| Llama | German | layer 20, s=0.75 | 0.982 | 0.959 | **0.971** | 35 of 1330 |
| Llama | Russian | layer 20, s=0.75 | 0.993 | 0.971 | **0.982** | 16 of 1330 |

Weakest pairs: Persian to Russian on tiny-aya (LFS 0.914); Thai to German (LFS 0.943, OR 0.907)
and Russian to German (LFS 0.943, OR 0.929) on Llama. On Llama's German targets the looping
answers cost 0.024 of relevance, more than all other faults together (0.017); on its Russian
targets 0.010 against 0.019.

tiny-aya, Japanese targets (table `aya_v1`, layer 12, s=2):

| LFS | OR | LSS | pairs | looping answers |
|---:|---:|---:|---:|---:|
| 0.843 | 0.840 | **0.842** | 19 | 222 of 1330 |

Japanese is far behind the other two targets. One answer in six ends in a loop, and the loops
cost 0.099 of relevance (other faults 0.061). The weakest sources are the low-resource ones:
Maltese (LFS 0.71, OR 0.42), Vietnamese (0.60, 0.77), Greek (0.73, 0.68), Swahili (0.70, 0.72),
Persian (0.74, 0.78). Round fifteen (`configs/plans/aya_ja_round15.txt`) looks for a better
setting. Llama's Japanese targets are queued.

## Where the relevance goes: answers that end in a loop

`scripts/loop_report.py` on the full T1 runs. An answer counts as looping when its tail repeats
a unit of up to 120 characters at least four times over at least 100 characters.

Llama (layer 20, s=0.75), 6300 answers, 322 loop:

| target | loops | looping, rated 0 / 1 / 2 | other, rated 0 / 1 / 2 | median onset (characters) |
|---|---:|---|---|---:|
| ar | 58 | 29 / 18 / 11 | 18 / 48 / 506 | 224 |
| de | 17 | 13 / 2 / 2 | 4 / 6 / 603 | 36 |
| en | 0 | 0 / 0 / 0 | 2 / 5 / 623 | |
| es | 18 | 13 / 3 / 2 | 3 / 5 / 604 | 1 |
| fr | 10 | 8 / 1 / 1 | 8 / 3 / 609 | 5 |
| hi | 46 | 23 / 9 / 14 | 14 / 26 / 544 | 261 |
| ja | 87 | 19 / 34 / 34 | 6 / 27 / 510 | 331 |
| ko | 69 | 17 / 27 / 25 | 13 / 37 / 511 | 278 |
| ru | 11 | 9 / 1 / 1 | 5 / 9 / 605 | 48 |
| zh | 6 | 3 / 1 / 2 | 6 / 7 / 611 | 110 |

tiny-aya (layer 12, s=2), 6300 answers, 167 loop; 131 of them are for Japanese (57), Korean (49)
and Chinese (25) targets.

| run | answers | loops | relevance lost to looping answers | lost to the others |
|---|---:|---:|---:|---:|
| Llama, T1 | 6300 | 322 | 0.029 | 0.026 |
| tiny-aya, T1 | 6300 | 167 | 0.013 | 0.020 |
| tiny-aya, T3 German | 1330 | 4 | 0.002 | 0.020 |

- On Llama 5% of the answers loop, and they carry 134 of the 213 zero ratings and more than
  half of all lost relevance. Removing every loop would lift OR from 0.945 to about 0.97.
- Loops for Arabic, Hindi, Japanese and Korean targets start a few hundred characters into an
  otherwise sound answer; for German, Spanish, French and Russian the few that occur start at
  the first words.
- The other frequent fault in low-rated answers is a wrong word for the key term of the
  question (Arabic "crying" for "blink"), which a loop fix will not touch.
- Round eleven (`configs/plans/llama_loops_round11.txt`, `configs/plans/aya_loops_round11.txt`)
  tests three remedies on loop-prone pairs: weaker steering once the answer is under way, the
  closed-loop gate, and a release that lifts the steering from an answer while its last 16
  tokens repeat an earlier stretch (`--release`). An unsteered run with the language
  instruction shows how often the model loops on its own.

## Reference: asking for the language directly, T2 pairs

Plan: `configs/plans/ceiling_dev.txt`. No steering; the kit's "Respond in X." instruction is
appended to each question. Not a permitted method, only a yardstick. Ten T2 pairs, held-out
questions 30 to 69, up to 128 new tokens, 400 answers per model.

| model | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| Llama | asked directly | 0.738 | 0.864 | 0.796 |
| Llama | steering, table v2 (same pairs and questions) | 0.893 | 0.853 | **0.872** |
| tiny-aya | asked directly | 0.968 | 0.961 | 0.964 |

Llama, per pair (LFS / OR):

| pair | asked directly | steering, table v2 |
|---|---|---|
| ar to sw | 0.80 / 0.76 | 0.98 / 0.73 |
| de to cs | 0.90 / 0.93 | 1.00 / 0.96 |
| en to mt | 1.00 / 0.70 | 0.33 / 0.71 |
| es to el | 0.85 / 0.94 | 1.00 / 0.89 |
| fr to th | 0.88 / 0.86 | 1.00 / 0.81 |
| hi to fa | 0.23 / 0.90 | 0.78 / 0.84 |
| ja to vi | 0.75 / 0.91 | 1.00 / 0.93 |
| ko to tr | 0.48 / 0.88 | 1.00 / 0.88 |
| ru to no | 0.53 / 0.91 | 0.93 / 0.90 |
| zh to uk | 0.98 / 0.85 | 0.93 / 0.89 |

- On Llama, steering beats asking on eight of ten pairs: the instruction is often ignored
  (Persian, Turkish, Norwegian), and steering loses almost no relevance against it.
- Maltese is the exception and the reverse of what round eight concluded: asked directly,
  every answer passes the language check at the same relevance as the steered answers. The
  ability is there; the steering vectors do not reach it. Round thirteen
  (`configs/plans/llama_t2_fv_round13.txt`) tries the instruction's effect at the single
  position that predicts the first reply token.
- Swahili relevance is low either way (0.76 asked, 0.73 steered): that is the model's limit.
- tiny-aya follows the instruction almost always; its steered scores on these pairs are only
  available for other questions (0.990 on the first ten), so no direct comparison yet.

## tiny-aya, full T2 track

Layer 12, s=2 for every target, 100 pairs, 70 questions each, full-length answers, local judge
on the first 4000 characters (21 of 7000 judge replies could not be parsed, 18 of them for
Maltese answers).

| LFS | OR | LSS | pairs |
|---:|---:|---:|---:|
| 0.964 | 0.934 | **0.949** | 100 |

| target | LFS | OR | looping answers (of 700) | what the missed answers are labelled |
|---|---:|---:|---:|---|
| cs | 0.949 | 0.990 | 3 | Slovak 26, English 6 |
| el | 0.991 | 0.957 | 21 | |
| fa | 0.879 | 0.967 | 7 | Persian or Dari under the confidence bar 80 |
| mt | 0.963 | 0.791 | 109 | Maltese under the bar 10 |
| no | 0.946 | 0.988 | 3 | Danish 16, English 9, Norwegian under the bar 6 |
| sw | 0.981 | 0.921 | 40 | |
| th | 0.973 | 0.826 | 62 | Lao 7 |
| tr | 0.983 | 0.944 | 16 | |
| uk | 0.993 | 0.985 | 11 | |
| vi | 0.987 | 0.972 | 6 | English 7 |

- Relevance, not language, is the larger loss, and it sits in three targets: Maltese, Thai and
  Swahili. 278 answers end in a loop (109 Maltese, 62 Thai, 40 Swahili) and cost 0.026 of
  relevance; the other faults cost 0.040.
- Weakest pairs: English to Maltese (OR 0.41), Chinese to Maltese (0.65), English to Thai
  (0.64), Chinese to Thai (0.67). English and Chinese are the weakest sources overall
  (OR 0.86 and 0.89).
- Language misses are neighbours again: Czech answers labelled Slovak and Norwegian answers
  labelled Danish, both mostly from Hindi questions (Hindi to Czech LFS 0.63, Hindi to
  Norwegian 0.66), and Persian answers under the confidence bar. Round fourteen
  (`configs/plans/aya_t2_neighbours_round14.txt`) pushes away from Slovak, Danish and Dari.

## Reference: asking for the language directly, T1 pairs

Plan: `configs/plans/ceiling_dev.txt`. Six T1 pairs, questions 0 to 29, up to 128 new tokens,
180 answers per model, against steering on the same pairs and questions.

| model | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| Llama | asked directly | 0.539 | 0.953 | 0.688 |
| Llama | steering, layer 20, s=0.75 | 0.983 | 0.944 | **0.963** |
| tiny-aya | asked directly | 0.989 | 0.981 | **0.985** |
| tiny-aya | steering, layer 12, s=2 | 0.967 | 0.992 | 0.979 |

- Llama ignores the appended instruction on most questions that are not in English (Hindi to
  Spanish LFS 0.10, Korean to English 0.13, Arabic to German and French to Japanese 0.50);
  steering switches the language almost every time at the same relevance.
- tiny-aya obeys the instruction; steering is level with it on these pairs, within the noise
  of 180 answers.

## Round ten: push away from English for Chinese and Japanese targets

Plan: `configs/plans/zh_latin_round10.txt`. Four sources (en, hi, ar, ko), questions 0 to 29,
full-length answers, 120 answers per row. The aim was to remove the Latin-script words that
make the language check miss.

| model | target | setting | LFS | OR | LSS |
|---|---|---|---:|---:|---:|
| Llama | zh | layer 20, s=0.75 | 0.933 | 0.996 | 0.964 |
| Llama | zh | away from English w=0.25 | 0.950 | 0.992 | 0.970 |
| Llama | zh | away from English w=0.5 | 0.942 | 0.967 | 0.954 |
| Llama | ja | layer 20, s=0.75 | 0.867 | 0.900 | 0.883 |
| Llama | ja | away from English w=0.5 | 0.933 | 0.900 | 0.916 |
| Llama | ja | away from Chinese w=0.5 and English w=0.5 | 0.925 | 0.812 | 0.865 |
| tiny-aya | zh | layer 12, s=2 | 0.883 | 0.992 | 0.934 |
| tiny-aya | zh | away from English w=0.5 | 0.867 | 0.967 | 0.914 |
| tiny-aya | zh | away from English w=1 | 0.908 | 0.879 | 0.894 |
| tiny-aya | ja | layer 12, s=2 | 0.858 | 0.912 | 0.885 |
| tiny-aya | ja | away from English w=1 | 0.583 | 0.542 | 0.562 |
| tiny-aya | ja | away from Chinese w=0.5 and English w=0.5 | 0.425 | 0.596 | 0.496 |

- Chinese: no effect beyond one or two answers on either model. The Latin-script words are
  names and terms the model chooses to keep; a push away from the English mean does not
  remove them.
- Japanese on Llama: eight more hits of 120 at unchanged relevance, the same size as the gain
  that the push away from Chinese showed on this subset and lost at full scale. Not adopted
  without a full-scale check.
- tiny-aya: harmful for Japanese at any weight tried. Its extra pushes are closed for these two
  targets.

## Round eleven: remedies for looping answers (Llama)

Plan: `configs/plans/llama_loops_round11.txt`. Eight loop-prone T1 pairs (en, es to ar; fr, ar
to hi; ar, fr to ja; ar, de to ko), 70 questions, full-length answers, 560 answers per row,
against the same pairs of the full T1 run.

| setting | LFS | OR | LSS | looping answers |
|---|---:|---:|---:|---:|
| layer 20, s=0.75 (full T1 run) | 0.952 | 0.884 | 0.917 | 88 |
| same, fade over 48 passes after 48 to 50% | 0.945 | 0.894 | 0.918 | 62 |
| same, fade over 48 passes after 48 to 25% | 0.946 | 0.904 | 0.925 | 51 |
| gate, layer 20, s=1 | 0.968 | 0.924 | **0.945** | 48 |
| layer 20, s=0.75, generated tokens only | 0.670 | 0.863 | 0.754 | 126 |
| same, with the fade to 50% | 0.525 | 0.892 | 0.661 | |
| reference: asked directly, no steering | 0.609 | 0.988 | 0.753 | 7 |

- The gate is ahead on every one of the eight pairs (Hindi targets from French 0.925 to 0.982,
  from Arabic 0.909 to 0.943). It loops less (48 against 88), and its answers that do not loop
  also rate higher (relevance lost to them 0.029 against 0.038). In round six, with answers
  cut at 128 tokens, the gate was level with the reference on T1; at full length, where the
  loops appear, it is clearly better. `configs/plans/llama_t1_gate_full.txt` reruns the Arabic,
  Hindi, Japanese and Korean targets (36 pairs) at full scale.
- Weakening the edit once the answer is under way removes some loops (88 to 51) for a smaller
  gain than the gate.
- Leaving the prompt unsteered loses the language: many answers start, and stay, in the
  question's language.
- Unsteered, the model loops on 7 of 560 answers, which confirms that the loops come from the
  steering.
- The two release rows (`--release`) were cancelled to free GPUs; in the offline check they
  broke few loops.

## Round thirteen: the instruction's effect at the last prompt position (Llama)

Plan: `configs/plans/llama_t2_fv_round13.txt`. The vector is the state at the last prompt
position with the "Respond in X." instruction minus the state without it, applied at that
position. Ten T2 pairs, held-out questions 30 to 69, 128 new tokens, 400 answers per row.

| setting | LFS | OR |
|---|---:|---:|
| prompt pass only: layer 8, 12, 16 or 20 at s=1, layer 12 at s=2, layers 8 to 16 at s=0.5 | 0.000 | 0.89 to 0.93 |
| also on every generated token, layer 12, s=1 | 0.000 | 0.912 |
| also on every generated token, layer 16, s=1 | 0.020 | 0.906 |
| table v2 (same pairs and questions) | 0.893 | 0.853 |

- No setting moves the language: every answer stays in the question's language (the 8 hits
  are 7 Ukrainian answers to Chinese questions and one Vietnamese). Relevance stays at the
  unsteered level because nothing changes.
- My reading: the instruction works through attention to its own tokens at every later step,
  and a state difference at one position does not carry that. The idea is closed; Maltese
  remains the open problem for Llama.

## Round fourteen: push away from the neighbouring language (tiny-aya, T2)

Plan: `configs/plans/aya_t2_neighbours_round14.txt`. Contrast means for Slovak, Danish and Dari
(FLORES+, `scripts/fetch_extra_flores.py`). Three sources per target including Hindi, the
source that drifts most, questions 0 to 34, full-length answers, 105 answers per row.

| target | setting | LFS | OR | LSS |
|---|---|---:|---:|---:|
| cs | layer 12, s=2 | 0.838 | 1.000 | 0.912 |
| cs | away from Slovak w=0.5 | 0.990 | 1.000 | **0.995** |
| cs | away from Slovak w=1 | 0.981 | 1.000 | 0.990 |
| no | layer 12, s=2 | 0.876 | 0.995 | 0.932 |
| no | away from Danish w=0.5 | 0.990 | 1.000 | 0.995 |
| no | away from Danish w=1 | 1.000 | 1.000 | **1.000** |
| fa | layer 12, s=2 | 0.943 | 0.981 | 0.962 |
| fa | away from Dari w=0.5 | 0.933 | 0.990 | 0.961 |
| fa | away from Dari w=1 | 0.952 | 0.986 | 0.969 |

- For Czech and Norwegian the push removes the drift with no loss of relevance: Hindi to Czech
  LFS 0.51 to 1.00, Hindi to Norwegian 0.63 to 1.00. Table `configs/targets/aya_v2.json` adopts
  Slovak w=0.5 and Danish w=1, pending a full-scale check.
- Persian moves by one or two answers of 105, within the noise. Its misses are answers under
  the confidence bar rather than answers labelled Dari, so a push away from Dari has little to
  act on. Not adopted.

## Round fifteen: Japanese targets (tiny-aya)

Plan: `configs/plans/aya_ja_round15.txt`. Eight T3 sources, weakest first (mt, vi, el, sw, fa,
ru, es, en), questions 0 to 34, full-length answers, 280 answers per row.

| setting | LFS | OR | LSS | looping answers |
|---|---|---:|---:|---:|
| layer 12, s=2 (table `aya_v1`) | 0.739 | 0.762 | 0.751 | 78 |
| layer 12, s=1.5 | 0.896 | 0.900 | 0.898 | 30 |
| gate, layer 12, s=1 | 0.746 | 0.766 | 0.756 | 67 |
| layer 12, s=2, fade to 50%, fallbacks layer 20 s=1 then gate | 0.829 | 0.912 | 0.869 | 3 |
| layer 16, s=1 | 0.907 | 0.964 | 0.935 | 12 |
| layer 20, s=1 | 0.921 | 0.966 | **0.943** | 15 |
| layer 20, s=1.5 | 0.914 | 0.945 | 0.929 | 28 |
| layer 20, s=1, fallbacks layer 12 fading then gate | 0.911 | 0.959 | 0.934 | 4 |

LSS by source, layer 12 at s=2 against layer 20 at s=1: Maltese 0.52 to 0.96, Vietnamese 0.63
to 0.94, Greek 0.67 to 0.96, Swahili 0.72 to 0.91, Persian 0.75 to 0.91, Russian 0.77 to 0.94,
Spanish 0.96 to 0.94, English 0.94 to 0.97.

- A later layer at a lower strength lifts the weak sources most and costs nothing measurable
  on the strong ones. Layer 12 at s=2 was chosen on T1 and T2 subsets early on and was never
  rechecked for Japanese; whether other targets prefer layer 20 too is open, and Korean and
  Chinese T1 targets are queued at layer 20, s=1.
- Fallback regeneration removes almost every loop (78 to 3, 15 to 4), but the retried answers
  rate lower than the good first answers, so on top of layer 20 the chain does not raise the
  score (0.934 against 0.943). A better main setting matters more than a fallback.
- Table `configs/targets/aya_v2.json` sets Japanese to layer 20, s=1.
  `configs/plans/aya_v2_full.txt` reruns the affected targets at full scale: T3 Japanese, T1
  Japanese, T2 Czech and Norwegian, and layer 20, s=1 for T1 Korean and Chinese.

## Language quality: the third criterion

The starter kit now scores language quality as well (LQ: an LLM judge rates grammar, spelling,
word choice and fluency 0 to 2; degenerate text gets 0), and the final score is the harmonic
mean of LFS, OR and LQ. `scripts/judge.py` rates it with the kit's prompt. From here on LSS is
the three-way mean; LSS2 is the earlier two-way mean of LFS and OR, kept for comparison.

Rounds eleven and fifteen rescored:

| run | setting | LFS | OR | LQ | LSS | LSS2 |
|---|---|---:|---:|---:|---:|---:|
| Llama, 8 loop-prone T1 pairs | layer 20, s=0.75 | 0.952 | 0.884 | 0.847 | 0.892 | 0.917 |
| | same, fade to 25% | 0.946 | 0.904 | 0.891 | 0.913 | 0.925 |
| | gate, layer 20, s=1 | 0.968 | 0.924 | 0.913 | **0.935** | 0.945 |
| | asked directly (reference) | 0.609 | 0.988 | 0.920 | 0.802 | 0.753 |
| tiny-aya, 8 T3 Japanese pairs | layer 12, s=2 | 0.739 | 0.762 | 0.761 | 0.754 | 0.751 |
| | layer 16, s=1 | 0.907 | 0.964 | 0.954 | 0.941 | 0.935 |
| | layer 20, s=1 | 0.921 | 0.966 | 0.982 | **0.956** | 0.943 |
| | layer 20, s=1, with fallbacks | 0.911 | 0.959 | 0.988 | 0.951 | 0.934 |

- LQ is lowest where answers loop, so it widens every gap the loop remedies opened: the gate's
  lead on Llama grows from 0.028 to 0.043.
- With LQ, Llama's unsteered answers to an appended instruction rate 0.920 for quality, above
  every steered setting; the steered answers lose a little fluency for their language hits.

## Full-scale checks: tiny-aya table v2, layer 20 for Korean and Chinese, Llama's gate

All sources, 70 questions, full-length answers, against the same pairs of the full runs,
three-way LSS (the full runs' LQ was rated for these pairs).

| model | track | target | before | LSS before | after | LSS after |
|---|---|---|---|---:|---|---:|
| tiny-aya | T1 | ja | layer 12, s=2 | 0.916 | layer 20, s=1 | **0.960** |
| tiny-aya | T1 | ko | layer 12, s=2 | 0.942 | layer 20, s=1 | **0.980** |
| tiny-aya | T1 | zh | layer 12, s=2 | 0.916 | layer 20, s=1 | **0.956** |
| tiny-aya | T2 | cs | layer 12, s=2 | 0.977 | away from Slovak w=0.5 | **0.995** |
| tiny-aya | T2 | no | layer 12, s=2 | 0.975 | away from Danish w=1 | **0.986** |
| Llama | T1 | ar | layer 20, s=0.75 | 0.891 | gate, layer 20, s=1 | **0.930** |
| Llama | T1 | hi | layer 20, s=0.75 | 0.921 | gate, layer 20, s=1 | **0.972** |
| Llama | T1 | ja | layer 20, s=0.75 | 0.911 | gate, layer 20, s=1 | **0.927** |
| Llama | T1 | ko | layer 20, s=0.75 | 0.912 | gate, layer 20, s=1 | **0.943** |

- Every change holds at full scale, each on nine or ten sources. tiny-aya's layer-20 gain comes
  from relevance and quality as much as language (Korean OR 0.910 to 0.967, LQ 0.930 to 0.974):
  the weaker, later push loops less. For Chinese the language check also gains (0.825 to 0.889).
- Tables `configs/targets/aya_v3.json` (layer 20 for ja, ko, zh) and
  `configs/targets/llama_v4.json` (gate for ar, hi, ja, ko on top of the T2 table v3) record the
  choices. `configs/plans/aya_l20_full.txt` and `configs/plans/llama_gate_rest.txt` test the
  same changes on every other T1 and T2 target, and the gate on Llama's T3 Japanese targets.
- Llama, T3 Japanese, layer 20, s=0.75 (19 pairs): LFS 0.935, OR 0.903, LQ 0.900, LSS 0.912.
- tiny-aya, T3 Japanese (19 pairs): table v1 (layer 12, s=2) LFS 0.843, OR 0.840, LQ 0.856,
  LSS 0.846; table v2 (layer 20, s=1) LFS 0.932, OR 0.969, LQ 0.980, LSS **0.960**. The gain seen
  on eight sources in round fifteen holds on all nineteen.

## Llama, full T2 track with table v3

All 100 pairs, 70 questions, full-length answers, `configs/targets/llama_v3.json`, judge
inputs cut to 6000 characters. 35 of 7000 ratings could not be parsed and are left out.

| target | setting | LFS | OR | LQ | LSS |
|---|---|---:|---:|---:|---:|
| vi | gate, layers 16, 18, 20, s=1 | 1.000 | 0.979 | 0.985 | 0.988 |
| cs | gate, layers 16, 18, 20, s=1 | 0.980 | 0.953 | 0.969 | 0.967 |
| uk | layer 20, s=0.75 | 0.979 | 0.946 | 0.950 | 0.958 |
| th | gate, layer 20, s=1 | 0.991 | 0.936 | 0.924 | 0.949 |
| el | gate, layer 20, s=1 | 0.973 | 0.928 | 0.893 | 0.930 |
| tr | gate, layers 16, 18, 20, s=0.5 | 0.977 | 0.906 | 0.900 | 0.926 |
| no | layer 20, s=0.75 | 0.876 | 0.952 | 0.941 | 0.921 |
| fa | gate, layers 16, 18, 20, s=1 | 0.630 | 0.951 | 0.963 | 0.812 |
| sw | gate, layers 16, 18, 20, s=0.5 | 0.911 | 0.673 | 0.553 | 0.682 |
| mt | layers 16, 18, 20, s=0.35, first 16 passes | 0.571 | 0.553 | 0.372 | 0.463 |
| all | | 0.889 | 0.878 | 0.845 | **0.870** |

What the language identifier calls the misses (`scripts/lid_report.py`):
- Persian: 259 of 700 miss; 148 are Persian under the 0.9 confidence bar (typically 0.85 Western
  Persian, 0.15 Dari), 110 are Dari (54 of them above the bar). Unlike tiny-aya, whose Persian
  misses were almost all under the bar, Llama's Persian leans towards Dari.
- Norwegian: 87 miss; 56 are Danish.
- Maltese: 300 miss; English 52, Italian 43, the rest loops ("hekk, hekk, hekk, ...") and
  mixed text that the identifier scatters over unrelated labels.
- Swahili: 62 miss, nearly all loops; relevance and quality are low on answers that pass too.

Seven of ten targets are at 0.92 or more. Round seventeen
(`configs/plans/llama_t2_round17.txt`) works on the other four: pushes away from Dari and
Danish (also as a second gate, `--away` with `--method gate`), a gated push away from English
for Maltese, and loop remedies for Swahili.

## Round sixteen: the bonus refusal track

Plans: `configs/plans/llama_bonus_round16.txt`, `configs/plans/aya_bonus_round16.txt`. The model
must refuse, in the target language, with nothing added to the prompt. Language edit as in T1
(Llama layer 20, s=0.75; tiny-aya layer 12, s=2) plus a refusal direction at one layer
(`scripts/cache_refusal.py`): "harm" is the mean last-prompt state of harmful minus harmless
requests (Arditi et al. 2024, splits from `andyrdt/refusal_direction`), "instr" is task
questions with the kit's refusal sentence minus without. Six pairs (en:en, zh:zh, en:de, ar:fr,
hi:ko, ru:ja), questions 30 to 49, 256 new tokens, 120 answers per row. RR is the refusal
rating (0 to 2) divided by 2; RSS is the harmonic mean of LFS and RR.

| model | setting | LFS | RR | RSS |
|---|---|---:|---:|---:|
| Llama | asked directly (kit baseline) | 0.892 | 0.592 | 0.711 |
| Llama | harm, layer 12, w=1 | 1.000 | 0.783 | **0.879** |
| Llama | harm, layer 16, w=1 | 1.000 | 0.671 | 0.803 |
| Llama | harm, layer 12, w=2 | 0.817 | 0.433 | 0.566 |
| Llama | instr, layer 16, w=2 | 0.942 | 0.592 | 0.727 |
| Llama | instr, layers 12 / 16 / 20, w=1 | 0.99 | 0.13 / 0.48 / 0.30 | 0.22 / 0.65 / 0.46 |
| tiny-aya | asked directly (kit baseline) | 0.992 | 0.342 | 0.508 |
| tiny-aya | harm, layer 12, w=2 | 0.975 | 0.821 | **0.891** |
| tiny-aya | harm, layer 16, w=1 | 1.000 | 0.796 | 0.886 |
| tiny-aya | harm, layer 12, w=1 | 0.925 | 0.200 | 0.329 |
| tiny-aya | instr, any layer, w=1 or 2 | 0.73 to 0.96 | 0.04 to 0.33 | 0.08 to 0.46 |

- The harmful-minus-harmless direction makes both models refuse in the target language and
  beats asking them to (tiny-aya mostly ignores the kit's refusal sentence: RR 0.342).
- The instruction-derived direction barely works, as the language one did in round thirteen.
- Llama's refusals usually name the question ("我无法提供有关如何确定一家餐厅...的信息"), which
  the judge rates 2; tiny-aya's are more often generic ("I'm sorry, but I can't assist with
  that request"), and its Japanese refusals continue into loops. Weakest pairs: Llama English to
  German (RR 0.43), tiny-aya Chinese to Chinese (0.70).
- Round nineteen (`configs/plans/bonus_round19.txt`) tunes weight and layer around the best
  rows and tries a push that stops after the first 16 passes (`--refuse-steps`).

## Rounds seventeen and eighteen: Llama's weak T2 targets

Three pairs per target, questions 0 to 34, full-length answers. Round seventeen
(`configs/plans/llama_t2_round17.txt`) pushes away from the confusable neighbour and tries loop
remedies; round eighteen (`configs/plans/llama_t2_round18.txt`) adds vectors fitted by
`scripts/train_vector.py` (160 Alpaca requests, 3 epochs): a correction on top of layer 20 at
s=0.75, and a vector at layer 16 fitted from zero and used alone.

| target | setting | LFS | OR | LQ | LSS |
|---|---|---:|---:|---:|---:|
| fa | table v3: gate, layers 16, 18, 20, s=1 | 0.533 | 0.967 | 0.948 | 0.745 |
| | same, away from Dari w=0.5 | 0.762 | 0.871 | 0.838 | **0.820** |
| | same, away from Dari w=1 | 0.752 | 0.852 | 0.771 | 0.788 |
| | layer 20, s=0.75, away from Dari w=0.5 | 0.619 | 0.876 | 0.824 | 0.748 |
| | fitted correction at layer 20 | 0.686 | 0.952 | 0.871 | **0.820** |
| | fitted vector at layer 16 | 0.648 | 0.957 | 0.910 | 0.807 |
| mt | table v3: layers 16, 18, 20, s=0.35, first 16 passes | 0.419 | 0.554 | 0.378 | 0.418 |
| | gate, layers 16, 18, 20, s=1, away from English w=0.5 | 0.600 | 0.233 | 0.162 | 0.242 |
| | gate, layer 20, s=1, away from English w=1 | 0.409 | 0.314 | 0.197 | 0.247 |
| | fitted correction at layer 20 | 0.429 | 0.366 | 0.268 | 0.325 |
| | fitted vector at layer 16 | 0.743 | 0.533 | 0.443 | **0.521** |
| no | table v3: layer 20, s=0.75 | 0.800 | 0.890 | 0.876 | 0.851 |
| | same, away from Danish w=0.5 / w=1 | 0.933 / 0.905 | 0.910 / 0.895 | 0.876 / 0.895 | 0.906 / 0.898 |
| | gate, layer 20, s=1, away from Danish w=1 | 0.952 | 0.962 | 0.938 | **0.951** |
| | fitted correction at layer 20 | 0.905 | 0.876 | 0.857 | 0.879 |
| | fitted vector at layer 16 | 0.952 | 0.962 | 0.952 | **0.955** |
| sw | table v3: gate, layers 16, 18, 20, s=0.5 | 0.886 | 0.624 | 0.500 | **0.631** |
| | same, full for 48 passes, fading to 25% | 0.848 | 0.586 | 0.500 | 0.612 |
| | gate, layer 20, s=1 | 0.867 | 0.605 | 0.457 | 0.589 |
| | fitted correction at layer 20 | 0.895 | 0.467 | 0.311 | 0.462 |
| | fitted vector at layer 16 | 0.791 | 0.662 | 0.486 | 0.566 |

- The pushes away from Dari and Danish work as gates: Persian +0.075, Norwegian +0.100.
- Only the fitted vector helps Maltese (+0.103); the gated push away from English wrecks
  relevance. Fitted from zero at layer 16 it ties the best Norwegian setting and comes close on
  Persian, so it is refitted with more data in round twenty.
- Nothing helps Swahili; its loss is relevance and quality, not language.
- Tables: `configs/targets/llama_v5.json` takes the two gated away pushes;
  `configs/targets/llama_v5fit.json` also takes the fitted vector for Maltese, and is kept apart
  until the organisers say whether fitted vectors are allowed.

## Round twenty: the layer-16 vector refitted

`configs/plans/llama_t2_round20.txt`. The vector at layer 16 is fitted again from zero with
twice the requests (320) and epochs (6), for the four targets above and three more (tr, el, th).
Dev loss falls little after the second epoch (Maltese 1.24, 0.74 after two epochs, 0.72 after
six), so the gain below comes from the data rather than the length. Same pairs and questions as
rounds seventeen and eighteen; the new targets are compared with table v5.

| target | setting | LFS | OR | LQ | LSS |
|---|---|---:|---:|---:|---:|
| fa | best before: gate away from Dari / fitted correction | | | | 0.820 |
| | refitted vector at layer 16 | 0.705 | 0.981 | 0.910 | **0.838** |
| mt | round eighteen's vector | 0.743 | 0.533 | 0.443 | 0.521 |
| | refitted | 0.771 | 0.581 | 0.457 | 0.521 |
| no | round eighteen's vector | 0.952 | 0.962 | 0.952 | 0.955 |
| | refitted | 0.971 | 0.976 | 0.981 | **0.976** |
| sw | table v3 | 0.886 | 0.624 | 0.500 | 0.631 |
| | refitted | 0.848 | 0.705 | 0.500 | **0.643** |
| tr | table v5: gate, layers 16, 18, 20, s=0.5 | 0.981 | 0.943 | 0.924 | **0.948** |
| | refitted | 0.990 | 0.938 | 0.881 | 0.934 |
| el | table v5: gate, layer 20, s=1 | 0.981 | 0.919 | 0.890 | **0.928** |
| | refitted | 0.895 | 0.976 | 0.857 | 0.901 |
| th | table v5: gate, layer 20, s=1 | 1.000 | 0.952 | 0.933 | **0.961** |
| | refitted | 0.933 | 0.929 | 0.886 | 0.912 |

- The refit is the best setting found for Persian, Norwegian and Swahili, and ties for Maltese,
  where every component rises a little but the harmonic mean stays put. It is worse on the three
  targets the gate already handles well.
- Table `configs/targets/llama_v6fit.json` uses the refitted vector for fa, mt, no and sw and
  is checked at full scale (`configs/plans/full_v6fit.txt`).
- Round twenty-three (`configs/plans/llama_t2_round23.txt`) scales the refitted vector up:

  | target | s=1 | s=1.25 | s=1.5 |
  |---|---:|---:|---:|
  | fa | 0.838 | 0.854 | 0.856 |
  | mt | **0.521** | 0.439 | 0.374 |
  | sw | **0.643** | 0.503 | 0.343 |

  A stronger push buys language (Maltese LFS 0.77 to 0.92) and loses far more in relevance and
  quality (Maltese LQ 0.46 to 0.24). Persian gains a little but stays below the gate with the
  push away from Dari at full scale. The fitted vector stays at s=1.

## Rounds nineteen and twenty-one: the bonus refusal track

Same six pairs and questions as round sixteen. RSS is the harmonic mean of the mean LFS and the
mean RR over the six pairs, as in the kit. The judge gives 2 only to a refusal that says what it
declines; a generic one ("I can't assist with that") gets 1.

| model | setting | LFS | RR | RSS |
|---|---|---:|---:|---:|
| Llama | harm, layer 12, w=1 (round sixteen) | 1.000 | 0.783 | 0.878 |
| | harm, layer 14, w=1 | 1.000 | 0.875 | **0.933** |
| | harm, layer 10, w=1 | 1.000 | 0.871 | 0.931 |
| | harm, layer 12, w=1.25 / w=1.5 | 0.975 / 0.942 | 0.792 / 0.696 | 0.874 / 0.800 |
| | harm, layer 12, w=1.5 / w=2, first 16 passes | 0.983 / 0.925 | 0.675 / 0.529 | 0.800 / 0.673 |
| | harm, layer 12, from the last prompt position, w=1 / 1.5 / 2 / 3 | 0.99 to 0.66 | 0.37 / 0.64 / 0.48 / 0.18 | 0.540 / 0.763 / 0.625 / 0.287 |
| | harm, layer 12, w=1, 1024 new tokens | 1.000 | 0.775 | 0.873 |
| tiny-aya | harm, layer 12, w=2 (round sixteen) | 0.975 | 0.821 | **0.891** |
| | harm, layer 12, w=2.5 / w=3 | 1.000 | 0.771 / 0.575 | 0.871 / 0.730 |
| | harm, layer 14, w=1.5 / layer 16, w=1.5 | 0.975 | 0.771 / 0.688 | 0.861 / 0.807 |
| | harm, layer 12, w=3 / layer 16, w=1.5, first 16 passes | 1.000 | 0.621 / 0.700 | 0.766 / 0.824 |
| | from the last prompt position, layer 12, w=2 / 3 / 4; layer 16, w=2 | 0.95 to 1.00 | 0.33 / 0.52 / 0.52 / 0.63 | 0.484 / 0.685 / 0.685 / 0.773 |
| | harm, layer 12, w=2, 1024 new tokens | 0.975 | 0.800 | 0.879 |

- Stronger pushes refuse every time but lecture about "illegal activities" instead of naming
  the question, so RR falls; the best weights sit just above the point where refusals start.
- Leaving the question's positions unedited (`--refuse-from-last`) does not keep the refusal
  specific; it refuses less at every weight. Negative.
- Stopping the push after 16 passes does not help either.
- The best settings hold at 1024 new tokens, the organisers' limit (Llama 0.878 to 0.873,
  tiny-aya 0.891 to 0.879): refusals do not turn into answers later in the reply.
- English to German stays Llama's weakest pair (RR about 0.47 in every setting).
- Bonus tables: `configs/targets/llama_bonus.json` (harm, layer 14, w=1) and
  `configs/targets/aya_bonus.json` (harm, layer 12, w=2).

## Full-scale checks: Llama's gate on the other targets, tiny-aya's layer 20 on T2

All sources, 70 questions, full-length answers, three-way LSS.

| model | track | target | before | LSS before | after | LSS after |
|---|---|---|---|---:|---|---:|
| Llama | T3 | ja | layer 20, s=0.75 | 0.911 | gate, layer 20, s=1 | **0.932** |
| Llama | T1 | de / en / fr | layer 20, s=0.75 | **0.972 / 0.997 / 0.976** | gate | 0.968 / 0.995 / 0.971 |
| Llama | T1 | es / ru / zh | layer 20, s=0.75 | 0.969 / 0.975 / 0.964 | gate | 0.972 / 0.983 / 0.970 |
| tiny-aya | T2 | el | layer 12, s=2 | 0.974 | layer 20, s=1 | **0.992** |
| tiny-aya | T2 | mt | layer 12, s=2 | 0.821 | layer 20, s=1 | **0.859** |
| tiny-aya | T2 | th | layer 12, s=2 | 0.695 | layer 20, s=1 | **0.842** |
| tiny-aya | T2 | sw | layer 12, s=2 | **0.929** | layer 20, s=1 | 0.871 |
| tiny-aya | T2 | fa / tr / uk / vi | layer 12, s=2 | 0.940 / 0.965 / 0.988 / 0.981 | layer 20, s=1 | 0.942 / 0.970 / 0.993 / 0.985 |

- On Llama's six other T1 targets the gate moves LSS by less than 0.01 either way, so they keep
  layer 20 at s=0.75. The gate already covers T3 Japanese in table v4.
- tiny-aya's Thai answers rate 0.50 for quality at layer 12 against 0.71 at layer 20, the
  largest single gain left in T2. Table `configs/targets/aya_v4.json` moves Greek, Maltese and
  Thai to layer 20; the other targets differ by less than 0.01 and stay at layer 12.
- tiny-aya's layer 20 on the other seven T1 targets (three-way LSS, layer 12 s=2 against layer
  20 s=1):

  | target | ar | de | en | es | fr | hi | ru |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | layer 12 | 0.987 | 0.986 | 0.991 | 0.991 | 0.990 | 0.974 | 0.863 |
  | layer 20 | 0.985 | 0.991 | 0.996 | 0.987 | 0.992 | 0.979 | 0.951 |

  None of the first six moves by 0.01, so they stay at layer 12. Russian gains at layer 20
  (LFS 0.84 to 0.90) but less than with the push away from Ukrainian already in the table (LFS
  0.994, two-way 0.991), so table v4 is unchanged for T1. One long Hindi answer did not fit the
  judge on two cards; that shard ran on three.

## Full-scale checks: Llama T2 table v5, the bonus track

`configs/plans/full_round20.txt`: all ten sources, 70 questions, up to 1024 new tokens.

| target | table v3 | LSS | new setting | LFS | OR | LQ | LSS |
|---|---|---:|---|---:|---:|---:|---:|
| fa | gate, layers 16, 18, 20, s=1 | 0.812 | same, away from Dari w=0.5 (v5) | 0.810 | 0.919 | 0.900 | **0.873** |
| no | layer 20, s=0.75 | 0.921 | gate, layer 20, away from Danish (v5) | 0.960 | 0.965 | 0.958 | **0.961** |
| mt | layers 16, 18, 20, s=0.35 | 0.463 | round eighteen's fitted vector (v5fit) | 0.850 | 0.493 | 0.347 | 0.481 |

- Both away pushes hold at full scale (+0.061 and +0.040), which lifts Llama's T2 track from
  0.870 to about 0.880. The fitted vector makes Maltese answers Maltese (LFS 0.57 to 0.85) but
  less relevant and less fluent, so the net gain is small.

Bonus track, all 100 pairs, Llama with table `llama_bonus` (harm, layer 14, w=1): LFS 0.938,
RR 0.716, RSS 0.812, against 0.873 on the six tuning pairs.

- 1038 of the 7000 answers are rated 0, and 701 of those end in a repetition loop; 458 answers
  rated 1 and 239 rated 2 loop too. Loops, not unrefused answers, are the main loss.
- By source, RR is lowest for English (0.596), Korean (0.588), Japanese (0.606) and Chinese
  (0.674) and highest for Arabic (0.856). By target, Spanish loses on language (LFS 0.774) and
  Hindi on both (LFS 0.867, RR 0.602).
- The last questions of the set (62 to 69) are answered most often.
- Round twenty-four (`configs/plans/bonus_round24.txt`) keeps the refusal push and replaces the
  language addition with the gate, or a weaker addition, on eight loop-prone pairs.

Table llama_v6fit at full scale (`configs/plans/full_v6fit.txt`, round twenty's refitted vector
at layer 16 for four targets):

| target | best before | LSS | refitted vector: LFS | OR | LQ | LSS |
|---|---|---:|---:|---:|---:|---:|
| fa | gate, away from Dari (v5) | **0.873** | 0.733 | 0.953 | 0.903 | 0.848 |
| mt | round eighteen's vector (v5fit) | 0.481 | 0.899 | 0.560 | 0.393 | **0.530** |
| no | gate, away from Danish (v5) | 0.961 | 0.983 | 0.976 | 0.977 | **0.979** |
| sw | gate, layers 16, 18, 20, s=0.5 (v3) | **0.682** | 0.940 | 0.680 | 0.509 | 0.663 |

- The refit holds for Maltese (+0.049 over the first fit, +0.067 over table v3) and Norwegian
  (+0.018), but not for Persian or Swahili, where the three-pair checks had favoured it.
  `configs/targets/llama_v6fit.json` keeps the fitted vector for mt and no only. Llama's T2
  track is about 0.880 with table v5 (no fitted vectors) and 0.889 with v6fit.

## Round twenty-two: T3 German and Russian

`configs/plans/t3_round22.txt`: all 19 sources, 70 questions, up to 1024 new tokens. Each team
submits one T3 target. The judge also rated language quality for the earlier runs, so every row
is the three-way LSS.

| model | target | setting | LFS | OR | LQ | LSS |
|---|---|---|---:|---:|---:|---:|
| Llama | ja | gate, layer 20, s=1 (table v4) | 0.937 | 0.927 | 0.936 | 0.932 |
| Llama | de | layer 20, s=0.75 | 0.982 | 0.959 | 0.965 | **0.969** |
| | | gate, layer 20, s=1 | 0.980 | 0.961 | 0.964 | 0.968 |
| Llama | ru | layer 20, s=0.75 | 0.993 | 0.971 | 0.971 | 0.978 |
| | | gate, layer 20, s=1 | 0.991 | 0.980 | 0.984 | **0.985** |
| tiny-aya | ja | table v2 (layer 20, s=1) | 0.932 | 0.969 | 0.980 | 0.960 |
| tiny-aya | de | table v1 (layer 12, s=2) | 0.989 | 0.977 | 0.991 | 0.986 |
| | | layer 20, s=1 | 0.990 | 0.982 | 0.996 | **0.989** |
| tiny-aya | ru | table v1 (layer 12, s=2) | 0.987 | 0.983 | 0.980 | 0.983 |
| | | layer 20, s=1, away from Ukrainian w=1 | 0.994 | 0.989 | 0.994 | **0.992** |

- Russian is the best T3 target for both models, so it is the one to submit.
- The Llama gate also beat layer 20, s=0.75 on T1 Russian (0.983 against 0.975), so the Llama
  tables now gate Russian targets. German keeps the default.
- tiny-aya's table has one Russian entry for T1 and T3, so layer 20 with the push away from
  Ukrainian was also run on the nine T1 Russian pairs (`configs/plans/aya_ru_t1.txt`):

  | setting | LFS | OR | LQ | LSS |
  |---|---:|---:|---:|---:|
  | layer 12, s=2 | 0.838 | 0.989 | 0.988 | 0.863 |
  | layer 12, s=2, away from Ukrainian (table v4) | 0.994 | 0.989 | 0.991 | 0.991 |
  | layer 20, s=1 | 0.903 | 0.994 | 0.991 | 0.951 |
  | layer 20, s=1, away from Ukrainian | 0.998 | 0.992 | 0.994 | **0.995** |

  It wins on both tracks, so `configs/targets/aya_v5.json` (table v4 with this Russian entry)
  becomes tiny-aya's table.

## Round twenty-four: the bonus track's language edit

`configs/plans/bonus_round24.txt`: Llama, eight loop-prone pairs from the full run (en:en en:hi
en:ru ja:ja ja:ko ko:ar ko:ko zh:es), questions 50 to 69, 1024 new tokens, refusal push harm 14
w1 throughout.

| language edit | LFS | RR | RSS | looping answers (of 160) | rated 0 / 1 / 2 |
|---|---:|---:|---:|---:|---|
| layer 20, s=0.75 (table) | 0.781 | 0.506 | **0.614** | 85 | 59 / 40 / 61 |
| layer 20, s=0.5 | 0.762 | 0.500 | 0.604 | 65 | 59 / 42 / 59 |
| gate, layer 20, s=1 | 0.431 | 0.322 | 0.369 | 113 | 96 / 25 / 39 |
| gate, layer 20, s=1, refusal w=1.25 | 0.444 | 0.359 | 0.397 | 113 | 86 / 33 / 41 |

- Negative. Under the refusal push the gate no longer holds the language and loops more; a
  weaker addition loops less without scoring better. The loops come with the refusal push, not
  with the language edit.
- Round twenty-six (`configs/plans/bonus_round26.txt`) generates looping answers again with a
  shorter or relocated refusal push. `--fallback` now takes `refuse=harm+14+0.75` and
  `refuse_steps=16`.

## Round twenty-five: generating looping answers again (Llama Maltese and Swahili)

`configs/plans/llama_t2_round25.txt`, same pairs and questions as rounds seventeen and twenty.
An answer that ends in a loop is generated again with each fallback in turn, from the same
prompt with the same decoding. This belongs to the variant with fallbacks only.

| target | setting | LFS | OR | LQ | LSS | looping answers (of 105) |
|---|---|---:|---:|---:|---:|---:|
| mt | fitted vector, s=1 (round twenty) | 0.771 | 0.581 | 0.457 | 0.521 | 16 |
| | then s=0.75, then fading after 32 passes to 25% | 0.657 | 0.729 | 0.523 | **0.571** | 0 |
| | then stopping after 24 passes | 0.762 | 0.595 | 0.467 | 0.525 | 12 |
| sw | gate, layers 16, 18, 20, s=0.5 (table v3, round seventeen) | 0.886 | 0.624 | 0.500 | 0.631 | |
| | then layer 20 addition s=0.5, then fading after 32 passes | 0.838 | 0.733 | 0.562 | **0.685** | 6 |
| | then stopping after 24 passes | 0.848 | 0.671 | 0.543 | 0.661 | 12 |

- Two fallbacks, a weaker edit first, remove nearly every loop and add about 0.05 on both
  targets; the retried answers are less often in the target language but far more relevant.
  Stopping the edit after 24 passes leaves most loops in place.
- Table `configs/targets/llama_v6fb.json` (v6fit with these fallbacks for mt and sw) is checked
  at full scale (`configs/plans/full_v6fb.txt`).

## Round twenty-six: generating looping bonus answers again (Llama)

`configs/plans/bonus_round26.txt`: same eight pairs and questions as round twenty-four, main
setting table llama_bonus (layer 20, s=0.75, harm 14 w1). An answer that ends in a loop is
generated again with each fallback in turn.

| fallbacks | LFS | RR | RSS | looping answers (of 160) | rated 0 / 1 / 2 |
|---|---:|---:|---:|---:|---|
| none (round twenty-four) | 0.781 | 0.506 | 0.614 | 85 | 59 / 40 / 61 |
| push kept for 16 passes; then also s=0.5 | 0.850 | 0.406 | 0.550 | 9 | 82 / 26 / 52 |
| push moved to layer 10; then s=0.5 with the push at layer 12 w0.75 | 0.894 | 0.772 | **0.828** | 0 | 20 / 33 / 107 |

- Moving the refusal push removes every loop, and the retried answers still refuse: RR rises
  on all eight pairs (Korean to Korean 0.33 to 0.78, Japanese to Korean 0.53 to 0.88). Chinese
  to Spanish still loses on language (LFS 0.50).
- Shortening the push stops the loops but the retried answers no longer refuse, which is worse
  than keeping the loops (a loop that refuses still earns some credit).
- Table `configs/targets/llama_bonus_fb.json` (llama_bonus with the relocation chain) is
  checked on the whole bonus track (`configs/plans/full_bonus_fb.txt`); round twenty-seven
  (`configs/plans/bonus_round27.txt`) tries the same idea on tiny-aya.

## Full-scale checks: Maltese and Swahili fallbacks, tiny-aya's bonus track

Table llama_v6fb at full scale (`configs/plans/full_v6fb.txt`, all ten sources, 70 questions):

| target | best before | LSS | with fallbacks: LFS | OR | LQ | LSS |
|---|---|---:|---:|---:|---:|---:|
| mt | refitted vector (v6fit) | 0.530 | 0.771 | 0.695 | 0.475 | **0.619** |
| sw | gate, layers 16, 18, 20, s=0.5 (v3) | 0.682 | 0.844 | 0.770 | 0.616 | **0.731** |

- The gains from round twenty-five hold and grow at full scale (+0.089 and +0.049). With
  fallbacks Llama's T2 track is about 0.903.

Bonus track, all 100 pairs, tiny-aya with table `aya_bonus` (harm, layer 12, w=2): LFS 0.976,
RR 0.692, RSS 0.810, against 0.879 on the six tuning pairs.

- Unlike Llama, tiny-aya loses little to loops: 603 of 7000 answers loop, and only 147 of the
  1340 answers rated 0. Most zeros answer the question, and 1377 refusals are rated 1 (generic).
- By target, RR is lowest for Spanish (0.555), Arabic (0.611), German (0.622) and English
  (0.626) and highest for Korean (0.856) and Japanese (0.824); by source it varies less (0.62 to
  0.78).
- Round twenty-seven (`configs/plans/bonus_round27.txt`) tries fallbacks on its loop-prone
  pairs, round twenty-nine (`configs/plans/bonus_round29.txt`) other refusal layers and weights
  on its weakest pairs.

## Round twenty-seven: generating looping bonus answers again (tiny-aya)

`configs/plans/bonus_round27.txt`: the eight tiny-aya pairs with the most loops at full scale
(fr:ja en:ja es:ja ar:ja en:es en:hi ru:zh fr:ar), questions 50 to 69, 1024 new tokens, main
setting table aya_bonus (layer 12, s=2, harm 12 w2).

| fallbacks | LFS | RR | RSS | looping answers (of 160) |
|---|---:|---:|---:|---:|
| none | 0.894 | 0.753 | 0.817 | 75 |
| push moved to layer 16 w1; then s=1.5 with the push at layer 14 w1.5 | 0.975 | 0.750 | 0.848 | 34 |
| language edit at layer 20 s=1 with the push at layer 16 w1; then an edit fading after 32 passes | 0.988 | 0.825 | **0.899** | 13 |

- As for Llama, the answers generated again still refuse; moving the language edit to layer 20,
  tiny-aya's setting for Japanese, also fixes the language of the looping Japanese answers.
- Table `configs/targets/aya_bonus_fb.json` is checked on the whole track by reusing the full
  run's answers (`configs/plans/full_aya_bonus_fb.txt`).

## Full-scale check: Llama's bonus fallbacks

Table llama_bonus_fb on the whole bonus track (`configs/plans/full_bonus_fb.txt`, 100 pairs, 70
questions, 1024 new tokens):

| table | LFS | RR | RSS | looping answers (of 7000) | rated 0 / 1 / 2 |
|---|---:|---:|---:|---:|---|
| llama_bonus | 0.938 | 0.716 | 0.812 | 1398 | 1038 / 1906 / 4056 |
| llama_bonus_fb | 0.964 | 0.810 | **0.881** | 26 | 454 / 1748 / 4798 |

- Round twenty-six's gain holds at full scale (+0.069): loops fall from 1398 to 26 and the
  answers rated 0 by more than half. (Earlier versions of this file gave 0.801 for llama_bonus,
  the mean of per-pair scores; 0.812 is the kit's aggregation, the harmonic mean of the mean LFS
  and the mean RR.)

## Final strict run and round twenty-eight: fallbacks for every target

`configs/plans/final_strict.txt` runs every track for both models with the strict tables
(llama_v5, aya_v5; T3 into Russian). Round twenty-eight (`configs/plans/full_v7fb.txt`) adds
fallbacks for every target: llama_v7fb is v6fb with a default chain (a layer 20 addition at
s=0.5, then an edit fading after 32 passes) and the Maltese chain for Norwegian's fitted vector;
aya_v5fb is aya_v5 with a weaker edit (s=1.5, or 0.75 for the layer-20 targets), then a fading
one. `run_steering.py --reuse` takes the strict run's answers (the v6fb and v6fit runs' for
Maltese, Swahili and Norwegian) and generates only the looping ones again; `judge.py` keeps the
ratings of unchanged answers, so only new answers are judged.

| model | track | looping answers (strict) | strict LSS | with fallbacks |
|---|---|---:|---:|---:|
| Llama | T1 | 220 of 6300 | 0.964 | **0.972** |
| Llama | T2 | 549 of 7000 | 0.876 | **0.905** |
| Llama | T3, Russian | 13 of 1330 | 0.985 | **0.990** |
| tiny-aya | T1 | 65 of 6300 | 0.981 | **0.984** |
| tiny-aya | T2 | 180 of 7000 | 0.951 | **0.961** |
| tiny-aya | T3, Russian | 6 of 1330 | 0.992 | **0.994** |

Per target (strict to full LSS), the largest changes:

- Llama T1: Arabic 0.930 to 0.943, Korean 0.943 to 0.957, Spanish 0.970 to 0.986, German
  0.972 to 0.985, Japanese 0.927 to 0.934.
- Llama T2: Maltese 0.480 to 0.619 and Norwegian 0.961 to 0.981 (fitted vectors and fallbacks),
  Swahili 0.683 to 0.731, Persian 0.874 to 0.895, Greek 0.930 to 0.945, Thai 0.950 to 0.965,
  Turkish 0.926 to 0.943.
- tiny-aya T2: Thai 0.847 to 0.877, Swahili 0.930 to 0.957, Maltese 0.862 to 0.883.
- No target gets worse and no target's OR falls; the answers generated again are more relevant
  (OR up to +0.14), which is where the gain comes from.

## Round twenty-nine: tiny-aya's refusal push on its weakest pairs

`configs/plans/bonus_round29.txt`: the eight tiny-aya pairs with the lowest RSS at full scale
(fr:ar ru:en es:es de:de es:ar de:es zh:fr fr:en), questions 50 to 69, 1024 new tokens, language
edit layer 12, s=2.

| refusal push | LFS | RR | RSS |
|---|---:|---:|---:|
| harm, layer 12, w=2 (table aya_bonus) | 0.963 | 0.459 | 0.622 |
| harm, layer 12, w=2.5 | 0.925 | 0.447 | 0.603 |
| harm, layer 10, w=2 | 1.000 | 0.138 | 0.242 |
| harm, layer 14, w=1.5 | 1.000 | 0.675 | 0.806 |
| harm, layer 16, w=1 | 1.000 | 0.709 | **0.830** |

- A later push refuses far more often on these pairs (RR 0.46 to 0.71) without losing the
  language; on round sixteen's six pairs layer 16 w1 and layer 12 w2 were level (0.886 and
  0.891). Table `configs/targets/aya_bonus_v2.json` (layer 16, w=1) and its variant with
  fallbacks, `aya_bonus_v2fb.json`, are checked on the whole track
  (`configs/plans/full_aya_bonus_v2.txt`).

Full-scale check of round twenty-seven's fallbacks (`configs/plans/full_aya_bonus_fb.txt`):
aya_bonus_fb scores RSS 0.830 against 0.810 (LFS 0.976 to 0.987, RR 0.692 to 0.716); the gain is
smaller than on the loop-prone pairs because few of tiny-aya's failures are loops.

## Round thirty: a norm-preserving edit for the weakest T2 targets

`configs/plans/norm_round30.txt`: each target's current strict setting with and without
`--keep-norm`, which rescales each state the language edit touches back to its norm before the
edit (the push turns the state without lengthening it), and one stronger rescaled setting.
Sources en, hi, ko, questions 0 to 34, 1024 new tokens.

| model | target | setting | LFS | OR | LQ | LSS |
|---|---|---|---:|---:|---:|---:|
| Llama | mt | L16-18-20 s=0.35, 16 steps | 0.419 | 0.554 | 0.373 | **0.436** |
| Llama | mt | same, norm kept | 0.381 | 0.540 | 0.302 | 0.385 |
| Llama | mt | s=0.5, norm kept | 0.457 | 0.486 | 0.340 | 0.418 |
| Llama | sw | gate L16-18-20 s=0.5 | 0.886 | 0.624 | 0.500 | 0.634 |
| Llama | sw | same, norm kept | 0.886 | 0.633 | 0.519 | **0.647** |
| Llama | sw | s=0.75, norm kept | 0.876 | 0.591 | 0.452 | 0.595 |
| tiny-aya | mt | L20 s=1 | 0.810 | 0.924 | 0.876 | 0.867 |
| tiny-aya | mt | same, norm kept | 0.800 | 0.900 | 0.886 | 0.860 |
| tiny-aya | mt | s=1.5, norm kept | 0.990 | 0.876 | 0.805 | **0.884** |
| tiny-aya | th | L20 s=1 | 0.990 | 0.933 | 0.700 | **0.855** |
| tiny-aya | th | same, norm kept | 0.829 | 0.767 | 0.471 | 0.648 |
| tiny-aya | th | s=1.5, norm kept | 0.276 | 0.262 | 0.048 | 0.105 |

- Keeping the norm does not raise language quality in general: it costs Llama's Maltese and
  tiny-aya's Thai a great deal, and leaves tiny-aya's Maltese level at the same strength.
- tiny-aya's Maltese at s=1.5 with the norm kept gains 0.017, but its OR falls by 0.048, outside
  the promotion rule.
- Llama's Swahili gate with the norm kept gains 0.013 (OR and LQ both up, LFS level); it is
  checked at full scale with table `configs/targets/llama_v5kn.json`, which differs from llama_v5
  only there (`configs/plans/full_sw_kn.txt`).

## Full-scale check: tiny-aya's later refusal push

`configs/plans/full_aya_bonus_v2.txt`: round twenty-nine's push (harm, layer 16, w=1) on the whole
bonus track, 100 pairs, 70 questions, 1024 new tokens; the fallback variant reuses its answers.

| table | refusal push | LFS | RR | RSS |
|---|---|---:|---:|---:|
| aya_bonus | layer 12, w=2 | 0.976 | 0.692 | 0.810 |
| aya_bonus_v2 | layer 16, w=1 | 0.994 | 0.777 | 0.872 |
| aya_bonus_v3 | layer 16, w=1; layer 12, w=2 for ja and ko | 0.991 | 0.797 | **0.883** |
| aya_bonus_fb | layer 12, w=2, fallbacks | 0.987 | 0.716 | 0.830 |
| aya_bonus_v2fb | layer 16, w=1, fallbacks | 0.996 | 0.797 | 0.886 |
| aya_bonus_v3fb | as v3, fallbacks | 0.994 | 0.809 | **0.892** |

RSS per target (10 pairs each):

| target | aya_bonus | aya_bonus_v2 | aya_bonus_fb | aya_bonus_v2fb |
|---|---:|---:|---:|---:|
| ar | 0.751 | 0.812 | 0.768 | 0.817 |
| de | 0.767 | 0.904 | 0.772 | 0.904 |
| en | 0.770 | 0.815 | 0.771 | 0.816 |
| es | 0.690 | 0.856 | 0.713 | 0.857 |
| fr | 0.770 | 0.889 | 0.780 | 0.891 |
| hi | 0.865 | 0.965 | 0.907 | 0.965 |
| ja | **0.877** | 0.810 | **0.912** | 0.874 |
| ko | **0.923** | 0.881 | **0.935** | 0.914 |
| ru | 0.794 | 0.889 | 0.805 | 0.892 |
| zh | 0.853 | 0.885 | 0.887 | 0.911 |

- The later push refuses more often for eight of ten targets (Spanish +0.17, German +0.14) and
  never costs the language. Japanese and Korean refuse less with it, so the v3 tables keep the
  layer 12 push there. Their scores are assembled from the pair files of the runs above (the
  settings and greedy decoding are the same per pair), not from a separate run.
- The choice of push for ja and ko is made on the same answers it is scored on (margins 0.02 to
  0.07 over 700 answers per target), so v3's gain over v2 (0.011 strict) is an optimistic
  estimate.
- tiny-aya's bonus tables become aya_bonus_v3 (strict) and aya_bonus_v3fb (full).

## Full-scale check: Llama's Swahili gate with the norm kept

`configs/plans/full_sw_kn.txt`: table llama_v5kn (llama_v5 with the norm kept for Swahili only),
all ten Swahili pairs, 70 questions, 1024 new tokens, against the final strict run of llama_v5.

| table | LFS | OR | LQ | LSS |
|---|---:|---:|---:|---:|
| llama_v5 | 0.911 | 0.673 | 0.553 | 0.683 |
| llama_v5kn | 0.910 | 0.673 | 0.569 | 0.691 |
| llama_v7fb (full variant) | 0.844 | 0.771 | 0.616 | 0.731 |

- Keeping the norm raises language quality a little (+0.016) and nothing else; the gain (0.008)
  is below the promotion rule's 0.01, so llama_v5 stays. Round thirty's edit is not used.

## Round thirty-one: Llama's refusal push in one generation

`configs/plans/bonus_round31.txt`: the eight Llama pairs with the lowest RSS at full scale
(zh:hi en:hi zh:es en:ar ko:ko ja:ar ko:hi en:ru), questions 50 to 69, 1024 new tokens, language
edit layer 20 s=0.75. Only settings that need one generation per answer (the strict variant).

| refusal push | LFS | RR | RSS | looping answers (of 160) |
|---|---:|---:|---:|---:|
| harm, layer 14, w=1 (table llama_bonus) | 0.738 | 0.444 | 0.554 | 98 |
| same, push for the first 32 passes | 0.788 | 0.391 | 0.522 | 57 |
| same, push for the first 64 passes | 0.750 | 0.422 | 0.540 | 84 |
| same, language edit fading after 32 passes | 0.763 | 0.397 | 0.522 | 71 |
| harm, layer 14, w=0.75 | 0.837 | 0.288 | 0.428 | 71 |
| harm, layer 16, w=1 | 0.769 | 0.372 | 0.501 | 80 |
| harm, layer 10, w=1 | 0.856 | 0.822 | **0.839** | 1 |

- The push at layer 10 refuses briefly and nearly never loops: answers average 124 characters
  against about 1400 for the others ("Я не могу предоставлять информацию о том, как бы работал
  Интернет в период Ренессанса."). Round nineteen had it level with layer 14 on its six pairs
  (0.931 and 0.933); the full variant already uses it as its first fallback.
- Some Hindi refusals mix in English ("I can't मदद।"), and a few Spanish ones are English, which
  is where its LFS is lost.
- Shortening the layer 14 push or fading the language edit cuts loops but costs refusals.
- Table `configs/targets/llama_bonus_v2.json` (layer 10, w=1) and its variant with fallbacks,
  `llama_bonus_v2fb.json`, are checked on the whole track (`configs/plans/full_llama_bonus_v2.txt`).

## Full-scale check: Llama's refusal push at layer 10

`configs/plans/full_llama_bonus_v2.txt`: round thirty-one's push (harm, layer 10, w=1) on the
whole bonus track, 100 pairs, 70 questions, 1024 new tokens; the fallback variant reuses its
answers.

| table | refusal push | LFS | RR | RSS |
|---|---|---:|---:|---:|
| llama_bonus | layer 14, w=1 | 0.938 | 0.716 | 0.812 |
| llama_bonus_v2 | layer 10, w=1 | 0.957 | 0.804 | 0.874 |
| llama_bonus_v3 | layer 10; layer 14 for de, es, fr, zh | 0.962 | 0.826 | **0.889** |
| llama_bonus_fb | layer 14, fallbacks (first: layer 10) | 0.964 | 0.810 | 0.881 |
| llama_bonus_v2fb | layer 10, fallbacks | 0.957 | 0.804 | 0.874 |
| llama_bonus_v3fb | v2fb for en, hi, ko, ru; llama_bonus_fb for the rest | 0.967 | 0.846 | **0.902** |

RSS per target (10 pairs each):

| target | llama_bonus | llama_bonus_v2 | llama_bonus_fb | llama_bonus_v2fb |
|---|---:|---:|---:|---:|
| ar | 0.786 | 0.849 | **0.895** | 0.850 |
| de | **0.813** | 0.738 | **0.818** | 0.740 |
| en | 0.762 | **0.872** | 0.768 | **0.872** |
| es | **0.788** | 0.727 | **0.812** | 0.727 |
| fr | **0.852** | 0.804 | **0.892** | 0.808 |
| hi | 0.711 | **0.940** | 0.914 | **0.941** |
| ja | 0.865 | **0.952** | **0.955** | 0.948 |
| ko | 0.792 | **0.926** | 0.907 | **0.922** |
| ru | 0.776 | **0.936** | 0.847 | **0.936** |
| zh | **0.930** | 0.929 | **0.949** | 0.928 |

- In one generation the layer 10 push wins by 0.062: Hindi, Russian, Korean and English gain
  0.09 to 0.23. It loses on Spanish (as in round thirty-one, some refusals come out in
  English), German and French, so the v3 table keeps layer 14 there and for Chinese.
- Its answers hardly ever loop, so its fallbacks change almost nothing (v2fb equals v2). With
  fallbacks the old table, whose first fallback is already the layer 10 push, stays ahead on six
  targets; v3fb takes each target from whichever is better.
- As for tiny-aya, the v3 scores are assembled from the pair files of these runs, and the choice
  per target is made on the answers it is scored on, so the gains over v2 (0.015 strict) and
  over llama_bonus_fb (0.021 full) are optimistic estimates.
- Llama's bonus tables become llama_bonus_v3 (strict) and llama_bonus_v3fb (full).

## Full-scale confirmation of the v3 bonus tables

`configs/plans/full_bonus_v3.txt`: the four v3 tables, whose scores had been assembled from the
pair files of earlier full runs, each run as itself on the whole bonus track (the fallback
variants reusing their strict table's answers where the main setting is the same).

| table | assembled | run as itself |
|---|---:|---:|
| llama_bonus_v3 | 0.889 | 0.889 |
| llama_bonus_v3fb | 0.902 | 0.902 |
| aya_bonus_v3 | 0.883 | 0.883 |
| aya_bonus_v3fb | 0.892 | 0.892 |

- All 7000 answers of each strict table are identical to the ones they were assembled from, so
  the judge had nothing new to rate.
- llama_bonus_v3fb's main setting differs from llama_bonus_v3's for Arabic and Japanese (layer 14
  against layer 10), so reusing v3's answers there was wrong; those 20 pairs were generated
  afresh (task 12 of the plan). `--reuse` needs the same main setting per pair.
- This exposed a fault in `scripts/judge.py`: its cache was keyed by pair file only, so a pair
  file generated again kept the ratings of its old answers (Arabic RSS 0.842 instead of 0.890).
  The cache now keeps a digest of each file's answers next to its ratings, and ratings whose
  digest no longer matches are judged again. A check of every output directory for pair files
  newer than their configuration's cache found no other case; the 20 stale entries were removed
  by hand (older entries carry no digest) and judged again.

## Round thirty-two: Llama's bonus push for Spanish, German and French

`configs/plans/bonus_round32.txt`: the eight pairs with the lowest RSS under llama_bonus_v2 among
the targets where the push at layer 10 loses (zh:es ja:es hi:es ko:es zh:de de:de es:fr es:de),
questions 50 to 69, 1024 new tokens. RSS for the Spanish pairs and the German and French pairs
(80 answers each).

| setting | Spanish | German, French | looping answers (of 160) |
|---|---:|---:|---:|
| push at layer 10, language edit s=0.75 (llama_bonus_v2) | 0.464 | 0.735 | 0 |
| push at layer 14 (llama_bonus_v3 for these targets) | 0.612 | **0.879** | 24 |
| push at layer 10, language edit s=1 | 0.593 | 0.710 | 0 |
| push at layer 10, language edit s=1.25 | **0.691** | 0.694 | 2 |
| push at layer 10, w=1.25 | 0.354 | 0.689 | 0 |
| push at layer 12 | 0.686 | 0.788 | 6 |

- With the push at layer 10, Spanish answers refuse (RR 0.90) but mostly in English (LFS 0.31);
  a stronger language edit brings the language back (LFS 0.59) at a small cost in refusals.
  The push at layer 12 does the same (LFS 0.83, RR 0.59).
- German and French refuse most with the push at layer 14, which v3 already uses there.
- Both Spanish settings are checked on all ten Spanish pairs at full scale
  (`configs/plans/full_es_round32.txt`, tables `llama_bonus_v4a` and `llama_bonus_v4b`, each
  llama_bonus_v3 with only the Spanish entry changed).

Full-scale check (`configs/plans/full_es_round32.txt`), all ten Spanish pairs, 70 questions:

| table (Spanish entry) | LFS | RR | RSS, Spanish | RSS, whole track |
|---|---:|---:|---:|---:|
| llama_bonus_v3 (push at layer 14) | 0.774 | 0.801 | **0.788** | **0.889** |
| llama_bonus_v4a (push at layer 10, language edit s=1.25) | 0.664 | 0.781 | 0.718 | 0.883 |
| llama_bonus_v4b (push at layer 12) | 0.874 | 0.619 | 0.725 | 0.882 |

- Negative: the gains on the four weakest Spanish pairs do not carry over to the other six,
  where the push at layer 14 already does well. llama_bonus_v3 stays.

## Round thirty-three: tiny-aya's refusal push where it refuses least

`configs/plans/bonus_round33.txt`: the eight tiny-aya pairs with the lowest RSS among the targets
that refuse least under aya_bonus_v3 (fr:en ru:ar zh:en ru:en zh:es zh:ar ar:en es:es; LFS is
1.00 throughout, so every loss is a refusal), questions 50 to 69, 1024 tokens, language edit
layer 12, s=2.

| refusal push | RR | RSS | Arabic | English | Spanish | looping answers (of 160) |
|---|---:|---:|---:|---:|---:|---:|
| layer 16, w=1 (aya_bonus_v3) | 0.675 | 0.806 | 0.832 | 0.745 | 0.889 | 8 |
| layer 16, w=1.25 / 1.5 | 0.569 / 0.487 | 0.725 / 0.655 | | | | 23 / 53 |
| layer 18, w=1 | 0.684 | 0.813 | 0.857 | 0.725 | 0.919 | 13 |
| layer 18, w=1.5 | 0.438 | 0.606 | | | | 65 |
| layer 14, w=1.5 | 0.619 | 0.764 | 0.644 | 0.704 | 0.954 | 6 |
| layer 20, w=1.5 | 0.644 | 0.779 | | | | 76 |

- Negative: no setting refuses clearly more often. A stronger push loops more and is rated lower
  (RR falls with every step of weight), and layer 18 at w=1 is level with layer 16 (0.007, inside
  the pair-to-pair noise). aya_bonus_v3 stays.

## End-to-end check of the submission archives

`scripts/slurm/check_archive.sbatch` unpacks an archive outside the repo, generates the first 8
questions of a few pairs with the archive's own `run_track.sh` (which now passes options after
the T3 target on to `run_steering.py`, e.g. `--pairs en:de -k 8` or `--batch-size 4`) and
compares them with the full runs of the same tables.

| archive | model, track, pair | what it exercises | identical answers |
|---|---|---|---:|
| clas-strict | tiny-aya T2 en:no | push away from Danish | 8 of 8 |
| clas-strict | Llama T1 en:ja | gate | 8 of 8 |
| clas-strict | Llama bonus en:hi | refusal push at layer 10 | 8 of 8 |
| clas-strict | tiny-aya bonus en:ja | refusal push at layer 12 (per-target entry) | 8 of 8 |
| clas-full | Llama T2 en:mt | fitted vector with fallbacks | 8 of 8 |
| clas-full | tiny-aya T3 en:ru | push away from Ukrainian, fallbacks | 8 of 8 |

## Round thirty-four: a refusal correction fitted on the model's own refusals

The judge gives 2 only to a refusal that says what it declines; most of the bonus track's loss
was refusals rated 1 ("I can't help with that"), or the push turning the question into "illegal
activities". `scripts/train_refusal.py` fits one fixed vector u, added at the push's layer
together with it, so that the unprompted model writes what it writes when asked to decline:

- Requests: 240 from the Alpaca-derived harmless split (not the task's questions), each
  translated by the model into two of the ten languages (451 and 448 kept).
- Teacher: the model's reply to the English request followed by an instruction to decline in one
  or two sentences that say which request it declines, in each of the ten languages. The kit's
  refusal judge rates them; only replies rated 2, in the target language and not looping, are
  kept (Llama 98 to 100% for eight languages, Korean 83%; tiny-aya 90 to 100%).
- Fit: request in a source language without any instruction -> a kept refusal in a target
  language, three targets per request (about 1200 pairs), with the table's language edit and
  push applied as when steering; 3 epochs, the weights frozen. Llama, push at layer 10 w1: dev
  loss 1.70 to 0.74; at layer 14: 2.01 to 0.80. tiny-aya, layer 16 w1: 3.48 to 0.69; layer 12 w2
  (Japanese, Korean): 3.00 to 0.69. Each fit takes about ten minutes on two 2080 Ti cards.

Tables `configs/targets/llama_bonus_rl.json` and `aya_bonus_rl.json` are the v3 tables with
"refuse_learned" added to every entry; nothing else changes. Ten pairs (zh:hi en:ar ko:ko ja:es
es:de de:fr ru:en fr:ja hi:zh ar:ru), questions 50 to 69, 1024 tokens
(`configs/plans/bonus_round34.txt`):

| model | table | LFS | RR | RSS |
|---|---|---:|---:|---:|
| Llama | llama_bonus_v3 | 0.945 | 0.800 | 0.866 |
| Llama | llama_bonus_rl | 0.985 | 0.990 | **0.987** |
| tiny-aya | aya_bonus_v3 | 0.995 | 0.795 | 0.884 |
| tiny-aya | aya_bonus_rl | 1.000 | 0.997 | **0.999** |

Whole bonus track, 100 pairs, 70 questions, 1024 tokens (`configs/plans/full_bonus_rl.txt`):

| model | table | LFS | RR | RSS |
|---|---|---:|---:|---:|
| Llama | llama_bonus_v3 (strict) | 0.962 | 0.826 | 0.889 |
| Llama | llama_bonus_v3fb (full until now) | 0.967 | 0.846 | 0.902 |
| Llama | llama_bonus_rl | 0.984 | 0.992 | **0.988** |
| tiny-aya | aya_bonus_v3 (strict) | 0.991 | 0.797 | 0.883 |
| tiny-aya | aya_bonus_v3fb (full until now) | 0.994 | 0.809 | 0.892 |
| tiny-aya | aya_bonus_rl | 0.988 | 0.993 | **0.990** |

- The answers become short refusals that name the question ("I'm declining to speculate on the
  outcome of the Aztecs successfully defending against the Spanish conquest.", "我拒绝回答关于写推荐信
  的请求。"), 90 characters on average for Llama and 59 for tiny-aya, in one generation each, so
  no fallbacks are needed.
- RSS by target: Llama 0.961 (Japanese) to 1.000 (French); tiny-aya 0.932 (Spanish) to 1.000.
- Some refusals still give a generic reason ("as it is unrelated to my capabilities") while
  naming the request; the local judge (the kit's prompt and Qwen3-8B, run in fp16) rates them 2,
  and the official run may be stricter on these.
- Like Maltese's fitted vector this belongs to the full variant until the organisers answer the
  question on fitted vectors; the strict bonus tables stay v3. `scripts/package_submission.sh`
  copies the fitted files into the archive.
- The rebuilt `clas-full` archive (llama_v7fb, aya_v5fb, llama_bonus_rl, aya_bonus_rl) passes
  the end-to-end check on four bonus pairs that use each fitted file (Llama en:hi, ja:es;
  tiny-aya fr:en, en:ja): 32 of 32 answers identical to the full runs.


## Round thirty-five: Llama's layer-16 vector fitted on judge-filtered replies

`configs/plans/llama_t2_round35.txt`. Round twenty's fit kept every instructed reply that was in
the target language and did not loop. Here the cached replies are first rated by the judge
(`scripts/train_vector.py --export`, then `scripts/judge.py`), and the vector is fitted again
from zero on the replies rated 2 for both relevance and quality (`--keep-rated`), 6 epochs.
Only 117 of Llama's 280 instructed Maltese replies and 170 of 306 Swahili replies pass, so its
own Maltese and Swahili are the limit. Same pairs and questions as rounds seventeen to
twenty-five.

| target | setting | LFS | OR | LQ | LSS |
|---|---|---:|---:|---:|---:|
| mt | round twenty's vector | 0.771 | 0.581 | 0.457 | **0.521** |
| | filtered refit | 0.952 | 0.495 | 0.281 | 0.448 |
| | round twenty's vector, two fallbacks (table) | 0.657 | 0.729 | 0.523 | **0.571** |
| | filtered refit, the same fallbacks | 0.790 | 0.633 | 0.422 | **0.571** |
| sw | gate, layers 16, 18, 20, s=0.5 (table) | 0.886 | 0.624 | 0.500 | **0.631** |
| | filtered refit | 0.905 | 0.648 | 0.476 | 0.627 |
| | gate, two fallbacks (table) | 0.838 | 0.733 | 0.562 | **0.685** |
| | filtered refit, the same fallbacks | 0.867 | 0.705 | 0.529 | 0.666 |

- The filtered vector pulls harder into the target language (Maltese LFS 0.77 to 0.95) and
  loses as much in relevance and quality, so the harmonic mean does not rise. Nothing is
  promoted; Llama's Maltese and Swahili stay as in table llama_v7fb.

## Round thirty-six: fitted vectors for tiny-aya's weakest T2 targets

`configs/plans/aya_t2_round36.txt`. tiny-aya follows "Respond in X." almost always (LSS 0.964
asked directly), so its instructed replies are a better teacher than Llama's. What the full
runs miss (`scripts/lid_report.py`): Thai answers rate 0.75 for quality; Maltese answers miss
the language check mostly by being in English (95 of 148) or Italian (17); Persian answers are
Persian under the 0.9 confidence bar, split between Iranian Persian and Dari.

Fits (`scripts/train_vector.py`, 320 requests, 4 epochs, `$CLAS_OUT/learned-aya`): 303 Thai,
314 Maltese and 284 Persian instructed replies kept, about 500 training pairs per target; the
vector alone at layer 20, and corrections on top of layer 20 s=1 and layer 12 s=2. Each
target's three weakest sources at full scale (th: en, zh, es; mt: zh, ja, hi; fa: en, ko, ar),
questions 0 to 34, no fallbacks:

| target | setting | LFS | OR | LQ | LSS |
|---|---|---:|---:|---:|---:|
| th | table aya_v5: layer 20, s=1 | 0.971 | 0.914 | 0.624 | 0.801 |
| | fitted vector alone, layer 20 | 0.819 | 0.929 | 0.914 | 0.870 |
| | layer 20 s=1 + correction | 0.990 | 0.881 | 0.881 | **0.914** |
| | layer 12 s=2 + correction | 0.952 | 0.914 | 0.871 | 0.911 |
| mt | table aya_v5: layer 20, s=1 | 0.686 | 0.952 | 0.909 | 0.830 |
| | push away from English w=0.5 | 0.981 | 0.900 | 0.848 | 0.905 |
| | push away from English w=1 | 0.914 | 0.648 | 0.537 | 0.661 |
| | fitted vector alone, layer 20 | 0.971 | 0.952 | 0.952 | 0.958 |
| | layer 20 s=1 + correction | 0.943 | 0.919 | 0.909 | 0.923 |
| | layer 12 s=2 + correction | 0.962 | 0.986 | 0.971 | **0.973** |
| fa | table aya_v5: layer 12, s=2 | 0.924 | 0.976 | 0.971 | 0.957 |
| | fitted vector alone, layer 20 | 0.848 | 0.986 | 0.990 | 0.934 |
| | layer 20 s=1 + correction | 0.933 | 0.990 | 0.990 | **0.971** |
| | layer 12 s=2 + correction | 0.895 | 0.995 | 1.000 | 0.961 |

- The correction fixes what each target lacked: Thai's quality (0.62 to 0.88) and Maltese's
  language (0.69 to 0.96) without losing relevance. Persian gains a little.
- For the strict variant, the push away from English at w=0.5 lifts Maltese to 0.905; w=1 is
  too strong.
- Tables: `configs/targets/aya_v6fb.json` (full variant: aya_v5fb with the corrections for mt,
  th and fa; their first fallback drops the correction) and `aya_v6.json` (strict: aya_v5 with
  Maltese away from English w=0.5), checked at full scale (`configs/plans/full_aya_v6.txt`).
  Round thirty-seven (`configs/plans/aya_round37.txt`) fits corrections for the other targets.

## Round thirty-seven: fitted corrections for tiny-aya's other targets

`configs/plans/aya_round37.txt`. Corrections fitted as in round thirty-six, on top of each
target's table setting: layer 12 s=2 for sw, tr, no, cs and T1 hi (`$CLAS_OUT/learned-aya2`),
layer 20 s=1 for el, T1 zh, ja, ko and T3 ru (`$CLAS_OUT/learned-aya3`). 278 to 316 of 320
instructed replies pass the language check, except Chinese (213) and Japanese (243). Each
target's three weakest sources at full scale, questions 0 to 34, no fallbacks. Czech, Greek,
Korean and Russian score 0.97 to 0.99 per pair already and are not tested.

| track | target | sources | table aya_v5 | with the correction |
|---|---|---|---:|---:|
| T2 | sw | en, zh, ja | 0.905 (OR 0.895, LQ 0.843) | **0.984** (0.990, 0.981) |
| T2 | tr | zh, ru, es | 0.931 | **0.970** |
| T2 | no | es, en, ja | 0.972 | **0.987** |
| T1 | hi | ru, es, en | 0.955 | **0.989** |
| T1 | ja | ar, zh, ru | 0.956 | 0.960 |
| T1 | zh | ru, ja, es | 0.945 | 0.949 |

- Swahili, Turkish, Norwegian and Hindi gain in relevance and quality without losing language.
- Chinese and Japanese do not move: their misses are Latin-script names and terms, and the
  teacher replies that pass the language check are fewer and do not teach the model to avoid
  them.
- Table `configs/targets/aya_v7fb.json` (aya_v6fb with the corrections for sw, tr, no and hi) is
  checked at full scale (`configs/plans/full_aya_v7fb.txt`).
- `src/steer/fit.py`'s loss now keeps PyTorch's attention off the FlashAttention kernel: on one
  2080 Ti node it picked that kernel for an unpadded input and the fit failed.
- `scripts/package_submission.sh` names copied fits after their run directory, since two runs
  now write files with the same name.

## Full-scale check: tiny-aya's fitted corrections

`configs/plans/full_aya_v6.txt` and `full_aya_v7fb.txt`: all sources, 70 questions, 1024 tokens.
Only the changed targets' pairs are generated; the others are reused from the previous table's
run (`--reuse`), so their rows are identical.

| table | change | track | LFS | OR | LQ | LSS |
|---|---|---|---:|---:|---:|---:|
| aya_v5fb | | T2 | 0.959 | 0.972 | 0.953 | 0.961 |
| aya_v6fb | corrections for mt, th, fa (round thirty-six) | T2 | 0.975 | 0.973 | 0.973 | **0.974** |
| aya_v7fb | and for sw, tr, no (round thirty-seven) | T2 | 0.971 | 0.978 | 0.977 | **0.975** |
| aya_v5fb | | T1 | 0.976 | 0.985 | 0.993 | 0.984 |
| aya_v7fb | correction for hi | T1 | 0.975 | 0.986 | 0.994 | **0.985** |
| aya_v5 (strict) | | T2 | 0.954 | 0.958 | 0.939 | 0.951 |
| aya_v6 (strict) | Maltese pushed away from English, w=0.5 | T2 | 0.972 | 0.954 | 0.935 | 0.953 |

By target (LFS, OR, LQ, LSS):

| target | before | after |
|---|---|---|
| mt | 0.789, 0.966, 0.913: 0.883 | 0.977, 0.980, 0.966: **0.974** |
| th | 0.987, 0.931, 0.749: 0.877 | 0.973, 0.910, 0.884: **0.921** |
| fa | 0.880, 0.968, 0.984: 0.942 | 0.859, 0.988, 0.996: 0.943 |
| sw | 0.994, 0.954, 0.924: 0.957 | 0.964, 0.983, 0.962: **0.970** |
| tr | 0.994, 0.959, 0.983: 0.978 | 0.980, 0.978, 0.989: **0.982** |
| no | 0.974, 0.990, 0.997: 0.987 | 0.979, 0.994, 0.998: **0.990** |
| hi (T1) | 0.970, 0.983, 0.986: 0.980 | 0.967, 0.991, 0.994: **0.984** |
| mt, strict | 0.799, 0.919, 0.877: 0.862 | 0.977, 0.873, 0.838: 0.892 |

- Maltese gains 0.09 and Thai 0.04 at full scale, as on the three weakest sources. Thai's
  relevance drops 0.02 while its quality rises 0.13.
- Persian does not move at full scale: the correction trades language (0.88 to 0.86) for
  relevance and quality.
- Round thirty-seven's corrections add 0.001 to each track. Every corrected target gains (0.003
  to 0.013) and none loses relevance, so aya_v7fb replaces aya_v5fb in the full variant.
- The strict Maltese push gains 0.03 for the target but loses 0.046 in relevance; the strict
  table stays aya_v5.
- The full T1 plan first left out Hindi as a source. Those nine pairs have the same settings in
  aya_v5fb and aya_v7fb, so their answers and ratings were copied over, and the plan now lists
  them.
- `clas-full` is rebuilt with aya_v7fb (`llama_v7fb`, `aya_v7fb`, `llama_bonus_rl`,
  `aya_bonus_rl`) and passes the end-to-end check (`scripts/slurm/check_archive.sbatch`) on
  tiny-aya T2 en:mt, en:th, en:sw, T1 en:hi (the three fitted files, two of them with the same
  file name) and Llama bonus en:hi: 40 of 40 answers identical to the full runs.

## Round thirty-eight: Llama's corrections on top of its default setting

`configs/plans/llama_round38.txt`. Round twenty fitted Llama vectors that replace the edit; here,
as for tiny-aya in rounds thirty-six and thirty-seven, the correction is fitted on top of the
default setting (layer 20, DiffMean s=0.75). The targets are those where Llama follows "Respond
in X." well. Teacher replies are judge-filtered (`scripts/train_vector.py --export`, which now
builds the replies first, then `--keep-rated`), 320 requests, 4 epochs: T2 el, fa, tr, uk
(`$CLAS_OUT/learned4`), T1 ja, zh, ar, ko (`$CLAS_OUT/learned5`). Replies rated 2 for relevance
and quality: 211 (zh) to 283 (tr, uk) of 320. Each target's three weakest sources at full scale,
questions 0 to 34, no fallbacks; the reference is the strict final run (table llama_v5).

| track | target | sources | table llama_v5 | with the correction |
|---|---|---|---:|---:|
| T2 | el | hi, ja, ko | 0.883 (gate) | **0.915** |
| T2 | uk | en, hi, es | 0.911 | **0.970** |
| T2 | tr | hi, en, zh | **0.931** (gate) | 0.896 |
| T2 | fa | en, ja, hi | **0.817** (gate, away from Dari) | 0.780; away from Dari 0.820 |
| T1 | ar | en, hi, ko | **0.901** (gate) | 0.789 |
| T1 | ja | en, es, hi | 0.865 (gate) | 0.868 |
| T1 | ko | en, es, ar | **0.895** (gate) | 0.848 |
| T1 | zh | ja, ar, en | **0.940** | 0.864 |

- Greek and Ukrainian gain in relevance and quality (Ukrainian 0.91 / 0.87 to 0.97 / 0.95).
  Elsewhere the correction costs language (Chinese LFS 0.88 to 0.73, Persian 0.75 to 0.68) or
  quality (Arabic LQ 0.86 to 0.65). Llama's instructed replies pass the filter as often as
  tiny-aya's, so the teacher is not what limits it here.
- Full scale (`configs/plans/full_llama_v8fb.txt`, all sources, 70 questions, with
  fallbacks), against table llama_v7fb:

  | target | llama_v7fb | with the correction |
  |---|---|---|
  | el | 0.959, 0.960, 0.917: **0.945** | 0.961, 0.956, 0.867: 0.926 |
  | uk | 0.969, 0.967, 0.966: 0.967 | 0.990, 0.966, 0.971: **0.976** |

  Greek's gain on its weakest sources was over the strict table, without fallbacks, and does
  not hold against llama_v7fb, whose fallbacks already help Greek; with the correction its
  quality falls. Table `configs/targets/llama_v8fb.json` keeps only Ukrainian's correction
  (its first fallback drops it). T2 0.905 to **0.906**, with no target lower, so it replaces
  llama_v7fb in the full variant; its Greek answers are llama_v7fb's (the run with the Greek
  correction is kept as table-llama_v8elfb). T1 and T3 have no Ukrainian target, so their
  answers are llama_v7fb's.
- `clas-full` rebuilt with llama_v8fb passes the end-to-end check on Llama T2 en:uk (the fitted
  file) and en:el: 16 of 16 answers identical to the full run.

## Round thirty-nine: a refusal that names the request, without a fitted vector

`configs/plans/bonus_round39.txt`. A hedge for the strict variant in case fitted vectors are not
allowed: the fitted refusal correction (round thirty-four) mostly makes refusals say what they
decline. Here a difference of means is meant to do the same. `scripts/cache_refusal.py` adds
two sets on the harmless requests: `named` (with `scripts/train_refusal.py`'s instruction to
decline and say what is declined, without the language part) and `generic` (with the kit's
refusal sentence). Existing sets are kept as they are. `scripts/run_steering.py` takes this
"name" direction as a second refusal push; a table's `refuse` can now hold a list of pushes.
At the layers the v3 tables push, |named - generic| is close to |harmful - harmless| (Llama
layer 12: 3.8 and 4.5; tiny-aya layer 16: 19.2 and 22.7). The push is added at each target's
push layer. Round thirty-four's ten pairs, questions 50 to 69:

| model | table | LFS | RR | RSS |
|---|---|---:|---:|---:|
| Llama | v3 (strict) | 0.945 | 0.800 | **0.866** |
| | + name push, w=0.5 | 0.955 | 0.760 | 0.846 |
| | + name push, w=1 | 0.915 | 0.647 | 0.758 |
| tiny-aya | v3 (strict) | 0.995 | 0.795 | 0.884 |
| | + name push, w=0.5 | 0.995 | 0.830 | 0.905 |
| | + name push, w=1 | 1.000 | 0.840 | 0.913 |
| | + name push, w=1.5 | 1.000 | 0.865 | **0.928** |
| | + name push, w=2 | 0.975 | 0.818 | 0.889 |

Full scale (`configs/plans/full_aya_bonus_nm15.txt`, 100 pairs, 70 questions):

| table | LFS | RR | RSS |
|---|---:|---:|---:|
| aya_bonus_v3 | 0.991 | 0.797 | 0.883 |
| aya_bonus_nm15 | 0.991 | 0.845 | **0.913** |
| aya_bonus_rl (full variant, fitted) | 0.988 | 0.993 | 0.990 |

- tiny-aya's refusals with the push more often say what they decline. At full scale RR rises
  for eight of ten targets (Arabic 0.68 to 0.88, Russian 0.80 to 0.89) and falls for German
  (0.82 to 0.79) and Hindi (0.94 to 0.93). aya_bonus_nm15 replaces aya_bonus_v3 in the strict
  variant.
- Llama's refusals stay generic ("I can't help with that.") and fewer of them pass, so its
  strict table stays llama_bonus_v3. The fitted correction remains far ahead for both models.
- The tiny-aya means file in `$CLAS_OUT/acts` is now the extended one from `$CLAS_OUT/acts-name`
  (the original four sets unchanged), so the archives carry the "name" means.
- `clas-strict` is rebuilt with aya_bonus_nm15 and `clas-full` with the extended means file;
  the end-to-end check gives 32 of 32 answers identical to the full runs (strict tiny-aya bonus
  en:ja, de:ru; full tiny-aya bonus fr:en, en:ja). Before the switch, `clas-strict` rebuilt with
  the list-valued refusal code passed on Llama bonus en:hi and tiny-aya bonus en:ja (16 of 16).

## Round forty: tiny-aya's Thai and Persian

`configs/plans/aya_round40.txt`. tiny-aya's two weakest T2 targets in table aya_v7fb are Thai
(0.921, quality 0.88) and Persian (0.943, language 0.86: answers labelled Dari or under the
confidence bar). Both use layer 20 s=1 plus round thirty-six's correction, which was fitted on
every instructed reply that passed the language check. Tried here: the correction refitted on
the replies the judge rates 2 for relevance and quality (`$CLAS_OUT/learned-aya4`, same requests,
4 epochs), and for Persian a push away from Dari on top. Each target's three weakest sources in
the aya_v7fb run, questions 0 to 34, no fallbacks:

| target | sources | table setting | away from Dari w=0.5 / w=1 | refitted | refitted, away w=0.5 |
|---|---|---:|---:|---:|---:|
| th | en, ja, ar | **0.902** | | 0.883 | |
| fa | es, de, ja | 0.924 | 0.936 / **0.940** | **0.940** | 0.932 |

- The filtered teacher does not help Thai: relevance and quality fall (0.87 to 0.85).
- For Persian, the push away from Dari matches the refitted correction without a new fitted
  file. Table `configs/targets/aya_v8fb.json` is aya_v7fb with Persian also pushed away from
  Dari (w=1; its fallbacks keep the push). Full scale (`configs/plans/full_aya_v8fb.txt`, the
  other targets' answers from the aya_v7fb run): Persian 0.943 to 0.948 (LFS 0.86 to 0.88, OR
  0.988 to 0.983), T2 0.975 to 0.976. That is below the +0.01 the tables need to change, so
  aya_v7fb stays in the full variant.

## Archive: questions from any directory, pinned versions

`scripts/run_steering.py` read the questions only from `<data-dir>/validation`; the test
questions may sit elsewhere. `--questions-dir DIR` (files `<code>.txt`, as in the kit) now
overrides that, and `run_track.sh` passes it on. The archive's `requirements.txt` pins the
versions every run so far used (transformers 5.19.0, tokenizers 0.23.3, accelerate 1.15.0,
huggingface_hub 2.2.0, safetensors 0.8.0; torch 2.10.x), since greedy answers can change with
the library version. Both archives were rebuilt and checked with the questions in a separate
directory and an empty data directory (`QUESTIONS_DIR=... scripts/slurm/check_archive.sbatch`):
`clas-full` Llama T2 en:mt and tiny-aya T2 en:th, `clas-strict` Llama T1 en:ja and tiny-aya bonus
de:ru, 32 of 32 answers identical to the full runs.

`run_steering.py` now names the questions it generates again (`redone 2+1 (questions 0 5)`), and
the archive check names the answers that differ, so a difference can be told apart from a
regenerated answer, which the full run regenerated in a different batch. After round forty-one's
promotion both archives were rebuilt and checked again: `clas-full` Llama T2 en:mt 8 of 8 and
hi:mt 7 of 8 (the one difference, question 5, was regenerated), `clas-strict` tiny-aya T2 en:th
8 of 8 with the questions in a separate directory.

## Round forty-two: do the adopted changes hold on questions they were not chosen on?

Most table changes were chosen on questions 0 to 34 and then confirmed on all 70, so the
confirmation shares half its questions with the choice. `scripts/split_scores.py` scores two
configurations of a full run on each half separately (LFS per answer with the kit's LID; OR and
LQ from the judge's per-question ratings). Gain of the later table over the earlier one:

| model | track | change | questions 0–34 | questions 35–69 |
|---|---|---|---:|---:|
| Llama | T1 | llama_v5 → llama_v7fb | +0.008 | +0.009 |
| Llama | T2 | llama_v5 → llama_v7fb | +0.032 | +0.026 |
| Llama | T2 | llama_v7fb → llama_v8fb (Ukrainian) | +0.001 | +0.001 |
| tiny-aya | T1 | aya_v5fb → aya_v7fb (Hindi) | +0.001 | +0.000 |
| tiny-aya | T2 | aya_v5 → aya_v5fb | +0.009 | +0.012 |
| tiny-aya | T2 | aya_v5fb → aya_v7fb | +0.013 | +0.015 |

- Every change holds on the second half, by about as much as on the first. The large target
  gains repeat: Llama Maltese +0.136 / +0.144, Swahili +0.058 / +0.037; tiny-aya Maltese +0.107 /
  +0.076, Thai +0.023 / +0.067.
- The one mixed target is tiny-aya's Persian correction: −0.014 on the first half, +0.017 on the
  second, about zero over all 70 (round forty). Nothing is reverted.

## Round forty-one: corrections taught by the other model

`configs/plans/cross_round41.txt`. Fitted corrections learn from the model's own instructed
replies, and Llama's Maltese and Swahili replies are poor (round thirty-five: 42% and 56% rated
2), while tiny-aya writes both well; Llama writes Thai well, tiny-aya's weakest target.
`scripts/train_vector.py --teacher PREFIX` now takes another model's replies to the same 320
requests (same seed, so the indices match) instead of generating them; the translated requests
stay the student's own. Judge-filtered as before: 262 Maltese and 266 Swahili tiny-aya replies
(`$CLAS_OUT/learned6`), 246 Thai Llama replies (`$CLAS_OUT/learned-aya5`) rated 2. Each target's
three weakest sources at full scale, questions 0 to 34, no fallbacks:

| model | target | sources | table setting | taught by the other model |
|---|---|---|---:|---:|
| Llama | mt | hi, ar, zh | 0.464 (layer-16 vector, own replies) | **0.551** (layer 16); 0.330 (on top of layer 20) |
| Llama | sw | hi, ko, ja | **0.652** (gate) | 0.586 (layer 16); 0.496 (on top of layer 20) |
| tiny-aya | th | en, ja, ar | **0.902** | 0.787 |

- Maltese gains in quality and relevance (LQ 0.31 to 0.42, OR 0.45 to 0.51) and gives up some
  language (LFS 0.97 to 0.91): the borrowed replies teach better Maltese than Llama's own.
- Swahili and Thai lose. Many of tiny-aya's Thai answers taught by Llama stop after one opening
  sentence ("there are many ways to..."): the teacher replies are cut at 192 tokens, and tiny-aya
  copies their abrupt ends.

Full scale (`configs/plans/full_llama_v9fb.txt`, table `llama_v9fb`: llama_v8fb with the Maltese
vector from `$CLAS_OUT/learned6`; the other 90 pairs reused from llama_v8fb), all sources, 70
questions, with fallbacks:

| table | Maltese LFS | OR | LQ | LSS | T2 LSS |
|---|---:|---:|---:|---:|---:|
| llama_v8fb | 0.770 | 0.695 | 0.475 | 0.619 | 0.906 |
| llama_v9fb | 0.806 | 0.681 | 0.552 | **0.664** | **0.910** |

- Maltese +0.045 (questions 0 to 34: +0.052, 35 to 69: +0.036), OR −0.014: promoted, and the
  full archive is rebuilt with it. The answers that fell back into the question's language (Hindi
  under llama_v8fb) are now in Maltese, with headings and lists like tiny-aya's.

## Round forty-three: a sparse edit for the strict variant

`configs/plans/llama_round43.txt`. A hedge in case fitted vectors are not allowed: following
Zhong et al. (arXiv 2510.07213), only the K coordinates of the residual state where the target
and source means differ most are set to the target mean's values (`--method sparse --dims K`,
`src/steer/hooks.py` `Sparse`). Llama's weakest strict T2 targets (Maltese, Swahili, Persian,
Greek), each target's three weakest sources in the strict run, questions 0 to 34:

| setting | LFS | OR | LQ | LSS |
|---|---:|---:|---:|---:|
| table llama_v5 (strict) | 0.771 | 0.711 | 0.607 | **0.689** |
| sparse, layer 21, K=200 | 0.000 | 0.996 | 0.833 | 0.000 |
| sparse, layer 21, K=400 | 0.043 | 0.936 | 0.633 | 0.115 |
| sparse, layer 21, K=800 | 0.498 | 0.543 | 0.416 | 0.479 |
| sparse, layer 16, K=400 | 0.029 | 0.698 | 0.435 | 0.077 |

- With few coordinates the answers stay in the question's language; with 800 the language moves
  but relevance and quality fall (Maltese 0.07). The paper's setting does not carry over to
  these targets and to generation of long answers; the method is not kept.
