# Results log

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
