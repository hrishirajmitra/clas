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
