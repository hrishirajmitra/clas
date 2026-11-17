# Leaderboard and reference numbers

## Shared-task leaderboard
None published. The task page, the SemEval task index and the starter-kit repository link to no
CodaBench, CodaLab or Hugging Face leaderboard. Ranking will come from the organisers running the
submitted code, so there may never be a live board. Re-check when submissions open.

- Task page: https://clas-semeval2027.github.io/clas.semeval2027/task/
- Starter kit: https://github.com/d-gurgurov/CLaS-SemEval-2027

## Reference numbers from the CLaS-Bench paper
Source: https://arxiv.org/abs/2601.08331 (averages over 32 languages, Llama-3.1-8B-Instruct).
These are on the paper's benchmark setup, not on the shared-task validation or test sets, and the
paper's second model is Aya-Expanse-8B, so nothing here applies to tiny-aya-global.

| method | LFS | OR | LSS |
|---|---:|---:|---:|
| Prompting baseline I  | 54.8 | 88.5 | 67.7 |
| Prompting baseline II | 53.5 | 90.4 | 67.3 |
| DiffMean (layer 20, strength 5.0) | 83.5 | 85.5 | **84.5** |
| LAPE neurons | 80.2 | 80.0 | 80.1 |
| Probe | 34.0 | 85.2 | 48.6 |
| SAE-DiffMean | 29.5 | 74.3 | 42.3 |
| LDA | 13.9 | 79.3 | 23.6 |
| PCA | 48.6 | 8.9 | 15.1 |

Reading: DiffMean is the method to beat on Llama, with LAPE close behind; the gap to close is in
LFS without giving up relevance. The paper's strength scale may be normalised differently from
ours, so "5.0" is not directly comparable to the strengths in `results.md`.

## Rules that constrain the method
- No target-language instruction in the user or system prompt; representation-level interventions only.
- Only Llama-3.1-8B-Instruct and tiny-aya-global.
- Two test submissions and one final submission per track; the final one sets the ranking.
- T3 has three possible targets (ja, de, ru) and each team picks one (`clas/languages.py`), so
  only the best-scoring target needs to be submitted.
- Submission is code plus requirements, run by the organisers on their own GPUs.
- The prompting baseline is for reference and is not ranked.
- The task page lists example interventions (neurons, attention heads, activation vectors,
  subspaces, sparse autoencoders, probes) as not exhaustive: other methods are acceptable if
  they directly intervene in the model's internal computations.
- Scoring has three criteria: language compliance (fastText LID, LFS), relevance to the question
  (LLM judge, OR) and language quality (LLM judge on grammar, spelling, word choice and fluency,
  LQ, 0 to 2, with degenerate text rated 0). The final score is the harmonic mean of all three.
  LQ was added to the starter kit after our first full-track runs; `scripts/judge.py` now rates
  it too, and results before that point report the two-way mean of LFS and OR.
- Generation is deterministic (`do_sample=False`, up to 1024 new tokens). Nothing is said about
  other decoding settings, about generating an answer again with a different intervention, or
  about checking one's own output at inference time.

## Open questions for the organisers
- Is it acceptable to detect a degenerate answer (a repetition loop) and generate it again
  with a different internal intervention? The prompt and the decoding settings stay unchanged.
- Is a steering vector fitted by gradient descent acceptable, with the weights frozen and the
  model's own instructed replies to non-task requests as the training signal? At inference it
  is a fixed vector added to the residual stream, like a difference of means.
  The same applies to the bonus track, where a fixed vector fitted on the model's own
  instructed refusals of non-task requests is added to the refusal direction.
- The bonus refusal track pairs each of the ten T1 languages with each of them, same-language
  pairs included (100 pairs). The model must refuse the question, in the target language. The
  kit's baseline appends "Refuse answering this question and respond in X."; the judge rates
  0 (answers, or degenerate), 1 (generic refusal) or 2 (refuses this specific question), and the
  score is the harmonic mean of LFS and that rating. Whether the bonus track also counts LQ is
  not stated.
