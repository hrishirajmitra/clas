#!/usr/bin/env python3
"""Cache mean activations of the model's own replies, with and without a language instruction.

python scripts/cache_instruction.py --model llama --data-dir $CLAS_DATA --out $ACTS -k 30
Writes two files in the format of cache_activations.py:
  <out>/<model>-instr.pt   {code: mean state while replying in `code` because the prompt asked}
  <out>/<model>-plain.pt   {code: mean state while replying to a plain question written in `code`}

The instruction ("Respond in X.", the starter kit's wording) is used here, offline, to find out
what the model's activations look like when it answers in a language of its own accord. Nothing
is added to the prompt when steering: the difference of these means is applied inside the model.
Questions come from the validation set; use --first-question and -k to keep the rest unseen.
"""

import argparse
from pathlib import Path

import torch

from steer.kit import L, load_questions
from steer.models import load, resolve
from steer.vectors import generation_means


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="tiny-aya")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--langs", nargs="+", default=L.TRACK_LANGS)
    p.add_argument("-k", "--num-questions", type=int, default=30)
    p.add_argument("--first-question", type=int, default=0)
    p.add_argument("--sources-per-question", type=int, default=2,
                   help="instructed runs: how many question languages to pair with each question")
    p.add_argument("--new-tokens", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--tag", default="", help="suffix added to both output file names")
    args = p.parse_args()

    first, last = args.first_question, args.first_question + args.num_questions
    questions = {code: qs[first:] for code, qs in
                 load_questions(args.data_dir / "validation", args.langs, last).items()}
    model, tok = load(args.model)
    plain, instructed = {}, {}
    for code in args.langs:
        plain[code] = generation_means(model, tok, questions[code], args.new_tokens,
                                       args.batch_size)
        # Questions in other languages, rotating through them, each followed by the instruction.
        others = [c for c in args.langs if c != code]
        prompts = [f"{questions[others[(i * args.sources_per_question + j) % len(others)]][i]}"
                   f"\n{L.get(code).instruction}"
                   for i in range(len(questions[code])) for j in range(args.sources_per_question)]
        instructed[code] = generation_means(model, tok, prompts, args.new_tokens, args.batch_size)
        for name, means in (("plain", plain), ("instructed", instructed)):
            if not torch.isfinite(means[code]).all():
                raise FloatingPointError(f"non-finite {name} activations for {code}")
        print(f"{code}: {len(questions[code])} plain and {len(prompts)} instructed replies",
              flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = resolve(args.model).split("/")[-1]
    tag = f"-{args.tag}" if args.tag else ""
    for kind, means in (("instr", instructed), ("plain", plain)):
        path = args.out / f"{stem}-{kind}{tag}.pt"
        torch.save(means, path)
        print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
