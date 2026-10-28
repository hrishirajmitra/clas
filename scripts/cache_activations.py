#!/usr/bin/env python3
"""Cache mean per-layer activations for each language (FLORES+ sentences).

python scripts/cache_activations.py --model tiny-aya --data-dir $CLAS_DATA
Writes one file: <out>/<model>[-<tag>].pt  ({code: (n_layers, hidden) tensor, ...}).

With --context answer each sentence is measured as the assistant's reply in a chat whose user
turn is a different sentence in another language, and only the reply's tokens are averaged.
That is the situation steering acts in: a prompt in one language, an answer in another.
"""

import argparse
from pathlib import Path

import torch

from steer.kit import L, read_lines
from steer.models import load, resolve
from steer.vectors import mean_activations, mean_answer_activations


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="tiny-aya")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--langs", nargs="+", default=L.TRACK_LANGS)
    p.add_argument("-k", "--num-sentences", type=int, default=500,
                   help="sentences per language (FLORES dev+devtest has 2009)")
    p.add_argument("--skip-first", action="store_true",
                   help="leave the first (BOS) token of each sentence out of the mean")
    p.add_argument("--context", default="text", choices=["text", "answer"],
                   help="measure bare sentences, or sentences placed as chat replies")
    p.add_argument("--tag", default="", help="suffix for the output file name")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=128)
    args = p.parse_args()

    model, tok = load(args.model)
    tok.padding_side = "right"
    means = {}
    corpus = {code: read_lines(args.data_dir / "train" / f"{code}.txt", args.num_sentences)
              for code in args.langs}
    for code in args.langs:
        texts = corpus[code]
        if args.context == "answer":
            # User turn: the next sentence (so not a translation of the reply), in a language
            # that rotates through all the others.
            others = [c for c in args.langs if c != code]
            prompts = [corpus[others[i % len(others)]][(i + 1) % len(texts)]
                       for i in range(len(texts))]
            means[code] = mean_answer_activations(model, tok, prompts, texts, args.batch_size,
                                                  args.max_length)
        else:
            means[code] = mean_activations(model, tok, texts, args.batch_size, args.max_length,
                                            args.skip_first)
        if not torch.isfinite(means[code]).all():
            raise FloatingPointError(f"non-finite activations for {code}; check dtype overflow")
        print(f"{code}: {len(texts)} sentences, shape {tuple(means[code].shape)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    if args.skip_first and tok.bos_token_id is None:
        print("warning: tokenizer has no BOS token; --skip-first drops an ordinary token")
    name = resolve(args.model).split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    path = args.out / f"{name}.pt"
    torch.save(means, path)
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
