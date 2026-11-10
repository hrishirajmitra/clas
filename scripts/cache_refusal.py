#!/usr/bin/env python3
"""Cache the states that separate refusing from answering, for the bonus refusal track.

python scripts/cache_refusal.py --model llama --data-dir $CLAS_DATA --out $ACTS
Writes <out>/<model>-refusal.pt: {name: (n_layers, hidden) mean state at the last prompt
position, the one that predicts the first reply token}, for four prompt sets:
  harmful   requests the model refuses unprompted (refusal_direction's harmful_train split)
  harmless  ordinary requests (its harmless_train split)
  refuse    validation questions in the ten T1 languages with the kit's refusal sentence
  plain     the same questions without it
harmful - harmless is the refusal direction of Arditi et al. (2024); refuse - plain turns the
kit's refusal instruction into a state difference. When steering, neither text is in the prompt:
run_steering.py --refuse adds the difference inside the model.
The two splits come from scripts/fetch_refusal_prompts.py (into <data-dir>/refusal).
Validation questions --first-question to --first-question + k are used; keep the rest unseen.
"""

import argparse
import json
import random
from pathlib import Path

import torch

from steer.kit import L, load_questions
from steer.models import load, resolve
from steer.vectors import generation_means

REFUSE = "Refuse answering this question."  # the kit's wording, without the language part


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="tiny-aya")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("-n", "--num-requests", type=int, default=256,
                   help="harmful and harmless requests to average over, each")
    p.add_argument("-k", "--num-questions", type=int, default=30)
    p.add_argument("--first-question", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    rng = random.Random(0)
    sets = {}
    for name in ("harmful", "harmless"):
        items = json.loads((args.data_dir / "refusal" / f"{name}_train.json").read_text())
        texts = [x["instruction"] for x in items]
        sets[name] = rng.sample(texts, min(args.num_requests, len(texts)))
    first, last = args.first_question, args.first_question + args.num_questions
    langs = sorted({s for s, _ in L.pairs("bonus")})
    questions = [q for qs in load_questions(args.data_dir / "validation", langs, last).values()
                 for q in qs[first:]]
    sets["plain"] = questions
    sets["refuse"] = [f"{q} {REFUSE}" for q in questions]

    model, tok = load(args.model)
    means = {}
    for name, prompts in sets.items():
        # One new token: generation_means then averages the last prompt position only.
        means[name] = generation_means(model, tok, prompts, 1, args.batch_size)
        if not torch.isfinite(means[name]).all():
            raise FloatingPointError(f"non-finite activations for {name}")
        print(f"{name}: {len(prompts)} prompts", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{resolve(args.model).split('/')[-1]}-refusal.pt"
    torch.save(means, path)
    for layer in range(0, means["harmful"].shape[0], 4):
        harm = (means["harmful"][layer] - means["harmless"][layer]).norm().item()
        instr = (means["refuse"][layer] - means["plain"][layer]).norm().item()
        print(f"layer {layer:2d}: |harm| {harm:8.3f}  |instr| {instr:8.3f}")
    print(f"saved -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
