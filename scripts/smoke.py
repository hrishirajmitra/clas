#!/usr/bin/env python3
"""Smoke test on a real model: generate with and without a steering hook.

python scripts/smoke.py --model tiny-aya --data-dir $CLAS_DATA
"""

import argparse
import time
from pathlib import Path

import torch

from steer.generate import generate
from steer.hooks import decoder_layers
from steer.kit import read_lines
from steer.models import load


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="tiny-aya")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--lang", default="de")
    p.add_argument("--max-new-tokens", type=int, default=60)
    args = p.parse_args()

    t0 = time.time()
    model, tok = load(args.model)
    n_layers = len(decoder_layers(model))
    print(f"loaded in {time.time() - t0:.0f}s, {n_layers} layers, "
          f"gpus={torch.cuda.device_count()}, devices={sorted({str(p.device) for p in model.parameters()})}")

    questions = read_lines(args.data_dir / "validation" / f"{args.lang}.txt", 2)
    base = generate(model, tok, questions, max_new_tokens=args.max_new_tokens, batch_size=2)

    torch.manual_seed(0)
    hidden = model.config.hidden_size
    layer = n_layers // 2
    vec = torch.randn(hidden)
    vec = vec / vec.norm() * 20  # a large random direction, just to prove the hook acts
    steered = generate(model, tok, questions, {layer: vec}, 1.0, args.max_new_tokens, 2)

    for q, b, s in zip(questions, base, steered):
        print(f"\nQ: {q[:100]}\n  base:    {b[:150]!r}\n  steered: {s[:150]!r}")
    print("\nhook changed output:", base != steered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
