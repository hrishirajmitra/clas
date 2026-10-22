#!/usr/bin/env python3
"""Compare the steering vectors implied by two activation files, layer by layer.

python scripts/compare_acts.py acts/model.pt acts/model-nobos.pt --pairs en:ru fr:ja
Prints, per layer, the mean cosine similarity between the two difference vectors and the
ratio of their norms, averaged over the language pairs. CPU only.
"""

import argparse
from pathlib import Path

import torch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--pairs", nargs="+", default=["ar:de", "fr:ja", "en:ru", "hi:es", "zh:fr", "ko:en"])
    args = p.parse_args()

    a, b = torch.load(args.a), torch.load(args.b)
    cos, ratio, norm_a = [], [], []
    for pair in args.pairs:
        src, tgt = pair.split(":")
        da, db = a[tgt] - a[src], b[tgt] - b[src]
        cos.append(torch.nn.functional.cosine_similarity(da, db, dim=1))
        ratio.append(db.norm(dim=1) / da.norm(dim=1))
        norm_a.append(da.norm(dim=1))
    cos, ratio, norm_a = (torch.stack(x).mean(dim=0) for x in (cos, ratio, norm_a))

    print(f"{args.a.name} vs {args.b.name}, {len(args.pairs)} pairs")
    print(f"{'layer':>5s} {'cosine':>7s} {'|b|/|a|':>8s} {'|a|':>8s}")
    for layer in range(cos.shape[0]):
        print(f"{layer:5d} {cos[layer]:7.3f} {ratio[layer]:8.3f} {norm_a[layer]:8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
