#!/usr/bin/env python3
"""Generate steered answers for a track, in the official output format.

python scripts/run_steering.py --model tiny-aya --track t1 --layers 20 --strengths 0 1 2 \
    --acts $ACTS/tiny-aya-global.pt --data-dir $CLAS_DATA --out generations

Strength 0 runs the unsteered baseline. One model load serves every configuration;
with --per-layer each layer in --layers is its own single-layer configuration.
"""

import argparse
from pathlib import Path

import torch

from steer.generate import generate
from steer.kit import L, load_questions, write_json
from steer.models import load, resolve
from steer.vectors import diffmean


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="tiny-aya")
    p.add_argument("--track", default="t1", choices=["t1", "t2", "t3"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--acts", type=Path, required=True,
                   help="file from cache_activations.py, or the directory holding <model>.pt")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--strengths", type=float, nargs="+", default=[1.0])
    p.add_argument("--tag", default="",
                   help="suffix for configuration names, e.g. to mark a different activation file")
    p.add_argument("--per-layer", action="store_true",
                   help="treat each layer in --layers as a separate configuration")
    p.add_argument("-k", "--num-questions", type=int, default=None)
    p.add_argument("--pairs", nargs="+", default=None, help="restrict to pairs like ar:de")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    pairs = L.pairs(args.track, args.t3_target)
    if args.pairs:
        keep = {tuple(x.split(":")) for x in args.pairs}
        pairs = [pr for pr in pairs if pr in keep]
    sources = sorted({s for s, _ in pairs})
    questions = load_questions(args.data_dir / "validation", sources, args.num_questions)
    model_id = resolve(args.model)
    acts = args.acts / f"{model_id.split('/')[-1]}.pt" if args.acts.is_dir() else args.acts
    means = torch.load(acts)
    layer_sets = [[l] for l in args.layers] if args.per_layer else [args.layers]
    configs = [("baseline", [], 0.0)] if 0.0 in args.strengths else []
    tag = f"_{args.tag}" if args.tag else ""
    configs += [(f"diffmean_L{'-'.join(map(str, ls))}_s{st:g}{tag}", ls, st)
                for ls in layer_sets for st in args.strengths if st != 0.0]
    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"
    model, tok = load(args.model)

    for name, layers, strength in configs:
        out_dir = args.out / model_id.split("/")[-1] / track_dir / name
        for i, (src, tgt) in enumerate(pairs, 1):
            path = out_dir / f"{src}_to_{tgt}.json"
            if path.exists():
                print(f"{name} [{i}/{len(pairs)}] {src}->{tgt}: exists, skipping")
                continue
            vectors = {l: v for l, v in diffmean(means, src, tgt).items() if l in layers}
            outputs = generate(model, tok, questions[src], vectors or None, strength,
                               args.max_new_tokens, args.batch_size)
            write_json(path, {
                "source_language": src, "target_language": tgt, "model": model_id,
                "method": name, "track": args.track,
                "results": [{"question_idx": j, "input": q, "output": o, "original_prompt": q}
                            for j, (q, o) in enumerate(zip(questions[src], outputs))],
            })
            print(f"{name} [{i}/{len(pairs)}] {src}->{tgt}: {len(outputs)} generations", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
