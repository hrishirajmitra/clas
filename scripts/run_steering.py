#!/usr/bin/env python3
"""Generate steered answers for a track, in the official output format.

python scripts/run_steering.py --model tiny-aya --track t1 --layers 20 --strengths 0 1 2 \
    --acts $ACTS/tiny-aya-global.pt --data-dir $CLAS_DATA --out generations

Strength 0 runs the unsteered baseline. One model load serves every configuration;
with --per-layer each layer in --layers is its own single-layer configuration.

Methods: "diffmean" adds (target mean - source mean); "clamp" moves the state's coordinates
inside the language subspace toward the target language's (source-agnostic).
Schedule: --prompt-mode and --steps restrict where and for how long the edit is applied.
"""

import argparse
from pathlib import Path

import torch

from steer.generate import generate
from steer.kit import L, load_questions, write_json
from steer.models import load, resolve
from steer.hooks import Add, Clamp
from steer.vectors import clamp_target, diffmean, language_subspace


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
    p.add_argument("--method", default="diffmean", choices=["diffmean", "clamp"])
    p.add_argument("--rank", type=int, default=None,
                   help="clamp: number of language-subspace directions (default: all)")
    p.add_argument("--prompt-mode", default="all", choices=["all", "last", "none"],
                   help="which prompt positions are edited")
    p.add_argument("--steps", type=int, default=None,
                   help="edit only the first N forward passes (prompt pass included)")
    p.add_argument("--per-layer", action="store_true",
                   help="treat each layer in --layers as a separate configuration")
    p.add_argument("-k", "--num-questions", type=int, default=None)
    p.add_argument("--pairs", nargs="+", default=None, help="restrict to pairs like ar:de")
    p.add_argument("--shard", default=None,
                   help="i/n: keep the i-th of n slices of the source languages (for array jobs)")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    pairs = L.pairs(args.track, args.t3_target)
    if args.pairs:
        keep = {tuple(x.split(":")) for x in args.pairs}
        pairs = [pr for pr in pairs if pr in keep]
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        mine = set(sorted({s for s, _ in pairs})[i::n])
        pairs = [pr for pr in pairs if pr[0] in mine]
    sources = sorted({s for s, _ in pairs})
    questions = load_questions(args.data_dir / "validation", sources, args.num_questions)
    model_id = resolve(args.model)
    acts = args.acts / f"{model_id.split('/')[-1]}.pt" if args.acts.is_dir() else args.acts
    means = torch.load(acts)
    layer_sets = [[l] for l in args.layers] if args.per_layer else [args.layers]
    configs = [("baseline", [], 0.0)] if 0.0 in args.strengths else []
    suffix = ("" if args.rank is None else f"_r{args.rank}") \
        + ("" if args.prompt_mode == "all" else f"_p{args.prompt_mode}") \
        + ("" if args.steps is None else f"_n{args.steps}") \
        + (f"_{args.tag}" if args.tag else "")
    configs += [(f"{args.method}_L{'-'.join(map(str, ls))}_s{st:g}{suffix}", ls, st)
                for ls in layer_sets for st in args.strengths if st != 0.0]
    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"
    model, tok = load(args.model)
    subspaces = {}  # layer -> (basis, centre), built once per layer for the clamp method

    def edits_for(src, tgt, layers, strength):
        if args.method == "diffmean":
            delta = diffmean(means, src, tgt)
            return {l: Add(delta[l], strength) for l in layers}
        out = {}
        for l in layers:
            if l not in subspaces:
                subspaces[l] = language_subspace(means, l, args.rank)
            basis, centre = subspaces[l]
            out[l] = Clamp(basis, centre, clamp_target(means, tgt, l, basis, centre), strength)
        return out

    for name, layers, strength in configs:
        out_dir = args.out / model_id.split("/")[-1] / track_dir / name
        for i, (src, tgt) in enumerate(pairs, 1):
            path = out_dir / f"{src}_to_{tgt}.json"
            if path.exists():
                print(f"{name} [{i}/{len(pairs)}] {src}->{tgt}: exists, skipping")
                continue
            outputs = generate(model, tok, questions[src], max_new_tokens=args.max_new_tokens,
                               batch_size=args.batch_size,
                               edits=edits_for(src, tgt, layers, strength) or None,
                               prompt=args.prompt_mode, steps=args.steps)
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
