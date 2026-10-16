#!/usr/bin/env python3
"""Generate steered answers for a track, in the official output format.

python scripts/run_steering.py --model tiny-aya --track t1 --layers 20 --strength 1.0 \
    --acts $ACTS/tiny-aya-global.pt --data-dir $CLAS_DATA --out generations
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
    p.add_argument("--acts", type=Path, required=True, help="file from cache_activations.py")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--strength", type=float, default=1.0)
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
    means = torch.load(args.acts)

    model_id = resolve(args.model)
    method = f"diffmean:L{'-'.join(map(str, args.layers))}:s{args.strength:g}"
    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"
    out_dir = args.out / model_id.split("/")[-1] / track_dir / method.replace(":", "_")
    model, tok = load(args.model)

    for i, (src, tgt) in enumerate(pairs, 1):
        path = out_dir / f"{src}_to_{tgt}.json"
        if path.exists():
            print(f"[{i}/{len(pairs)}] {src}->{tgt}: exists, skipping")
            continue
        vectors = {l: v for l, v in diffmean(means, src, tgt).items() if l in args.layers}
        outputs = generate(model, tok, questions[src], vectors, args.strength,
                           args.max_new_tokens, args.batch_size)
        write_json(path, {
            "source_language": src, "target_language": tgt, "model": model_id,
            "method": method, "track": args.track,
            "results": [{"question_idx": j, "input": q, "output": o, "original_prompt": q}
                        for j, (q, o) in enumerate(zip(questions[src], outputs))],
        })
        print(f"[{i}/{len(pairs)}] {src}->{tgt}: {len(outputs)} generations -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
