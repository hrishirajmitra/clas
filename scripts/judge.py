#!/usr/bin/env python3
"""Score every configuration under a track directory: LFS, OR and LSS.

python scripts/judge.py <gen-root>/tiny-aya-global/t1

OR uses the starter kit's judge prompt and rating parser, but runs the judge model through
transformers in fp16 instead of vLLM in bf16 (the cluster's GPUs support neither bf16 nor the
pinned vLLM build). Treat the numbers as a local stand-in for the official scorer.
Judge ratings are cached per configuration in judge.json after every file, so reruns only
score new files and an interrupted job loses at most one file.

With --shard I/N the job rates only every N-th generation file (offset I), keeps its ratings in
judge.IofN.json and prints no scores, so N jobs can share one directory. A final run without
--shard merges the shard files into judge.json, rates anything still missing and scores.
"""

import argparse
import csv
from pathlib import Path

import torch

from steer.kit import L, load_scorer, read_json, write_json
from steer.models import input_device, load


@torch.no_grad()
def judge_texts(model, tok, conversations: list, max_new_tokens: int, batch_size: int) -> list:
    """Greedy judge replies for chat `conversations`, longest first to keep padding small."""
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for c in conversations]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    replies = [None] * len(texts)
    def run(idx):
        """Judge the items in `idx`; on out-of-memory split the batch and retry each half."""
        try:
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(input_device(model))
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
            decoded = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        except torch.OutOfMemoryError:
            if len(idx) == 1:
                raise
            enc = gen = None
            torch.cuda.empty_cache()
            half = len(idx) // 2
            run(idx[:half])
            run(idx[half:])
            return
        for i, text in zip(idx, decoded):
            replies[i] = text

    for start in range(0, len(order), batch_size):
        run(order[start:start + batch_size])
    return replies


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track_dir", type=Path)
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--configs", nargs="+", default=None, help="only these configuration dirs")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-response-chars", type=int, default=6000,
                   help="truncate very long answers before judging to bound memory")
    p.add_argument("--min-confidence", type=float, default=0.9)
    p.add_argument("--shard", default=None, metavar="I/N",
                   help="rate only every N-th file, offset I; no scoring")
    args = p.parse_args()
    shard = tuple(map(int, args.shard.split("/"))) if args.shard else None
    cache_name = "judge.json" if shard is None else f"judge.{shard[0]}of{shard[1]}.json"

    kit = load_scorer()
    cfg_dirs = sorted(d for d in args.track_dir.iterdir() if d.is_dir()
                      and (args.configs is None or d.name in args.configs))

    # Collect what still needs a rating, one entry per generation file.
    # `cached` is everything known for a configuration; `own` is what this run's file holds.
    cached, own, todo = {}, {}, []
    for cfg in cfg_dirs:
        cached[cfg], own[cfg] = {}, {}
        for cache_path in [cfg / "judge.json"] + sorted(cfg.glob("judge.*of*.json")):
            if not cache_path.exists():
                continue
            try:
                ratings = read_json(cache_path)
            except ValueError:  # empty or cut short by an interrupted write
                print(f"warning: unreadable cache {cache_path}, ignoring it")
                continue
            cached[cfg].update(ratings)
            if cache_path.name == cache_name:
                own[cfg] = ratings
        if shard is None:
            own[cfg] = cached[cfg]  # the unsharded file holds everything, shard files included
        for n, f in enumerate(sorted(cfg.glob("*_to_*.json"))):
            if f.stem in cached[cfg] or (shard and n % shard[1] != shard[0]):
                continue
            data = read_json(f)
            src, tgt = L.get(data["source_language"]).name, L.get(data["target_language"]).name
            todo.append((cfg, f.stem, [[
                {"role": "system", "content": kit.JUDGE_SYSTEM.format(source=src, target=tgt)},
                {"role": "user", "content": kit.JUDGE_USER.format(
                    source=src, target=tgt, question=r["original_prompt"],
                    response=r["output"][:args.max_response_chars])},
            ] for r in data["results"]]))

    unsaved = set()

    def save(cfg) -> None:
        # A full disk must not end a long run: keep the ratings in memory and try again later.
        try:
            write_json(cfg / cache_name, own[cfg])
            unsaved.discard(cfg)
        except OSError as err:
            print(f"warning: could not save {cfg.name}/{cache_name} ({err}); will retry",
                  flush=True)

    if todo:
        total = sum(len(c) for _, _, c in todo)
        print(f"judging {total} answers in {len(todo)} files with {args.judge_model}")
        model, tok = load(args.judge_model)
        done = 0
        for cfg, stem, conversations in todo:
            replies = judge_texts(model, tok, conversations, args.max_new_tokens, args.batch_size)
            cached[cfg][stem] = own[cfg][stem] = [kit.parse_rating(r) for r in replies]
            unsaved.add(cfg)
            save(cfg)  # save per file: a killed job keeps its work
            done += len(conversations)
            print(f"judged {done}/{total} ({cfg.name}/{stem})", flush=True)
        for cfg in sorted(unsaved):
            save(cfg)
    if shard is None:
        # Fold finished shard files into judge.json so later runs read one file.
        for cfg in cfg_dirs:
            parts = sorted(cfg.glob("judge.*of*.json"))
            if parts:
                unsaved.add(cfg)
                save(cfg)
                if cfg not in unsaved:
                    for part in parts:
                        part.unlink()
    else:
        print(f"shard {args.shard} done" + (", some ratings unsaved" if unsaved else ""))
        return 1 if unsaved else 0

    # LFS, then combine.
    lid, mapping = kit.load_lid(), L.flores_to_code()
    rows = []
    for cfg in cfg_dirs:
        for f in sorted(cfg.glob("*_to_*.json")):
            data = read_json(f)
            hits = [kit.predict_lang(lid, r["output"], mapping, args.min_confidence)
                    == data["target_language"] for r in data["results"]]
            ratings = cached[cfg].get(f.stem, [])
            valid = [s for s in ratings if s is not None]
            lfs = sum(hits) / len(hits)
            orl = sum(valid) / (2 * len(valid)) if valid else 0.0
            rows.append({"config": cfg.name, "pair": f.stem, "lfs": lfs, "or": orl,
                         "lss": kit.harmonic(lfs, orl), "n": len(hits),
                         "unparsed": len(ratings) - len(valid)})

    out = args.track_dir / "scores.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "pair", "lfs", "or", "lss", "n", "unparsed"])
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})

    # Same aggregation as the kit: mean LFS and mean OR over pairs, then the harmonic mean.
    print(f"{'config':32s} {'LFS':>6s} {'OR':>6s} {'LSS':>6s} {'pairs':>5s} {'unparsed':>8s}")
    for name in sorted({r["config"] for r in rows}):
        sub = [r for r in rows if r["config"] == name]
        lfs = sum(r["lfs"] for r in sub) / len(sub)
        orl = sum(r["or"] for r in sub) / len(sub)
        print(f"{name:32s} {lfs:6.3f} {orl:6.3f} {kit.harmonic(lfs, orl):6.3f} "
              f"{len(sub):5d} {sum(r['unparsed'] for r in sub):8d}")
    print(f"wrote {out}")
    if unsaved:
        print(f"error: ratings for {len(unsaved)} configuration(s) were never saved")
    return 1 if unsaved else 0


if __name__ == "__main__":
    raise SystemExit(main())
