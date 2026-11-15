#!/usr/bin/env python3
"""Score every configuration under a track directory: LFS, OR, LQ and LSS.

python scripts/judge.py <gen-root>/tiny-aya-global/t1

OR (relevance) and LQ (language quality: grammar and fluency) use the starter kit's judge
prompts and rating parser, but run the judge model through transformers in fp16 instead of vLLM
in bf16 (the cluster's GPUs support neither bf16 nor the pinned vLLM build). Treat the numbers
as a local stand-in for the official scorer. LSS is the harmonic mean of LFS, OR and LQ, as in
the kit; LSS2 is the older two-way mean of LFS and OR, kept for comparison with earlier runs.
Ratings are cached per configuration after every file (OR in judge.json, LQ in quality.json),
so reruns only score new files and an interrupted job loses at most one file.
--judges or skips the quality judge. For the bonus refusal track (a directory named bonus) the
default is the kit's refusal judge instead (RR, cached in refusal.json), scored as RSS, the
harmonic mean of LFS and RR.

With --shard I/N the job rates only every N-th generation file (offset I), keeps its ratings in
judge.IofN.json and quality.IofN.json and prints no scores, so N jobs can share one directory.
A final run without --shard merges the shard files, rates anything still missing and scores.
An answer already rated in another configuration of the track (or of the track dirs given by
--ratings-from) with the same pair, question and text keeps that rating, so a run that reused
another run's answers (run_steering.py --reuse) only has its new answers judged.
Next to each file's ratings the cache keeps a digest of the answers they rate ("<pair>#sha"):
ratings whose digest no longer matches (the file was generated again) are treated as missing.
Ratings cached before digests were kept are trusted as they are.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from steer.kit import L, load_refusal_scorer, load_scorer, read_json, write_json
from steer.models import input_device, load

CACHE = {"or": "judge", "lq": "quality", "rr": "refusal"}  # cache file stem per judge


def harmonic(*xs: float) -> float:
    return 0.0 if min(xs) == 0 else len(xs) / sum(1 / x for x in xs)


@torch.no_grad()
def judge_texts(model, tok, conversations: list, max_new_tokens: int, batch_size: int,
                shorten=None, max_chars: int = 4000, min_chars: int = 500) -> list:
    """Greedy judge replies for chat `conversations`, longest first to keep padding small.

    `shorten(i, chars)`, if given, rebuilds conversation i with the response cut to `chars`
    characters: an item that runs out of memory on its own is retried with half the length
    (starting from `max_chars`, the cut already applied), down to `min_chars`. On these cards attention falls back to a kernel whose memory grows with
    the square of the input, and a few long answers in scripts with many tokens per character
    do not fit even one at a time."""
    def template(c):
        return tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    texts = [template(c) for c in conversations]
    chars = [None] * len(texts)  # response length each item was cut to, None if untouched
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
            enc = gen = None
            torch.cuda.empty_cache()
            if len(idx) == 1:
                i = idx[0]
                last = chars[i] or max_chars
                if shorten is None or last // 2 < min_chars:
                    raise
                chars[i] = last // 2
                texts[i] = template(shorten(i, chars[i]))
                print(f"warning: item {i} out of memory, retrying with the response cut to "
                      f"{chars[i]} characters", flush=True)
                run(idx)
                return
            half = len(idx) // 2
            run(idx[:half])
            run(idx[half:])
            return
        for i, text in zip(idx, decoded):
            replies[i] = text

    for start in range(0, len(order), batch_size):
        run(order[start:start + batch_size])
    return replies


def digest(results: list) -> str:
    """Fingerprint of a generation file's questions and answers, kept next to their ratings."""
    text = json.dumps([[r["original_prompt"], r["output"]] for r in results], ensure_ascii=False)
    return hashlib.sha1(text.encode()).hexdigest()


def current(cache: dict, stem: str, results: list) -> bool:
    """Whether the cache holds ratings for this file's present answers (see `digest`)."""
    if stem not in cache:
        return False
    sha = cache.get(f"{stem}#sha")
    return sha is None or sha == digest(results)


def read_caches(cfg: Path, k: str) -> list:
    """(path, ratings) for each readable cache file of judge `k` in a configuration dir."""
    out = []
    stem = CACHE[k]
    for path in [cfg / f"{stem}.json"] + sorted(cfg.glob(f"{stem}.*of*.json")):
        if not path.exists():
            continue
        try:
            out.append((path, read_json(path)))
        except ValueError:  # empty or cut short by an interrupted write
            print(f"warning: unreadable cache {path}, ignoring it")
    return out


def known_ratings(stems: set, dirs: list) -> dict:
    """(judge, pair stem, question, answer) -> rating, for every answer already rated in one
    of the configuration dirs `dirs`. Unparsed ratings (None) are left out, so they are retried."""
    known = {}
    for cfg in dirs:
        caches = {k: {} for k in CACHE}
        for k in CACHE:
            for _, ratings in read_caches(cfg, k):
                caches[k].update(ratings)
        for stem in stems:
            f = cfg / f"{stem}.json"
            if not f.exists() or not any(stem in caches[k] for k in CACHE):
                continue
            results = read_json(f)["results"]
            for k in CACHE:
                ratings = caches[k].get(stem)
                if not current(caches[k], stem, results) or len(ratings) != len(results):
                    continue
                for r, rating in zip(results, ratings):
                    if rating is not None:
                        known[(k, stem, r["original_prompt"], r["output"])] = rating
    return known


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track_dir", type=Path)
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--configs", nargs="+", default=None, help="only these configuration dirs")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-response-chars", type=int, default=4000,
                   help="truncate very long answers before judging to bound memory")
    p.add_argument("--min-confidence", type=float, default=0.9)
    p.add_argument("--shard", default=None, metavar="I/N",
                   help="rate only every N-th file, offset I; no scoring")
    p.add_argument("--judges", nargs="+", default=None, choices=sorted(CACHE),
                   help="default: rr for a bonus directory, or and lq otherwise")
    p.add_argument("--targets", nargs="+", default=None,
                   help="only pairs into these target languages, for rating and scoring")
    p.add_argument("--ratings-from", nargs="+", type=Path, default=[], metavar="TRACK_DIR",
                   help="other track dirs whose ratings are reused for identical answers")
    args = p.parse_args()
    shard =tuple(map(int, args.shard.split("/"))) if args.shard else None

    def cache_name(k: str) -> str:
        return f"{CACHE[k]}.json" if shard is None else f"{CACHE[k]}.{shard[0]}of{shard[1]}.json"

    bonus = args.track_dir.name == "bonus"
    kit = load_scorer()
    prompts = dict(getattr(kit, "JUDGES", None) or {"or": kit.JUDGE_SYSTEM})  # older kits: OR
    users = {k: kit.JUDGE_USER for k in prompts}
    parsers = {k: kit.parse_rating for k in prompts}
    requested = args.judges or (["rr"] if bonus else ["or", "lq"])
    if "rr" in requested:
        rkit = load_refusal_scorer()
        prompts["rr"], users["rr"], parsers["rr"] = (rkit.JUDGE_SYSTEM, rkit.JUDGE_USER,
                                                     rkit.parse_rating)
    judges = [k for k in requested if k in prompts]
    cfg_dirs = sorted(d for d in args.track_dir.iterdir() if d.is_dir()
                      and (args.configs is None or d.name in args.configs))

    def files(cfg):
        return [f for f in sorted(cfg.glob("*_to_*.json"))
                if args.targets is None or f.stem.split("_to_")[-1] in args.targets]

    # Collect what still needs a rating, one entry per (judge, generation file).
    # `cached` is everything known for a (judge, configuration); `own` is what this run's file
    # holds. Every judge's cache is read, so scores use what exists even when a judge is skipped.
    cached, own, todo = {}, {}, []
    for k in CACHE:
        for cfg in cfg_dirs:
            key = (k, cfg)
            cached[key], own[key] = {}, {}
            for cache_path, ratings in read_caches(cfg, k):
                cached[key].update(ratings)
                if cache_path.name == cache_name(k):
                    own[key] = ratings
            if shard is None:
                own[key] = cached[key]  # the unsharded file holds everything, shards included
    for cfg in cfg_dirs:
        for n, f in enumerate(files(cfg)):
            if shard and n % shard[1] != shard[0]:
                continue
            data = read_json(f)
            missing = [k for k in judges if not current(cached[(k, cfg)], f.stem, data["results"])]
            if not missing:
                continue
            src, tgt = L.get(data["source_language"]).name, L.get(data["target_language"]).name
            for k in missing:
                todo.append((k, cfg, f.stem, src, tgt, data["results"]))

    def conversation(k, src, tgt, r, chars):
        return [{"role": "system", "content": prompts[k].format(source=src, target=tgt)},
                {"role": "user", "content": users[k].format(
                    source=src, target=tgt, question=r["original_prompt"],
                    response=r["output"][:chars])}]

    unsaved = set()

    def save(key) -> None:
        # A full disk must not end a long run: keep the ratings in memory and try again later.
        k, cfg = key
        try:
            write_json(cfg / cache_name(k), own[key])
            unsaved.discard(key)
        except OSError as err:
            print(f"warning: could not save {cfg.name}/{cache_name(k)} ({err}); will retry",
                  flush=True)

    if todo:
        # An answer already rated elsewhere (same judge, pair, question and text, e.g. in the run
        # whose answers --reuse took) keeps that rating; only the rest go to the judge.
        known = known_ratings({stem for _, _, stem, *_ in todo},
                              [*cfg_dirs, *(d for root in args.ratings_from
                                            for d in sorted(root.iterdir()) if d.is_dir())])
        total = sum(len(rs) for *_, rs in todo)
        need = {i: [j for j, r in enumerate(rs) if (k, stem, r["original_prompt"], r["output"])
                    not in known] for i, (k, _, stem, _, _, rs) in enumerate(todo)}
        print(f"judging {sum(map(len, need.values()))} of {total} answers in {len(todo)} files "
              f"({' and '.join(judges)}) with {args.judge_model}; the rest were rated before")
        model = tok = None
        done = 0
        for i, (k, cfg, stem, src, tgt, results) in enumerate(todo):
            ratings = [known.get((k, stem, r["original_prompt"], r["output"])) for r in results]
            if need[i]:
                if model is None:
                    # These cards predate FlashAttention; on some shapes attention still picked it.
                    torch.backends.cuda.enable_flash_sdp(False)
                    model, tok = load(args.judge_model)
                todo_items = [results[j] for j in need[i]]
                replies = judge_texts(
                    model, tok,
                    [conversation(k, src, tgt, r, args.max_response_chars) for r in todo_items],
                    args.max_new_tokens, args.batch_size,
                    shorten=lambda n, chars: conversation(k, src, tgt, todo_items[n], chars),
                    max_chars=args.max_response_chars)
                for j, reply in zip(need[i], replies):
                    ratings[j] = parsers[k](reply)
            key = (k, cfg)
            cached[key][stem] = own[key][stem] = ratings
            cached[key][f"{stem}#sha"] = own[key][f"{stem}#sha"] = digest(results)
            unsaved.add(key)
            save(key)  # save per file: a killed job keeps its work
            done += len(results)
            print(f"judged {done}/{total} ({k} {cfg.name}/{stem})", flush=True)
        for key in sorted(unsaved, key=lambda kc: (kc[0], kc[1].name)):
            save(key)
    if shard is None:
        # Fold finished shard files into one file per judge so later runs read one file.
        for k in CACHE:
            for cfg in cfg_dirs:
                parts = sorted(cfg.glob(f"{CACHE[k]}.*of*.json"))
                if parts:
                    key = (k, cfg)
                    unsaved.add(key)
                    save(key)
                    if key not in unsaved:
                        for part in parts:
                            part.unlink()
    else:
        print(f"shard {args.shard} done" + (", some ratings unsaved" if unsaved else ""))
        return 1 if unsaved else 0

    # LFS, then combine.
    lid, mapping = kit.load_lid(), L.flores_to_code()
    rows = []
    for cfg in cfg_dirs:
        for f in files(cfg):
            data = read_json(f)
            hits = [kit.predict_lang(lid, r["output"], mapping, args.min_confidence)
                    == data["target_language"] for r in data["results"]]
            lfs = sum(hits) / len(hits)
            row = {"config": cfg.name, "pair": f.stem, "lfs": lfs}
            unparsed = 0
            for k in CACHE:
                cache = cached[(k, cfg)]
                ratings = cache.get(f.stem) if current(cache, f.stem, data["results"]) else None
                valid = [s for s in ratings or [] if s is not None]
                # A file the judge has not seen has no score, not a zero.
                row[k] = sum(valid) / (2 * len(valid)) if valid else (None if not ratings else 0.0)
                unparsed += len(ratings or []) - len(valid)
            row["lss2"] = harmonic(lfs, row["or"] or 0.0)
            row["lss"] = None if row["lq"] is None else harmonic(lfs, row["or"] or 0.0, row["lq"])
            row["rss"] = None if row["rr"] is None else harmonic(lfs, row["rr"])
            rows.append({**row, "n": len(hits), "unparsed": unparsed})

    # A run restricted to some targets writes its own table and leaves the full one alone.
    out = args.track_dir / ("scores.csv" if args.targets is None
                            else f"scores_{'-'.join(sorted(args.targets))}.csv")
    fields = ["config", "pair", "lfs", "or", "lq", "rr", "lss", "lss2", "rss", "n", "unparsed"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v)
                        for k, v in r.items()})

    # Same aggregation as the kit: mean of each criterion over pairs, then the harmonic mean.
    # LQ and LSS print as "-" until every pair of a configuration has quality ratings.
    def fmt(x):
        return "     -" if x is None else f"{x:6.3f}"

    def mean(sub, key):
        return None if any(r[key] is None for r in sub) else sum(r[key] for r in sub) / len(sub)

    if bonus:
        print(f"{'config':32s} {'LFS':>6s} {'RR':>6s} {'RSS':>6s} {'pairs':>5s} {'unparsed':>8s}")
        for name in sorted({r["config"] for r in rows}):
            sub = [r for r in rows if r["config"] == name]
            lfs, rr = mean(sub, "lfs"), mean(sub, "rr")
            print(f"{name:32s} {lfs:6.3f} {fmt(rr)} {fmt(None if rr is None else harmonic(lfs, rr))}"
                  f" {len(sub):5d} {sum(r['unparsed'] for r in sub):8d}")
    print(f"{'config':32s} {'LFS':>6s} {'OR':>6s} {'LQ':>6s} {'LSS':>6s} {'LSS2':>6s} "
          f"{'pairs':>5s} {'unparsed':>8s}")
    for name in sorted({r["config"] for r in rows}):
        sub = [r for r in rows if r["config"] == name]
        if bonus and all(r["or"] is None for r in sub):
            continue
        lfs = sum(r["lfs"] for r in sub) / len(sub)
        orl = sum(r["or"] or 0.0 for r in sub) / len(sub)
        lq = None if any(r["lq"] is None for r in sub) else sum(r["lq"] for r in sub) / len(sub)
        lss = None if lq is None else harmonic(lfs, orl, lq)
        print(f"{name:32s} {lfs:6.3f} {orl:6.3f} {fmt(lq)} {fmt(lss)} {harmonic(lfs, orl):6.3f} "
              f"{len(sub):5d} {sum(r['unparsed'] for r in sub):8d}")
    print(f"wrote {out}")
    if unsaved:
        print(f"error: ratings for {len(unsaved)} file group(s) were never saved")
    return 1 if unsaved else 0


if __name__ == "__main__":
    raise SystemExit(main())
