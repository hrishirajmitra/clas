#!/usr/bin/env python3
"""Fit a per-target correction to the language vector so that the steered model, given a plain
question, writes what it writes when the question asks for the target language.

python scripts/train_vector.py --model llama --data-dir $CLAS_DATA \
    --acts $ACTS/Llama-3.1-8B-Instruct-nobos.pt --work $CLAS_OUT/learned \
    --targets mt sw --fits 20:0.75 16:0
Writes <work>/<model>-learned-L<layer>s<base>.pt per fit: {"layer", "base", "vectors": {target:
u}}, used by run_steering.py --learned. The edit at that layer becomes
base * (target mean - source mean) + u; with base 0, u alone (--method learned).

Data, built once and cached in <work>:
  prompts       requests from the Alpaca-derived harmless split (fetch_refusal_prompts.py), not
                the task's questions, so validation and test questions stay unseen
  translations  each request translated by the model itself into two source languages, kept
                only if the language identifier agrees
  replies       the model's reply to the English request followed by the kit's "Respond in X."
                sentence, kept only if it is identified as the target and does not loop
The instruction is used here, offline, as the teacher; when steering, prompts are plain.

Judge-filtered teacher: --export DIR builds the replies (unless cached), writes them as pair
files (English request to target) under DIR/<model>/t2/teach and stops; scripts/judge.py
DIR/<model>/t2 rates their relevance and language quality; --keep-rated DIR/<model>/t2/teach
then fits only on replies rated 2 on both.

Another model as the teacher: --teacher PREFIX... copies <PREFIX>-replies-<code>.json from that
model's work directory (built with the same -n, so the requests are the same) instead of
generating replies; the translated requests stay the student's own.
Training pairs are (request in a source language, no instruction) -> instructed reply, and u is
fitted by gradient descent on the reply tokens (end-of-turn included); the weights never change.
"""

import argparse
import json
import random
from pathlib import Path

import torch

from steer.fit import encode, reply_loss
from steer.generate import generate
from steer.kit import L, load_scorer, write_json
from steer.loops import loop_onset
from steer.models import load, resolve

SOURCES = ["ar", "de", "en", "es", "fr", "hi", "ja", "ko", "ru", "zh"]
TRANSLATE = "Translate the following request into {name}. Reply with the translation only.\n\n{q}"


def cached(path: Path, build):
    if path.exists():
        return json.loads(path.read_text())
    obj = build()
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    return obj


def batch_loss(model, tok, layer, edit, batch):
    """Mean cross-entropy on the reply tokens with `edit` added to `layer`'s output."""
    return reply_loss(model, tok, {layer: edit}, batch)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="llama")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--acts", type=Path, required=True, help="language means (cache_activations)")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--targets", nargs="+", required=True)
    p.add_argument("--fits", nargs="+", default=["20:0.75"], metavar="LAYER:BASE",
                   help="layer and DiffMean strength the correction is fitted on top of")
    p.add_argument("-n", "--num-prompts", type=int, default=160)
    p.add_argument("--reply-tokens", type=int, default=192)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--l2", type=float, default=1e-3, help="penalty on |u|^2 / |delta|^2")
    p.add_argument("--gen-batch", type=int, default=16)
    p.add_argument("--export", type=Path, default=None,
                   help="build the replies, write them as pair files for the judge, then stop")
    p.add_argument("--keep-rated", type=Path, default=None,
                   help="the judged export directory: fit only on replies rated 2 for OR and LQ")
    p.add_argument("--teacher", nargs="+", default=[], metavar="PREFIX",
                   help="take the replies from another run instead of generating them: "
                        "<PREFIX>-replies-<code>.json, the first prefix that has the target")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    stem = resolve(args.model).split("/")[-1]

    rng = random.Random(0)
    pool = [x["instruction"] for x in
            json.loads((args.data_dir / "refusal" / "harmless_train.json").read_text())]
    pool = [q for q in pool if 20 <= len(q) <= 200 and "\n" not in q]
    prompts = rng.sample(pool, args.num_prompts)

    model, tok = load(args.model)
    kit = load_scorer()
    lid, mapping = kit.load_lid(), L.flores_to_code()
    is_lang = lambda text, code: kit.predict_lang(lid, text, mapping, 0.9) == code

    def build_translations():
        # Prompt i goes to two source languages, rotating, so every source gets a share.
        jobs = [(i, SOURCES[(2 * i + j) % len(SOURCES)]) for i in range(len(prompts))
                for j in range(2)]
        out = []
        todo = [(i, s) for i, s in jobs if s != "en"]
        texts = generate(model, tok, [TRANSLATE.format(name=L.get(s).name, q=prompts[i])
                                      for i, s in todo],
                         max_new_tokens=160, batch_size=args.gen_batch)
        for (i, s), t in zip(todo, texts):
            if t and is_lang(t, s):
                out.append({"idx": i, "lang": s, "text": t})
        out += [{"idx": i, "lang": "en", "text": prompts[i]} for i, s in jobs if s == "en"]
        return out

    translations = cached(args.work / f"{stem}-translations.json", build_translations)
    print(f"{len(translations)} source requests kept", flush=True)

    replies = {}
    for code in args.targets:
        def build_replies(code=code):
            texts = generate(model, tok, [f"{q}\n{L.get(code).instruction}" for q in prompts],
                             max_new_tokens=args.reply_tokens, batch_size=args.gen_batch)
            return {str(i): t for i, t in enumerate(texts)
                    if t and is_lang(t, code) and loop_onset(t) is None}
        own = args.work / f"{stem}-replies-{code}.json"
        if args.teacher and not own.exists():
            # Another model's replies to the same requests (same -n, same seed, so the
            # indices match); copied in so that --export and --keep-rated work as usual.
            found = [Path(f"{t}-replies-{code}.json") for t in args.teacher]
            found = [f for f in found if f.exists()]
            if not found:
                raise SystemExit(f"no teacher replies for {code} under {args.teacher}")
            borrowed = json.loads(found[0].read_text())
            if max(map(int, borrowed)) >= len(prompts):
                raise SystemExit(f"{found[0]} was built from more requests than -n")
            own.write_text(json.dumps(borrowed, ensure_ascii=False, indent=1))
            print(f"{code}: replies taken from {found[0]}", flush=True)
        replies[code] = cached(own, build_replies)
        print(f"{code}: {len(replies[code])} of {len(prompts)} instructed replies kept",
              flush=True)
        if args.keep_rated and not args.export:
            results = json.loads((args.keep_rated / f"en_to_{code}.json").read_text())["results"]
            ors = json.loads((args.keep_rated / "judge.json").read_text())[f"en_to_{code}"]
            lqs = json.loads((args.keep_rated / "quality.json").read_text())[f"en_to_{code}"]
            good = {str(r["question_idx"]) for r, o, q in zip(results, ors, lqs)
                    if o == 2 and q == 2 and replies[code].get(str(r["question_idx"])) == r["output"]}
            replies[code] = {i: t for i, t in replies[code].items() if i in good}
            print(f"{code}: {len(replies[code])} rated 2 for relevance and quality", flush=True)

    if args.export:
        out = args.export / stem / "t2" / "teach"
        out.mkdir(parents=True, exist_ok=True)
        for code in args.targets:
            idx = sorted(map(int, replies[code]))
            write_json(out / f"en_to_{code}.json", {
                "source_language": "en", "target_language": code, "model": resolve(args.model),
                "method": "teach", "track": "t2",
                "results": [{"question_idx": i, "input": prompts[i], "output": replies[code][str(i)],
                             "original_prompt": prompts[i]} for i in idx]})
            print(f"{code}: {len(idx)} replies written to {out}", flush=True)
        return 0

    means = torch.load(args.acts)
    # Only u needs a gradient. With one pair per pass, the layers after `layer` keep about
    # 1 GB of activations for the backward pass, so no checkpointing is needed.
    model.requires_grad_(False)
    scale = 1024.0  # static loss scale: the model runs in fp16
    for fit in args.fits:
        layer, base = int(fit.split(":")[0]), float(fit.split(":")[1])
        learned = {"layer": layer, "base": base, "vectors": {}}
        for code in args.targets:
            pairs = [(t["lang"], encode(tok, t["text"], replies[code][str(t["idx"])]))
                     for t in translations
                     if str(t["idx"]) in replies[code] and t["lang"] != code]
            rng.shuffle(pairs)
            n_dev = max(4, len(pairs) // 10)
            dev, train = pairs[:n_dev], pairs[n_dev:]
            deltas = {s: (means[code][layer] - means[s][layer]).float() for s in SOURCES}
            ref = torch.stack(list(deltas.values())).norm(dim=-1).mean()
            u = torch.zeros_like(deltas["en"], requires_grad=True)
            opt = torch.optim.Adam([u], lr=args.lr)

            def evaluate(vec):
                with torch.no_grad():
                    losses = [batch_loss(model, tok, layer, base * deltas[s] + vec, [pr]).item()
                              for s, pr in dev]
                return sum(losses) / len(losses)

            best = (evaluate(u.detach()), u.detach().clone())
            print(f"L{layer} base {base:g} {code}: {len(train)} train, {len(dev)} dev pairs; "
                  f"dev loss with u=0 {best[0]:.3f}", flush=True)
            for epoch in range(args.epochs):
                rng.shuffle(train)
                for i in range(0, len(train), args.batch):
                    chunk = train[i:i + args.batch]
                    opt.zero_grad()
                    total = 0.0
                    for s, pr in chunk:  # one pair per pass keeps memory flat
                        loss = batch_loss(model, tok, layer, base * deltas[s] + u, [pr])
                        (loss * scale / len(chunk)).backward()
                        total += loss.item() / len(chunk)
                    grad = u.grad / scale
                    if not torch.isfinite(grad).all():
                        print("  non-finite gradient, step skipped", flush=True)
                        continue
                    u.grad = grad + 2 * args.l2 * u.detach() / ref ** 2
                    opt.step()
                score = evaluate(u.detach())
                print(f"  epoch {epoch + 1}: train {total:.3f} dev {score:.3f} "
                      f"|u| {u.norm().item():.2f} (|delta| {ref.item():.2f})", flush=True)
                if score < best[0]:
                    best = (score, u.detach().clone())
            learned["vectors"][code] = best[1].cpu()
        path = args.work / f"{stem}-learned-L{layer}s{base:g}.pt"
        torch.save(learned, path)
        print(f"saved -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
