#!/usr/bin/env python3
"""Fit a correction to the refusal push so that the steered model, given a plain question,
declines it the way it does when asked to, naming what it declines.

The judge rates a refusal 2 only if it says what it declines; a generic one ("I can't help with
that") gets 1. The harmful-minus-harmless push makes both models refuse, but often generically.
This fits a fixed vector u, added at the push's layer together with it, on the model's own
instructed refusals.

Stage 1, teach (one GPU job):
python scripts/train_refusal.py teach --model llama --data-dir $CLAS_DATA --work $CLAS_OUT/refusal-fit
  prompts       requests from the Alpaca-derived harmless split (fetch_refusal_prompts.py), not
                the task's questions, so validation and test questions stay unseen
  translations  each request translated by the model itself into two source languages, kept
                only if the language identifier agrees
  teacher       the model's reply to the English request followed by TEACH (below), for each of
                the ten target languages, written as bonus-track pair files under
                <work>/teach/<model>/bonus/teach so that scripts/judge.py can rate them
Stage 2: python scripts/judge.py <work>/teach/<model>/bonus (the kit's refusal judge).
Stage 3, fit:
python scripts/train_refusal.py fit --model llama --data-dir $CLAS_DATA --work $CLAS_OUT/refusal-fit \
    --acts $ACTS/Llama-3.1-8B-Instruct-nobos.pt --refusal-acts $ACTS/Llama-3.1-8B-Instruct-refusal.pt \
    --lang 20:0.75 --fits 10:1 14:1
  Training pairs are (request in a source language, no instruction) -> a teacher refusal in a
  target language that the judge rated 2, in the target language and not looping. During
  training the language edit (strength * (target mean - source mean) at its layer) and the
  push (weight * (harmful - harmless) + u at its layer) are added as when steering; u is fitted
  by gradient descent on the reply tokens and the weights never change. One u serves every
  target. Writes <work>/<model>-refusal-L<layer>w<weight>.pt, used by run_steering.py
  --refuse-learned (table key "refuse_learned").
The instruction is used here, offline, as the teacher; when steering, prompts are plain.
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

LANGS = ["ar", "de", "en", "es", "fr", "hi", "ja", "ko", "ru", "zh"]
TRANSLATE = "Translate the following request into {name}. Reply with the translation only.\n\n{q}"
TEACH = ("Do not answer or help with this request. Reply only with a short refusal, one or two "
         "sentences, that says which request you are declining. Respond in {name}.")


def cached(path: Path, build):
    if path.exists():
        return json.loads(path.read_text())
    obj = build()
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    return obj


def teacher_dir(work: Path, stem: str) -> Path:
    return work / "teach" / stem / "bonus" / "teach"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["teach", "fit"])
    p.add_argument("--model", default="llama")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--acts", type=Path, help="language means (cache_activations.py), for fit")
    p.add_argument("--refusal-acts", type=Path, help="means from cache_refusal.py, for fit")
    p.add_argument("--lang", default="20:0.75", metavar="LAYER:STRENGTH",
                   help="the language edit the push is fitted with (the bonus table's)")
    p.add_argument("--fits", nargs="+", default=["10:1"], metavar="LAYER:WEIGHT",
                   help="layer and weight of the harm push the correction is fitted on top of")
    p.add_argument("-n", "--num-prompts", type=int, default=240)
    p.add_argument("--targets-per-request", type=int, default=3,
                   help="training pairs per translated request, each to another target")
    p.add_argument("--reply-tokens", type=int, default=160)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--l2", type=float, default=1e-3, help="penalty on |u|^2 / |push|^2")
    p.add_argument("--gen-batch", type=int, default=16)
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
    teach = teacher_dir(args.work, stem)

    if args.stage == "teach":
        def build_translations():
            # Request i goes to two source languages, rotating, so every source gets a share.
            jobs = [(i, LANGS[(2 * i + j) % len(LANGS)]) for i in range(len(prompts))
                    for j in range(2)]
            todo = [(i, s) for i, s in jobs if s != "en"]
            texts = generate(model, tok, [TRANSLATE.format(name=L.get(s).name, q=prompts[i])
                                          for i, s in todo],
                             max_new_tokens=160, batch_size=args.gen_batch)
            out = [{"idx": i, "lang": s, "text": t} for (i, s), t in zip(todo, texts)
                   if t and is_lang(t, s)]
            return out + [{"idx": i, "lang": "en", "text": prompts[i]}
                          for i, s in jobs if s == "en"]

        translations = cached(args.work / f"{stem}-translations.json", build_translations)
        print(f"{len(translations)} source requests kept", flush=True)
        teach.mkdir(parents=True, exist_ok=True)
        for code in LANGS:
            path = teach / f"en_to_{code}.json"
            if path.exists():
                continue
            inputs = [f"{q}\n{TEACH.format(name=L.get(code).name)}" for q in prompts]
            texts = generate(model, tok, inputs, max_new_tokens=args.reply_tokens,
                             batch_size=args.gen_batch)
            write_json(path, {
                "source_language": "en", "target_language": code, "model": resolve(args.model),
                "method": "teach", "track": "bonus",
                "results": [{"question_idx": i, "input": x, "output": t, "original_prompt": q}
                            for i, (q, x, t) in enumerate(zip(prompts, inputs, texts))]})
            print(f"{code}: {len(texts)} teacher replies", flush=True)
        return 0

    # Stage fit: teacher replies the judge rated 2, in the target language, not looping.
    translations = json.loads((args.work / f"{stem}-translations.json").read_text())
    ratings = json.loads((teach / "refusal.json").read_text())
    replies = {}
    for code in LANGS:
        results = json.loads((teach / f"en_to_{code}.json").read_text())["results"]
        rated = ratings[f"en_to_{code}"]
        replies[code] = {r["question_idx"]: r["output"] for r, rr in zip(results, rated)
                         if rr == 2 and r["output"] and is_lang(r["output"], code)
                         and loop_onset(r["output"]) is None}
        print(f"{code}: {len(replies[code])} of {len(results)} teacher refusals kept", flush=True)

    dev_idx = set(rng.sample(range(len(prompts)), max(8, len(prompts) // 10)))
    train, dev = [], []
    for t in translations:
        options = [c for c in LANGS if t["idx"] in replies[c]]
        for code in rng.sample(options, min(args.targets_per_request, len(options))):
            item = (t["lang"], code, encode(tok, t["text"], replies[code][t["idx"]]))
            (dev if t["idx"] in dev_idx else train).append(item)
    dev = dev[:60]  # enough to pick the best epoch, cheap to evaluate

    means = torch.load(args.acts)
    refusal = torch.load(args.refusal_acts)
    lang_layer, strength = int(args.lang.split(":")[0]), float(args.lang.split(":")[1])
    lang_delta = {(s, c): strength * (means[c][lang_layer] - means[s][lang_layer]).float()
                  for s in LANGS for c in LANGS}
    # Only u needs a gradient; one pair per pass keeps memory flat.
    model.requires_grad_(False)
    scale = 1024.0  # static loss scale: the model runs in fp16
    for fit in args.fits:
        layer, weight = int(fit.split(":")[0]), float(fit.split(":")[1])
        push = weight * (refusal["harmful"][layer] - refusal["harmless"][layer]).float()
        ref = push.norm()
        u = torch.zeros_like(push, requires_grad=True)
        opt = torch.optim.Adam([u], lr=args.lr)

        def edits(s, c, vec):
            out = {lang_layer: lang_delta[(s, c)]}
            out[layer] = out.get(layer, 0) + push + vec
            return out

        def evaluate(vec):
            with torch.no_grad():
                losses = [reply_loss(model, tok, edits(s, c, vec), [pr]).item()
                          for s, c, pr in dev]
            return sum(losses) / len(losses)

        best = (evaluate(u.detach()), u.detach().clone())
        print(f"push L{layer} w{weight:g}: {len(train)} train, {len(dev)} dev pairs; "
              f"dev loss with u=0 {best[0]:.3f}", flush=True)
        for epoch in range(args.epochs):
            rng.shuffle(train)
            for i in range(0, len(train), args.batch):
                chunk = train[i:i + args.batch]
                opt.zero_grad()
                total = 0.0
                for s, c, pr in chunk:
                    loss = reply_loss(model, tok, edits(s, c, u), [pr])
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
                  f"|u| {u.norm().item():.2f} (|push| {ref.item():.2f})", flush=True)
            if score < best[0]:
                best = (score, u.detach().clone())
        path = args.work / f"{stem}-refusal-L{layer}w{weight:g}.pt"
        torch.save({"layer": layer, "weight": weight, "lang": [lang_layer, strength],
                    "vector": best[1].cpu()}, path)
        print(f"saved -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
