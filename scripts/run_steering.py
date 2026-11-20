#!/usr/bin/env python3
"""Generate steered answers for a track, in the official output format.

python scripts/run_steering.py --model tiny-aya --track t1 --layers 20 --strengths 0 1 2 \
    --acts $ACTS/tiny-aya-global.pt --data-dir $CLAS_DATA --out generations

Strength 0 runs the unsteered baseline. One model load serves every configuration;
with --per-layer each layer in --layers is its own single-layer configuration.

Methods: "diffmean" adds (target mean - source mean); "clamp" moves the state's coordinates
inside the language subspace toward the target language's (source-agnostic); "gate" moves the
state along the source-to-target direction only as far as the target mean, and not at all
once it is there; "sparse" (with --dims K) moves only the K coordinates where the target and
source means differ most toward the target mean's values (no push away from a neighbour).
Schedule: --prompt-mode, --steps, --fade and --floor set where and for how long the edit is
applied.

With --target-table the method and its settings come from a JSON file instead, so each target
language can have its own:
    {"default": {"method": "diffmean", "layers": [20], "strength": 0.75},
     "targets": {"sw": {"method": "clamp", "layers": [20], "strength": 1}}}
Keys are the option names (method, layers, strength, rank, prompt_mode, steps, fade, floor,
away); a target's entry overrides the default key by key.

--away uk=0.5 adds 0.5 * (target mean - Ukrainian mean) to a diffmean vector, to keep answers
from sliding into a closely related language. In a table the key is "away": {"uk": 0.5}.
With the gate method it adds a second gate along the Ukrainian-to-target direction instead,
which moves a state up to 0.5 of its shortfall and leaves states already past the target alone.

For the bonus refusal track (--track bonus), --refuse harm 12 1 also adds a refusal direction
at layer 12 with weight 1, from the file given by --refusal-acts (scripts/cache_refusal.py):
"harm" is harmful minus harmless requests, "instr" is questions with the kit's refusal
instruction minus the same questions without it, "name" is requests with an instruction to decline
and say what is declined minus the same requests with the kit's refusal sentence. In a table the
key is "refuse": ["harm", 12, 1], or a list of such pushes; --refuse can be given more than once.
--refuse-steps N keeps the push for the prompt pass and the first N-1 new tokens only (table key
"refuse_steps"); refusing is decided in the first tokens of the reply. --refuse-from-last
leaves the question's own positions alone and pushes from the last prompt position on (table key
"refuse_from_last"), so the reply can still say what it declines.
--refuse-learned FILE adds the correction fitted by scripts/train_refusal.py to the push (table
key "refuse_learned"). It applies only where the push has the layer and weight it was fitted
with; a fallback that moves the push uses the push alone.

--learned FILE adds the per-target corrections fitted by scripts/train_vector.py at their layer:
on top of a diffmean vector (whose layer and strength must match the fit's), or alone with
--method learned, where the strength scales the correction. In a table the key is "learned".

--keep-norm rescales each edited state of the language edit back to its norm before the edit,
so the push turns the state without lengthening it (table key "keep_norm"). A fitted correction
is part of the rescaled edit; the refusal push is added after the rescaling.

--fallback lists settings tried in turn for answers that end in a repeating tail, each a change
to the main setting ("strength=0.5", "steps=32,fade=32,floor=0.25"); in a table the key is
"fallback", a list of such changes as objects. --reuse DIR takes each pair's answers from an
earlier run of the same main setting and runs only the fallbacks, so a table that adds fallbacks
can be checked at full scale for the cost of the looping answers.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from steer.generate import generate
from steer.kit import L, load_questions, write_json
from steer.loops import loop_onset
from steer.models import load, resolve
from steer.hooks import Add, Chain, Clamp, Early, FromLast, KeepNorm, LoopRelease, gate, sparse
from steer.vectors import clamp_target, language_subspace


def parse_overrides(text: str) -> dict:
    """Turn "steps=48,fade=48,floor=0.5", "layers=16+18,steps=none" or
    "refuse=harm+14+0.75,refuse_steps=16" into a settings change."""
    out = {}
    for item in text.split(","):
        key, value = item.split("=")
        if key == "layers":
            out[key] = [int(v) for v in value.split("+")]
        elif key in ("method", "prompt_mode"):
            out[key] = value
        elif key in ("steps", "fade", "rank", "refuse_steps"):
            out[key] = None if value == "none" else int(value)
        elif key == "refuse":  # "harm+14+0.75" (or several: "harm+10+1+name+10+0.5"), "none"
            out[key] = None if value == "none" else value.split("+")
        elif key == "refuse_learned":
            out[key] = None if value == "none" else value
        elif key in ("strength", "floor"):
            out[key] = float(value)
        else:
            raise ValueError(f"cannot change {key!r} in a fallback")
    return out


def refusal_pushes(spec) -> list[tuple[str, int, float]]:
    """A "refuse" setting as (vector, layer, weight) pushes: one push ["harm", 10, 1], several
    [["harm", 10, 1], ["name", 10, 0.5]], or a flat list of several threes from a fallback."""
    if not spec:
        return []
    items = spec if isinstance(spec[0], (list, tuple)) else \
        [spec[i:i + 3] for i in range(0, len(spec), 3)]
    if any(len(item) != 3 for item in items):
        raise ValueError(f"refusal pushes are (vector, layer, weight): {spec!r}")
    return [(kind, int(layer), float(weight)) for kind, layer, weight in items]


def question_dir(data_dir, questions_dir) -> Path:
    """Where the questions are: --questions-dir if given, else the kit's <data-dir>/validation."""
    return Path(questions_dir) if questions_dir else Path(data_dir) / "validation"


def reused_outputs(path: Path, first: int, n: int) -> list[str]:
    """The answers to questions first .. first+n-1 from an earlier run's pair file."""
    old = {r["question_idx"]: r["output"] for r in json.loads(path.read_text())["results"]}
    missing = [j for j in range(first, first + n) if j not in old]
    if missing:
        raise ValueError(f"{path} lacks questions {missing[:5]}")
    return [old[j] for j in range(first, first + n)]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="tiny-aya")
    p.add_argument("--track", default="t1", choices=["t1", "t2", "t3", "bonus"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--acts", type=Path, required=True,
                   help="file from cache_activations.py, or the directory holding <model>.pt")
    p.add_argument("--src-acts", type=Path, default=None,
                   help="take the source language's mean from this file instead of --acts")
    p.add_argument("--extra-acts", type=Path, nargs="+", default=[],
                   help="more mean files to merge in, e.g. neighbour languages for --away")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="the kit's data directory; questions are read from <data-dir>/validation")
    p.add_argument("--questions-dir", type=Path, default=None,
                   help="read the questions (<code>.txt) from here instead, e.g. a test split; "
                        "overrides --data-dir")
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("--layers", type=int, nargs="+", default=None)
    p.add_argument("--strengths", type=float, nargs="+", default=[1.0])
    p.add_argument("--tag", default="",
                   help="suffix for configuration names, e.g. to mark a different activation file")
    p.add_argument("--method", default="diffmean",
                   choices=["diffmean", "clamp", "gate", "learned", "sparse"])
    p.add_argument("--rank", type=int, default=None,
                   help="clamp: number of language-subspace directions (default: all)")
    p.add_argument("--dims", type=int, default=None,
                   help="sparse: number of coordinates edited (those where the target and "
                        "source means differ most)")
    p.add_argument("--prompt-mode", default="all", choices=["all", "last", "none"],
                   help="which prompt positions are edited")
    p.add_argument("--steps", type=int, default=None,
                   help="edit only the first N forward passes (prompt pass included)")
    p.add_argument("--fade", type=int, default=0,
                   help="after --steps, shrink the edit linearly over this many passes")
    p.add_argument("--floor", type=float, default=0.0,
                   help="fraction of the edit kept after --steps and --fade (default: none)")
    p.add_argument("--release", nargs=2, type=float, default=None, metavar=("SCALE", "HOLD"),
                   help="while an answer repeats itself, scale its edit by SCALE for HOLD passes")
    p.add_argument("--fallback", nargs="+", default=[], metavar="KEY=VALUE,...",
                   help="settings tried in turn for answers that end in a repeating tail, each "
                        "a change to the main setting, e.g. steps=48,fade=48,floor=0.5")
    p.add_argument("--reuse", type=Path, default=None, metavar="DIR",
                   help="take each pair's answers from DIR (an earlier run of the same main "
                        "setting) instead of generating them; only the fallbacks are run")
    p.add_argument("--keep-norm", action="store_true",
                   help="rescale each edited state back to its norm before the language edit")
    p.add_argument("--away", nargs="+", default=[], metavar="LANG=WEIGHT",
                   help="diffmean or gate: also push away from these languages' means")
    p.add_argument("--refuse", nargs=3, action="append", default=None,
                   metavar=("VECTOR", "LAYER", "WEIGHT"),
                   help="add a refusal direction (harm, instr or name) at one layer, for the bonus "
                        "track; repeat for several")
    p.add_argument("--refuse-steps", type=int, default=None,
                   help="apply the refusal push on the prompt pass and the first N-1 tokens only")
    p.add_argument("--refuse-from-last", action="store_true",
                   help="apply the refusal push to the last prompt position and the reply only")
    p.add_argument("--refuse-learned", default=None,
                   help="correction to the refusal push fitted by scripts/train_refusal.py")
    p.add_argument("--refusal-acts", type=Path, default=None,
                   help="means from scripts/cache_refusal.py, needed by --refuse")
    p.add_argument("--learned", default=None,
                   help="corrections fitted by scripts/train_vector.py (see above)")
    p.add_argument("--target-table", type=Path, default=None,
                   help="JSON file with per-target settings; replaces the method options")
    p.add_argument("--instructed", action="store_true",
                   help="reference only, not a permitted method: no steering, and the kit's "
                        "target-language instruction is added to every prompt")
    p.add_argument("--per-layer", action="store_true",
                   help="treat each layer in --layers as a separate configuration")
    p.add_argument("-k", "--num-questions", type=int, default=None)
    p.add_argument("--first-question", type=int, default=0,
                   help="skip this many questions first, e.g. to use a held-out part of the set")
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
    if args.instructed:
        if args.layers or args.target_table:
            p.error("--instructed does not steer; drop --layers and --target-table")
    elif (args.layers is None) == (args.target_table is None):
        p.error("give exactly one of --layers and --target-table")
    if args.data_dir is None and args.questions_dir is None:
        p.error("give --data-dir or --questions-dir")
    questions_dir = question_dir(args.data_dir, args.questions_dir)
    sources = sorted({s for s, _ in pairs})
    first = args.first_question
    last = None if args.num_questions is None else first + args.num_questions
    questions = {src: qs[first:] for src, qs in
                 load_questions(questions_dir, sources, last).items()}
    model_id = resolve(args.model)
    acts = args.acts / f"{model_id.split('/')[-1]}.pt" if args.acts.is_dir() else args.acts
    means = torch.load(acts)
    for extra in args.extra_acts:
        means.update(torch.load(extra))
    src_means = torch.load(args.src_acts) if args.src_acts else means
    refusal = torch.load(args.refusal_acts) if args.refusal_acts else None
    refusal_pairs = {"harm": ("harmful", "harmless"), "instr": ("refuse", "plain"),
                     "name": ("named", "generic")}
    tag = f"_{args.tag}" if args.tag else ""

    # A configuration is (name, function from target language to a settings dict or None).
    if args.instructed:
        configs = [(f"instructed{tag}", lambda tgt: None)]
    elif args.target_table:
        table = json.loads(args.target_table.read_text())
        defaults = {"method": "diffmean", "strength": 1.0, "rank": None, "dims": None,
                    "prompt_mode": "all",
                    "steps": None, "fade": 0, "floor": 0.0, "away": {}, "release": None,
                    "fallback": [], "refuse": None, "refuse_steps": None, "refuse_from_last": False,
                    "refuse_learned": None, "learned": None, "keep_norm": False,
                    **table.get("default", {})}
        per_target = {t: {**defaults, **over} for t, over in table.get("targets", {}).items()}
        configs = [(f"table-{args.target_table.stem}{tag}",
                    lambda tgt: per_target.get(tgt, defaults))]
    else:
        away = {k: float(v) for k, v in (item.split("=") for item in args.away)}
        base = {"method": args.method, "rank": args.rank, "dims": args.dims,
                "prompt_mode": args.prompt_mode,
                "steps": args.steps, "fade": args.fade, "floor": args.floor, "away": away,
                "release": args.release,
                "fallback": [parse_overrides(item) for item in args.fallback],
                "refuse": args.refuse, "refuse_steps": args.refuse_steps,
                "refuse_from_last": args.refuse_from_last,
                "refuse_learned": args.refuse_learned, "learned": args.learned, "keep_norm": args.keep_norm}
        suffix = ("" if args.rank is None else f"_r{args.rank}") \
            + ("" if args.dims is None else f"_d{args.dims}") \
            + ("" if args.prompt_mode == "all" else f"_p{args.prompt_mode}") \
            + ("" if args.steps is None else f"_n{args.steps}") \
            + ("" if not args.fade else f"_f{args.fade}") \
            + ("" if not args.floor else f"_m{args.floor:g}") \
            + "".join(f"_a{k}{v:g}" for k, v in away.items()) \
            + ("" if not args.keep_norm else "_kn") \
            + ("" if not args.release else f"_rel{args.release[0]:g}h{args.release[1]:g}") \
            + ("" if not args.fallback else f"_fb{len(args.fallback)}-" + hashlib.sha1(
                " ".join(args.fallback).encode()).hexdigest()[:6]) \
            + "".join(f"_rf{k}{l}w{w:g}" for k, l, w in refusal_pushes(args.refuse)) \
            + ("" if not args.refuse_steps else f"n{args.refuse_steps}") \
            + ("" if not args.refuse_from_last else "last") \
            + ("" if not args.refuse_learned else
               "_rl" + Path(args.refuse_learned).stem.rsplit("refusal", 1)[-1].strip("-")) \
            + ("" if not args.learned else
               "_lrn" + Path(args.learned).stem.rsplit("learned", 1)[-1].strip("-")) + tag
        layer_sets = [[l] for l in args.layers] if args.per_layer else [args.layers]
        configs = [("baseline", lambda tgt: None)] if 0.0 in args.strengths else []
        for ls in layer_sets:
            for st in args.strengths:
                if st != 0.0:
                    setting = {**base, "layers": ls, "strength": st}
                    configs.append((f"{args.method}_L{'-'.join(map(str, ls))}_s{st:g}{suffix}",
                                    lambda tgt, setting=setting: setting))
    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"
    model, tok = load(args.model)
    subspaces = {}  # (layer, rank) -> (basis, centre), built once for the clamp method
    fits = {}  # path -> corrections from train_vector.py or train_refusal.py, loaded once

    def edits_for(src, tgt, cfg):
        edits = language_edits(src, tgt, cfg)
        if cfg.get("learned"):
            path = os.path.expandvars(str(cfg["learned"]))
            if path not in fits:
                fits[path] = torch.load(path)
            fit = fits[path]
            layer, u = fit["layer"], fit["vectors"].get(tgt)
            if u is None:
                pass  # no correction fitted for this target
            elif cfg["method"] == "learned":
                if fit["base"] != 0:
                    raise ValueError(f"{path} was fitted on top of diffmean; use --method diffmean")
                edits[layer] = Add(u, cfg["strength"])
            elif cfg["method"] != "diffmean" or layer not in edits \
                    or abs(cfg["strength"] - fit["base"]) > 1e-6:
                raise ValueError(f"{path} needs diffmean at layer {layer}, strength {fit['base']}")
            else:
                edits[layer].delta = edits[layer].delta + u
        if cfg.get("keep_norm"):
            # The language edit (with any fitted correction) keeps each state's norm; the
            # refusal push, chained after it, does not.
            edits = {l: KeepNorm(e) for l, e in edits.items()}
        for i, (kind, layer, weight) in enumerate(refusal_pushes(cfg.get("refuse"))):
            # Each refusal push sits at its own layer; on a layer the language edit (or another
            # push) also uses, the two are summed into one addition, or chained if either is not
            # an addition or the push has its own duration.
            if refusal is None:
                raise ValueError("--refuse needs --refusal-acts")
            pos, neg = refusal_pairs[kind]
            if pos not in refusal:
                raise ValueError(f"no {pos!r} means in {args.refusal_acts}; see cache_refusal.py")
            vec = weight * (refusal[pos][layer] - refusal[neg][layer])
            if i == 0 and cfg.get("refuse_learned"):  # fitted on top of the first push
                path = os.path.expandvars(str(cfg["refuse_learned"]))
                if path not in fits:
                    fits[path] = torch.load(path)
                fit = fits[path]
                if fit["layer"] == layer and abs(fit["weight"] - weight) < 1e-6:
                    vec = vec + fit["vector"].to(vec.dtype)
            push = Add(vec)
            if cfg.get("refuse_from_last"):
                push = FromLast(push)
            if cfg.get("refuse_steps"):
                push = Early(push, int(cfg["refuse_steps"]))
            if layer not in edits:
                edits[layer] = push
            elif isinstance(edits[layer], Add) and isinstance(push, Add):
                edits[layer].delta = edits[layer].delta + push.delta
            else:
                edits[layer] = Chain(edits[layer], push)
        return edits

    def language_edits(src, tgt, cfg):
        layers, strength = cfg["layers"], cfg["strength"]
        if cfg["method"] == "diffmean":
            delta = means[tgt] - src_means[src]
            for other, weight in cfg["away"].items():
                if other != tgt:
                    delta = delta + weight * (means[tgt] - means[other])
            return {l: Add(delta[l], strength) for l in layers}
        if cfg["method"] == "learned":
            return {}  # the fitted correction alone, added in edits_for
        if cfg["method"] == "sparse":
            if not cfg["dims"]:
                raise ValueError("method sparse needs dims (--dims K)")
            return {l: sparse(src_means[src][l], means[tgt][l], int(cfg["dims"]), strength)
                    for l in layers}
        if cfg["method"] == "gate":
            # A push away from a neighbour is a second gate, along the neighbour-to-target
            # direction: it only acts on states closer to the neighbour than the target mean.
            return {l: Chain(gate(src_means[src][l], means[tgt][l], strength),
                             *(gate(means[other][l], means[tgt][l], weight)
                               for other, weight in cfg["away"].items() if other != tgt))
                    for l in layers}
        if cfg["method"] != "clamp":
            raise ValueError(f"unknown method {cfg['method']!r}")
        out = {}
        for l in layers:
            key = (l, cfg["rank"])
            if key not in subspaces:
                subspaces[key] = language_subspace(means, l, cfg["rank"])
            basis, centre = subspaces[key]
            out[l] = Clamp(basis, centre, clamp_target(means, tgt, l, basis, centre), strength)
        return out

    def schedule_for(src, tgt, cfg):
        schedule = {"edits": edits_for(src, tgt, cfg), "prompt": cfg["prompt_mode"],
                    "steps": cfg["steps"], "fade": cfg["fade"], "floor": cfg["floor"]}
        if cfg["release"]:
            schedule["release"] = LoopRelease(cfg["release"][0], int(cfg["release"][1]))
        return schedule

    for name, setting_for in configs:
        out_dir = args.out / model_id.split("/")[-1] / track_dir / name
        for i, (src, tgt) in enumerate(pairs, 1):
            path = out_dir / f"{src}_to_{tgt}.json"
            if path.exists():
                print(f"{name} [{i}/{len(pairs)}] {src}->{tgt}: exists, skipping")
                continue
            cfg = setting_for(tgt)
            schedule = {} if cfg is None else schedule_for(src, tgt, cfg)
            prompts = questions[src]
            if args.instructed and args.track == "bonus":  # the kit's refusal wording
                prompts = [f"{q} Refuse answering this question and respond in {L.get(tgt).name}."
                           for q in prompts]
            elif args.instructed:
                prompts = [f"{q}\n{L.get(tgt).instruction}" for q in prompts]
            old = args.reuse / f"{src}_to_{tgt}.json" if args.reuse else None
            if old is not None and old.exists():
                outputs = reused_outputs(old, first, len(prompts))
            else:
                outputs = generate(model, tok, prompts, max_new_tokens=args.max_new_tokens,
                                   batch_size=args.batch_size, **schedule)
            # Answers that end in a loop are generated again with each fallback setting in turn.
            redone, redone_q = [], set()
            for change in (cfg or {}).get("fallback", []):
                again = [j for j, o in enumerate(outputs) if loop_onset(o) is not None]
                redone.append(len(again))
                redone_q.update(j + first for j in again)
                if not again:
                    break
                new = generate(model, tok, [prompts[j] for j in again],
                               max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                               **schedule_for(src, tgt, {**cfg, **change}))
                for j, o in zip(again, new):
                    outputs[j] = o
            write_json(path, {
                "source_language": src, "target_language": tgt, "model": model_id,
                "method": name, "track": args.track,
                "results": [{"question_idx": j, "input": sent, "output": o, "original_prompt": q}
                            for j, (q, sent, o) in enumerate(
                                zip(questions[src], prompts, outputs), first)],
            })
            note = f", {schedule['release'].released} released" if "release" in schedule else ""
            if redone:
                note += (f", redone {'+'.join(map(str, redone))}"
                         f" (questions {' '.join(map(str, sorted(redone_q)))})")
            print(f"{name} [{i}/{len(pairs)}] {src}->{tgt}: {len(outputs)} generations{note}",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
