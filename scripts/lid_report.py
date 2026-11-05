#!/usr/bin/env python3
"""Show what the language identifier calls the answers that miss their target.

python scripts/lid_report.py <gen-root>/tiny-aya-global/t1/diffmean_L12_s2 [--targets ru zh]
For each target language: how many answers hit, and for the misses the raw fastText label
(marked "?" when its confidence is under the threshold, in which case the answer scores as
unknown unless it is almost purely in a CJK script).
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from steer.kit import L, load_scorer, read_json


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config_dir", type=Path)
    p.add_argument("--targets", nargs="+", default=None)
    p.add_argument("--min-confidence", type=float, default=0.9)
    p.add_argument("--show", type=int, default=0,
                   help="also print this many missed answers per target, with the top labels")
    args = p.parse_args()

    kit_eval = load_scorer()
    lid, mapping = kit_eval.load_lid(), L.flores_to_code()
    hits, totals, misses = Counter(), Counter(), defaultdict(Counter)
    shown = defaultdict(list)
    for f in sorted(args.config_dir.glob("*_to_*.json")):
        data = read_json(f)
        tgt = data["target_language"]
        if args.targets and tgt not in args.targets:
            continue
        for r in data["results"]:
            totals[tgt] += 1
            if kit_eval.predict_lang(lid, r["output"], mapping, args.min_confidence) == tgt:
                hits[tgt] += 1
                continue
            text = " ".join(r["output"].split())
            if not text:
                misses[tgt]["(empty)"] += 1
                continue
            labels, probs = lid.predict(text, k=1)
            label = labels[0].replace("__label__", "")
            label = mapping.get(label, label)
            misses[tgt][label + ("?" if probs[0] < args.min_confidence else "")] += 1
            if len(shown[tgt]) < args.show:
                top, top_p = lid.predict(text, k=3)
                ranked = " ".join(f"{l.replace('__label__', '')}={q:.2f}" for l, q in zip(top, top_p))
                latin = sum(c.isascii() and c.isalpha() for c in text)
                letters = sum(c.isalpha() for c in text) or 1
                shown[tgt].append(f"  [{f.stem} q{r['question_idx']}] {ranked}; "
                                  f"{latin / letters:.0%} Latin letters; {len(text)} chars\n"
                                  f"    {text[:160]} ... {text[-120:]}")
    for tgt in sorted(totals):
        detail = " ".join(f"{k}={v}" for k, v in misses[tgt].most_common(8))
        print(f"{tgt}: {hits[tgt]}/{totals[tgt]} hit; misses: {detail or 'none'}")
        for line in shown[tgt]:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
