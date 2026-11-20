#!/usr/bin/env python3
"""Compare two configurations of one track on separate question ranges.

python scripts/split_scores.py <gen-root>/<model>/<track> CONFIG_A CONFIG_B --ranges 0:35 35:70

Most table changes were chosen on questions 0 to 34 and then confirmed on all 70, so their
gain on 35 to 69 alone is the nearest thing to a held-out estimate. For each range this prints,
per target and for the pairs both configurations have, LFS (the kit's fastText LID at the 0.9
bar), OR and LQ (the judge's ratings in judge.json and quality.json, divided by 2; unparsed
ratings left out) and LSS, the harmonic mean of the three means, as lss.awk computes it.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from steer.kit import L, load_scorer, read_json


def per_question(cfg: Path, kit, lid, mapping) -> dict:
    """{pair: {question_idx: (lfs, or, lq)}} for one configuration directory."""
    judge, quality = read_json(cfg / "judge.json"), read_json(cfg / "quality.json")
    out = {}
    for f in sorted(cfg.glob("*_to_*.json")):
        if f.stem not in judge or f.stem not in quality:
            continue
        data = read_json(f)
        rows = {}
        for r, o, q in zip(data["results"], judge[f.stem], quality[f.stem]):
            hit = kit.predict_lang(lid, r["output"], mapping, 0.9) == data["target_language"]
            rows[r["question_idx"]] = (float(hit), None if o is None else o / 2,
                                       None if q is None else q / 2)
        out[f.stem] = rows
    return out


def lss(rows: list) -> tuple:
    """Means of LFS, OR and LQ and their harmonic mean; unparsed ratings (None) are left out,
    as judge.py and the kit leave them out."""
    means = []
    for i in range(3):
        valid = [x[i] for x in rows if x[i] is not None]
        means.append(sum(valid) / len(valid) if valid else 0.0)
    return (*means, 3 / sum(1 / m for m in means) if min(means) > 0 else 0.0)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track_dir", type=Path)
    p.add_argument("configs", nargs=2)
    p.add_argument("--ranges", nargs="+", default=["0:35", "35:70"])
    args = p.parse_args()

    kit = load_scorer()
    lid, mapping = kit.load_lid(), L.flores_to_code()
    a, b = (per_question(args.track_dir / c, kit, lid, mapping) for c in args.configs)
    pairs = sorted(set(a) & set(b))
    print(f"{len(pairs)} pairs in both; columns: LFS OR LQ LSS")
    for spec in args.ranges:
        lo, hi = map(int, spec.split(":"))
        by_target = defaultdict(lambda: ([], []))
        for pair in pairs:
            qs = [q for q in a[pair] if lo <= q < hi and q in b[pair]]
            tgt = pair.split("_to_")[1]
            for side, data in zip(by_target[tgt], (a, b)):
                side.extend(data[pair][q] for q in qs)
        print(f"== questions {lo} to {hi - 1}")
        everything = ([], [])
        for tgt, (ra, rb) in sorted(by_target.items()):
            if not ra:
                continue
            sa, sb = lss(ra), lss(rb)
            everything[0].extend(ra)
            everything[1].extend(rb)
            print(f"  {tgt}  n={len(ra):4d}  A {' '.join(f'{x:.3f}' for x in sa)}"
                  f"  B {' '.join(f'{x:.3f}' for x in sb)}  B-A {sb[3] - sa[3]:+.3f}")
        if everything[0]:
            sa, sb = lss(everything[0]), lss(everything[1])
            print(f"  all n={len(everything[0]):4d}  A {sa[3]:.3f}  B {sb[3]:.3f}  "
                  f"B-A {sb[3] - sa[3]:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
