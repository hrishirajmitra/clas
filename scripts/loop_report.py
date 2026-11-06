#!/usr/bin/env python3
"""Count answers that end in a repeating tail, per target language, with their judge ratings.

python scripts/loop_report.py <gen-root>/<model>/t1/<config> [target ...]

An answer counts as looping when its last characters repeat a unit of up to 120 characters at
least four times over at least 100 characters. Needs no GPU and no model; ratings come from the
configuration's judge.json when it exists.
"""

import collections
import statistics
import sys
from pathlib import Path

from steer.kit import read_json


def loop_onset(text: str, max_period: int = 120, min_reps: int = 4, min_span: int = 100):
    """Character index where the repeating tail of `text` begins, or None if there is none."""
    n, best = len(text), None
    for period in range(1, max_period + 1):
        i = n - period - 1
        while i >= 0 and text[i] == text[i + period]:
            i -= 1
        if n - (i + 1) >= max(min_reps * period, min_span) and (best is None or i + 1 < best):
            best = i + 1
    return best


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cfg, only = Path(sys.argv[1]), set(sys.argv[2:])
    ratings = read_json(cfg / "judge.json") if (cfg / "judge.json").exists() else {}
    count = collections.defaultdict(collections.Counter)
    onsets = collections.defaultdict(list)
    for f in sorted(cfg.glob("*_to_*.json")):
        data = read_json(f)
        tgt = data["target_language"]
        if only and tgt not in only:
            continue
        rated = ratings.get(f.stem, [None] * len(data["results"]))
        for r, score in zip(data["results"], rated):
            onset = loop_onset(r["output"])
            count[tgt]["n"] += 1
            count[tgt]["loop" if onset is not None else "plain", score] += 1
            if onset is not None:
                onsets[tgt].append(onset)
    print(f"{'target':6s} {'n':>5s} {'loops':>5s} | looping, rated 0/1/2 | plain, rated 0/1/2 | "
          f"median onset (chars)")
    total = collections.Counter()
    for tgt in sorted(count):
        c = count[tgt]
        loop = [c["loop", k] for k in (0, 1, 2, None)]
        plain = [c["plain", k] for k in (0, 1, 2)]
        total.update({"n": c["n"], "loops": sum(loop), "l0": loop[0], "l1": loop[1],
                      "p0": plain[0], "p1": plain[1]})
        onset = int(statistics.median(onsets[tgt])) if onsets[tgt] else 0
        print(f"{tgt:6s} {c['n']:5d} {sum(loop):5d} | {loop[0]:6d} {loop[1]:5d} {loop[2]:5d}  | "
              f"{plain[0]:5d} {plain[1]:5d} {plain[2]:5d} | {onset:6d}")
    if ratings and total["n"]:
        lost = lambda zero, one: (2 * zero + one) / (2 * total["n"])
        print(f"{total['loops']} of {total['n']} answers loop; relevance lost to looping answers "
              f"{lost(total['l0'], total['l1']):.4f}, to the others "
              f"{lost(total['p0'], total['p1']):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
