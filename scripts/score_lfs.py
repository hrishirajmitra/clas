#!/usr/bin/env python3
"""Language-forcing success (fastText LID) for every configuration under a track directory.

python scripts/score_lfs.py <gen-root>/tiny-aya-global/t1
Prints one row per configuration directory and writes lfs.csv next to the generations.
"""

import argparse
import csv
from pathlib import Path

from steer.kit import L, load_scorer, read_json


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track_dir", type=Path)
    p.add_argument("--min-confidence", type=float, default=0.9)
    args = p.parse_args()

    kit_eval = load_scorer()  # the kit's own LID code, so numbers match the official LFS
    lid, mapping = kit_eval.load_lid(), L.flores_to_code()
    rows = []
    for cfg in sorted(d for d in args.track_dir.iterdir() if d.is_dir()):
        per_pair = {}
        for f in sorted(cfg.glob("*_to_*.json")):
            data = read_json(f)
            hits = [kit_eval.predict_lang(lid, r["output"], mapping, args.min_confidence)
                    == data["target_language"] for r in data["results"]]
            per_pair[f.stem] = sum(hits) / len(hits)
        if per_pair:
            rows.append((cfg.name, sum(per_pair.values()) / len(per_pair), per_pair))

    print(f"{'config':32s} {'LFS':>6s}  pairs")
    for name, mean, per_pair in rows:
        detail = " ".join(f"{k.replace('_to_', '>')}={v:.2f}" for k, v in per_pair.items())
        print(f"{name:32s} {mean:6.3f}  {detail}")

    out = args.track_dir / "lfs.csv"
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "pair", "lfs"])
        for name, _, per_pair in rows:
            for k, v in per_pair.items():
                w.writerow([name, k, f"{v:.4f}"])
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
