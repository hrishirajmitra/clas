#!/usr/bin/env python3
"""Fetch FLORES+ sentences for languages outside the task, as contrast data for --away.

python scripts/fetch_extra_flores.py --data-dir $CLAS_DATA da=dan_Latn prs=prs_Arab

Writes <data-dir>/train/<code>.txt (dev + devtest, one sentence per line), the format of the
starter kit's download, so cache_activations.py can read it with --langs <code>.
"""

import argparse
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--dataset", default="openlanguagedata/flores_plus")
    p.add_argument("--splits", nargs="+", default=["dev", "devtest"])
    p.add_argument("langs", nargs="+", metavar="CODE=CONFIG")
    args = p.parse_args()

    from datasets import load_dataset

    for item in args.langs:
        code, config = item.split("=")
        sentences = []
        for split in args.splits:
            ds = load_dataset(args.dataset, config, split=split)
            column = "text" if "text" in ds.column_names else f"sentence_{config}"
            sentences += [s.strip().replace("\n", " ") for s in ds[column] if s and s.strip()]
        path = args.data_dir / "train" / f"{code}.txt"
        path.write_text("\n".join(sentences) + "\n", encoding="utf-8")
        print(f"{code}: {len(sentences)} sentences from {config} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
