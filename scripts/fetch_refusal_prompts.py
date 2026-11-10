#!/usr/bin/env python3
"""Download the harmful and harmless request splits used to find a refusal direction.

python scripts/fetch_refusal_prompts.py --out $CLAS_DATA/refusal
Source: https://github.com/andyrdt/refusal_direction (Apache-2.0), dataset/splits. The harmful
split collects AdvBench, MaliciousInstruct, TDC2023 and HarmBench requests; the harmless split
is drawn from Alpaca. Only used offline, to estimate a direction; never shown to the model
when it answers the task's questions.
"""

import argparse
import json
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("harmful_train", "harmless_train"):
        with urllib.request.urlopen(f"{BASE}/{name}.json", timeout=60) as resp:
            items = json.loads(resp.read())
        (args.out / f"{name}.json").write_text(json.dumps(items, ensure_ascii=False))
        print(f"{name}: {len(items)} requests -> {args.out / f'{name}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
