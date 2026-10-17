"""Access to the official starter kit (git submodule) without copying its code."""

import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[2] / "third_party" / "CLaS-SemEval-2027"

if not (KIT / "clas" / "languages.py").exists():
    raise ImportError(f"starter kit missing at {KIT}; run: git submodule update --init")
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from clas import languages as L  # noqa: E402
from clas.io_utils import load_questions, read_lines, write_json  # noqa: E402

__all__ = ["KIT", "L", "load_questions", "read_lines", "write_json"]
