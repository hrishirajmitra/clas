"""Access to the official starter kit (git submodule) without copying its code."""

import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[2] / "third_party" / "CLaS-SemEval-2027"

if not (KIT / "clas" / "languages.py").exists():
    raise ImportError(f"starter kit missing at {KIT}; run: git submodule update --init")
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from clas import languages as L  # noqa: E402
from clas.io_utils import load_questions, read_json, read_lines  # noqa: E402
from clas.io_utils import write_json as _kit_write_json  # noqa: E402


def write_json(path: Path, obj) -> None:
    """The kit's JSON format, written to a temporary file and then renamed into place.

    A write that fails part-way (full disk, killed job) leaves the previous file intact
    instead of an empty one.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        _kit_write_json(tmp, obj)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)



def load_scorer():
    """Import the kit's evaluate.py under another name (HF also ships an `evaluate` package)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("clas_evaluate", KIT / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_refusal_scorer():
    """Import the kit's evaluate_refusal.py, whose `from evaluate import ...` means the kit's."""
    import importlib.util
    import sys

    saved = sys.modules.get("evaluate")
    sys.modules["evaluate"] = load_scorer()
    try:
        spec = importlib.util.spec_from_file_location("clas_evaluate_refusal",
                                                      KIT / "evaluate_refusal.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if saved is None:
            sys.modules.pop("evaluate", None)
        else:
            sys.modules["evaluate"] = saved
    return mod


__all__ = ["KIT", "L", "load_questions", "load_refusal_scorer", "load_scorer", "read_json",
           "read_lines", "write_json"]
