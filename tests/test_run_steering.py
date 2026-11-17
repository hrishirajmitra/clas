import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("run_steering_script",
                                                  ROOT / "scripts" / "run_steering.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fallback_overrides_parse_language_and_refusal_settings():
    parse = load_script().parse_overrides
    assert parse("method=diffmean,layers=20+16,strength=0.5") == {
        "method": "diffmean", "layers": [20, 16], "strength": 0.5}
    assert parse("steps=none,fade=32,floor=0.25") == {"steps": None, "fade": 32, "floor": 0.25}
    assert parse("refuse=harm+14+0.75,refuse_steps=16") == {
        "refuse": ["harm", "14", "0.75"], "refuse_steps": 16}
    assert parse("refuse=none") == {"refuse": None}
    assert parse("refuse=harm+12+0.75,refuse_learned=none") == {
        "refuse": ["harm", "12", "0.75"], "refuse_learned": None}


def test_reused_answers_are_taken_by_question_index(tmp_path):
    import json
    import pytest
    reused = load_script().reused_outputs
    path = tmp_path / "en_to_de.json"
    path.write_text(json.dumps({"results": [{"question_idx": j, "output": f"a{j}"}
                                            for j in (52, 50, 51)]}))
    assert reused(path, 50, 3) == ["a50", "a51", "a52"]
    assert reused(path, 51, 1) == ["a51"]
    with pytest.raises(ValueError):
        reused(path, 50, 4)
