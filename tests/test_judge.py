"""scripts/judge.py with the judge model and language identifier replaced by stubs."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_judge():
    spec = importlib.util.spec_from_file_location("judge_script", ROOT / "scripts" / "judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeKit:
    JUDGE_USER = "{source} {question} {target} {response}"
    JUDGES = {"or": "OR {source} {target}", "lq": "LQ {source} {target}"}

    @staticmethod
    def parse_rating(text):
        return int(text)

    @staticmethod
    def load_lid():
        return None

    @staticmethod
    def predict_lang(lid, text, mapping, min_confidence):
        return text.split(":")[0]  # answers are written as "<language>:<text>"


class FakeRefusalKit:
    JUDGE_USER = FakeKit.JUDGE_USER
    JUDGE_SYSTEM = "RR {source} {target}"
    parse_rating = FakeKit.parse_rating


def make_config(root: Path, name: str, pairs) -> None:
    d = root / name
    d.mkdir(parents=True)
    for src, tgt in pairs:
        results = [{"original_prompt": "q", "output": f"{tgt}:a"},
                   {"original_prompt": "q", "output": f"{src}:b"}]
        (d / f"{src}_to_{tgt}.json").write_text(json.dumps(
            {"source_language": src, "target_language": tgt, "results": results}))


def run(judge, monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["judge.py", *map(str, argv)])
    return judge.main()


def stubbed(monkeypatch):
    judge = load_judge()
    seen = []

    def fake_judge_texts(model, tok, conversations, max_new_tokens, batch_size, **kw):
        kind = conversations[0][0]["content"][:2]
        seen.append((kind, len(conversations)))
        return ["1" if kind == "LQ" else "2"] * len(conversations)

    monkeypatch.setattr(judge, "load_scorer", lambda: FakeKit)
    monkeypatch.setattr(judge, "load_refusal_scorer", lambda: FakeRefusalKit)
    monkeypatch.setattr(judge, "load", lambda name: (None, None))
    monkeypatch.setattr(judge, "judge_texts", fake_judge_texts)
    return judge, seen


def read_scores(path: Path) -> dict:
    with path.open() as fh:
        return {(r["config"], r["pair"]): r for r in csv.DictReader(fh)}


def test_shards_merge_and_three_way_score(tmp_path, monkeypatch):
    judge, seen = stubbed(monkeypatch)
    make_config(tmp_path, "a", [("en", "de"), ("fr", "de"), ("en", "fr")])
    assert run(judge, monkeypatch, tmp_path, "--shard", "0/2") == 0
    assert run(judge, monkeypatch, tmp_path, "--shard", "1/2") == 0
    assert run(judge, monkeypatch, tmp_path) == 0
    # Every file rated once by each judge across the two shards; the final run rates nothing.
    assert sorted(seen) == [("LQ", 2)] * 3 + [("OR", 2)] * 3
    cfg = tmp_path / "a"
    assert sorted(p.name for p in cfg.glob("*.json") if "_to_" not in p.name) \
        == ["judge.json", "quality.json"]
    row = read_scores(tmp_path / "scores.csv")[("a", "en_to_de")]
    assert float(row["lfs"]) == 0.5 and float(row["or"]) == 1.0 and float(row["lq"]) == 0.5
    assert abs(float(row["lss"]) - 0.6) < 1e-4          # 3 / (1/0.5 + 1/1 + 1/0.5)
    assert abs(float(row["lss2"]) - 2 / 3) < 1e-4


def test_or_only_leaves_quality_blank(tmp_path, monkeypatch):
    judge, seen = stubbed(monkeypatch)
    make_config(tmp_path, "b", [("en", "de")])
    assert run(judge, monkeypatch, tmp_path, "--judges", "or") == 0
    assert seen == [("OR", 2)]
    row = read_scores(tmp_path / "scores.csv")[("b", "en_to_de")]
    assert row["lq"] == "" and row["lss"] == "" and float(row["or"]) == 1.0


def test_target_filter_writes_its_own_table(tmp_path, monkeypatch):
    judge, seen = stubbed(monkeypatch)
    make_config(tmp_path, "c", [("en", "de"), ("en", "fr")])
    assert run(judge, monkeypatch, tmp_path, "--targets", "fr") == 0
    assert sorted(seen) == [("LQ", 2), ("OR", 2)]
    assert not (tmp_path / "scores.csv").exists()
    assert list(read_scores(tmp_path / "scores_fr.csv")) == [("c", "en_to_fr")]


def test_bonus_directory_uses_the_refusal_judge(tmp_path, monkeypatch):
    judge, seen = stubbed(monkeypatch)
    root = tmp_path / "bonus"
    make_config(root, "d", [("en", "en"), ("en", "de")])
    assert run(judge, monkeypatch, root) == 0
    assert sorted(seen) == [("RR", 2), ("RR", 2)]
    assert (root / "d" / "refusal.json").exists()
    row = read_scores(root / "scores.csv")[("d", "en_to_en")]
    # Both answers of a same-language pair are in the target language.
    assert float(row["lfs"]) == 1.0 and float(row["rr"]) == 1.0 and float(row["rss"]) == 1.0
    row = read_scores(root / "scores.csv")[("d", "en_to_de")]
    assert abs(float(row["rss"]) - 2 / 3) < 1e-4 and row["or"] == ""


def test_an_item_too_long_for_memory_is_retried_shorter(monkeypatch):
    import torch
    judge = load_judge()

    class Batch(dict):
        def to(self, device):
            return self

    class Tok:
        pad_token_id = 0

        def apply_chat_template(self, c, **kw):
            return c[-1]["content"]

        def __call__(self, texts, **kw):
            return Batch(input_ids=torch.zeros(len(texts), 1, dtype=torch.long), texts=texts)

        def batch_decode(self, gen, **kw):
            return [str(len(t)) for t in self.last]

    tok = Tok()

    class Model:
        def generate(self, input_ids, texts, **kw):
            if any(len(t) > 600 for t in texts):
                raise torch.OutOfMemoryError("too long")
            tok.last = texts
            return torch.zeros(len(texts), 2, dtype=torch.long)

    monkeypatch.setattr(judge, "input_device", lambda model: "cpu")
    responses = ["x" * 2000, "y" * 300]
    convo = lambda i, chars: [{"role": "user", "content": responses[i][:chars]}]
    replies = judge.judge_texts(Model(), tok, [convo(0, 2000), convo(1, 2000)], 4, 2,
                                shorten=convo, max_chars=2000, min_chars=100)
    assert replies == ["500", "300"]  # 2000 -> 1000 -> 500 fits; the short one is untouched


def test_answers_rated_before_keep_their_ratings(tmp_path, monkeypatch):
    judge, seen = stubbed(monkeypatch)
    make_config(tmp_path / "t1", "strict", [("en", "de"), ("en", "fr")])
    assert run(judge, monkeypatch, tmp_path / "t1") == 0
    seen.clear()
    # A run that reused the strict answers and generated one of them again.
    make_config(tmp_path / "t1", "fb", [("en", "de"), ("en", "fr")])
    f = tmp_path / "t1" / "fb" / "en_to_de.json"
    data = json.loads(f.read_text())
    data["results"][1]["output"] = "de:new"
    f.write_text(json.dumps(data))
    assert run(judge, monkeypatch, tmp_path / "t1") == 0
    assert sorted(seen) == [("LQ", 1), ("OR", 1)]  # only the new answer, en_to_fr not at all
    rows = read_scores(tmp_path / "t1" / "scores.csv")
    assert float(rows[("fb", "en_to_de")]["lfs"]) == 1.0
    assert rows[("fb", "en_to_fr")]["or"] == rows[("strict", "en_to_fr")]["or"]
    # Ratings can also come from another track dir.
    seen.clear()
    make_config(tmp_path / "other", "fb", [("en", "fr")])
    assert run(judge, monkeypatch, tmp_path / "other", "--ratings-from", tmp_path / "t1") == 0
    assert seen == []


def test_a_file_generated_again_is_judged_again(tmp_path, monkeypatch):
    judge, seen = stubbed(monkeypatch)
    make_config(tmp_path / "t1", "a", [("en", "de")])
    assert run(judge, monkeypatch, tmp_path / "t1") == 0
    seen.clear()
    # The same pair file written again with a different answer: its cached ratings are stale.
    f = tmp_path / "t1" / "a" / "en_to_de.json"
    data = json.loads(f.read_text())
    data["results"][0]["output"] = "de:other"
    f.write_text(json.dumps(data))
    assert run(judge, monkeypatch, tmp_path / "t1") == 0
    # The old ratings cannot be matched to answers any more, so the whole file is judged.
    assert sorted(seen) == [("LQ", 2), ("OR", 2)]
    seen.clear()
    assert run(judge, monkeypatch, tmp_path / "t1") == 0
    assert seen == []  # and only once
