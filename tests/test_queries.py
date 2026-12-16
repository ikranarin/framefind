import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

QUERIES = Path(__file__).parent.parent / "eval" / "queries.jsonl"


def load():
    return [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines()]


def test_composition():
    counts = Counter(query["type"] for query in load())
    assert counts == {"scene": 12, "moment": 14, "detail": 8, "similar": 6, "absent": 6}


def test_fields_and_uniqueness():
    queries = load()
    for query in queries:
        assert query.keys() == {"id", "type", "seen_before", "en", "tr", "answers"}
        assert query["en"].strip() and query["tr"].strip()
    for field in ("id", "en", "tr"):
        assert len({query[field] for query in queries}) == len(queries)


def test_only_absent_queries_have_no_answer():
    for query in load():
        assert (query["type"] == "absent") == (not query["answers"]), query["id"]


def test_intervals_are_valid_and_do_not_overlap():
    for query in load():
        for answer in query["answers"]:
            assert answer.keys() == {"video", "start", "end"}
            assert 0 <= answer["start"] <= answer["end"], query["id"]
        for a, b in pairwise(query["answers"]):
            assert a["video"] != b["video"] or a["end"] < b["start"], query["id"]
