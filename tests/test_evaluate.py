from pathlib import Path

import pytest
from evaluate import (
    compare,
    evaluate,
    first_correct_rank,
    format_run,
    run_queries,
    summarize,
    summarize_groups,
)

from framefind.config import Config, FramefindError
from framefind.search import Moment


def moment(video, timestamp, score=0.1):
    return Moment(Path("/videos") / video, timestamp, score, "x")


def answer(video, start, end):
    return {"video": video, "start": start, "end": end}


def result(name, rank, language="en", kind="scene"):
    return {"id": name, "type": kind, "language": language, "rank": rank}


@pytest.mark.parametrize(
    "timestamp,rank", [(9, None), (9.5, None), (10, 1), (12, 1), (12.5, None), (30, 1)]
)
def test_answer_bounds_are_inclusive(timestamp, rank):
    answers = [answer("a.mp4", 10, 12), answer("a.mp4", 30, 30)]
    assert first_correct_rank([moment("a.mp4", timestamp)], answers) == rank


def test_rank_needs_the_right_video():
    moments = [moment("b.mp4", 5), moment("a.mp4", 99), moment("a.mp4", 5), moment("a.mp4", 6)]
    assert first_correct_rank(moments, [answer("a.mp4", 0, 10)]) == 3
    assert first_correct_rank(moments, []) is None


def test_metrics_match_hand_computed_values():
    summary = summarize([1, 1, 2, 5, 10, None, None, None])
    assert summary == {
        "queries": 8,
        "recall@1": 2 / 8,
        "recall@5": 4 / 8,
        "recall@10": 5 / 8,
        "mrr": pytest.approx((1 + 1 + 0.5 + 0.2 + 0.1) / 8),
    }


def test_groups_leave_out_absent_queries():
    groups = summarize_groups(
        [
            result("a", 1),
            result("a", None, "tr"),
            result("b", 2, kind="detail"),
            result("x", None, kind="absent"),
        ]
    )
    assert {name: row["queries"] for name, row in groups.items()} == {
        "all": 3,
        "en": 2,
        "tr": 1,
        "scene en": 1,
        "scene tr": 1,
        "detail en": 1,
    }
    assert groups["en"]["recall@1"] == 0.5


def test_compare_counts_gains_and_losses():
    old = [result("a", 1), result("b", None), result("c", 7), result("d", 3)]
    new = [result("a", 2), result("b", 1), result("c", 5), result("d", 3)]
    assert compare(old, new) == [
        "top 1: 1 gained, 1 lost, net +0",
        "top 5: 2 gained, 0 lost, net +2",
        "top 10: 1 gained, 0 lost, net +1",
        "  a (en): 1 -> 2",
        "  b (en): miss -> 1",
        "  c (en): 7 -> 5",
    ]


def test_compare_rejects_different_query_sets():
    with pytest.raises(FramefindError, match="different queries"):
        compare([result("a", 1)], [result("b", 1)])


def test_run_queries_and_report():
    query = {
        "id": "q",
        "type": "scene",
        "en": "cat",
        "tr": "kedi",
        "answers": [answer("a.mp4", 0, 1)],
    }
    absent = {"id": "none", "type": "absent", "en": "x", "tr": "y", "answers": []}
    found = {"cat": [moment("a.mp4", 1)], "kedi": [moment("b.mp4", 1), moment("a.mp4", 0)]}
    results = run_queries([query, absent], lambda text: found.get(text, [moment("a.mp4", 9, 0.02)]))
    assert [r["rank"] for r in results] == [1, 2, None, None]
    run = {
        "model": "m",
        "fps": 1.0,
        "merge_seconds": 5.0,
        "videos": 2,
        "frames": 9,
        "model_load_seconds": 1,
        "index_seconds": None,
        "peak_gpu_mb": 900,
        "search_ms_median": 5,
        "summary": summarize_groups(results),
        "results": results,
    }
    text = format_run(run)
    assert "| all | 2 | 50.0% | 100.0% | 100.0% | 0.750 |" in text
    assert "peak GPU memory 900 MB" in text
    assert "q (tr): 2, top was b.mp4 @ 1" in text
    assert "0.020 none (en)" in text


def test_missing_videos_are_reported_before_loading_the_model(tmp_path):
    with pytest.raises(FramefindError, match="labelled videos not in"):
        evaluate(tmp_path, Config(data_dir=tmp_path / "data"))
