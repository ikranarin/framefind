import shlex
from pathlib import Path

import numpy as np
import pytest

from framefind.config import Config, FramefindError
from framefind.index import FrameIndex, Hit
from framefind.search import Moment, merge_hits, search_moments

A, B = Path("/a.mp4"), Path("/b.mp4")


class FakeEmbedder:
    def embed_text(self, text):
        return np.array([1, 0], np.float32)


def test_nearby_hits_become_one_moment():
    hits = [
        Hit(A, 10, 0.9, "x"),
        Hit(A, 11, 0.8, "x"),
        Hit(B, 10, 0.7, "x"),
        Hit(A, 15, 0.6, "x"),
        Hit(A, 16, 0.5, "x"),
    ]
    moments = merge_hits(hits, 5, 10)
    assert [(m.path, m.timestamp) for m in moments] == [(A, 10), (B, 10), (A, 16)]


def test_top_k_limit():
    assert len(merge_hits([Hit(A, i * 100, 0.5, "x") for i in range(9)], 5, 3)) == 3


@pytest.mark.parametrize(
    "seconds,clock,start",
    [(192.0, "00:03:12", "192"), (3725.5, "01:02:05", "3725.5"), (0.0, "00:00:00", "0")],
)
def test_moment_formatting(seconds, clock, start):
    moment = Moment(A, seconds, 0.5, "x")
    assert moment.clock == clock
    assert moment.play_command == f"ffplay -ss {start} /a.mp4"


def test_play_command_survives_the_shell():
    path = "/my videos/it's $HOME.mp4"
    assert shlex.split(Moment(Path(path), 1, 0.5, "x").play_command)[-1] == path


def test_search_looks_past_one_long_scene(tmp_path):
    config = Config(data_dir=tmp_path, merge_seconds=1000)
    long_scene = np.tile(np.array([[1, 0]], np.float32), (500, 1))
    with FrameIndex(tmp_path, writable=True) as index:
        index.check_setting("model", config.model_name)
        index.add_video(A, (1, 1), "x", [float(i) for i in range(500)], long_scene)
        index.add_video(B, (1, 1), "y", [7.0], np.array([[0.6, 0.8]], np.float32))
        index.save()
    moments = search_moments("q", config, FakeEmbedder, top_k=2)
    assert [m.path for m in moments] == [A, B]

    def must_not_load():
        raise AssertionError("the model should not be loaded")

    with pytest.raises(FramefindError, match="was built with"):
        search_moments("q", Config(data_dir=tmp_path, model_name="other"), must_not_load, 2)
