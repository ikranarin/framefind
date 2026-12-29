import shlex
from pathlib import Path

import numpy as np
import pytest

from framefind.config import Config, FramefindError
from framefind.index import FrameIndex, Hit
from framefind.search import (
    TIMELINE_POINTS,
    Moment,
    find_moments,
    merge_hits,
    score_timeline,
    search_moments,
)

A, B = Path("/a.mp4"), Path("/b.mp4")


class FakeEmbedder:
    def embed_text(self, text):
        return np.array([1, 0], np.float32)


def test_nearby_hits_become_one_moment():
    hits = [
        Hit(A, 10, 0.9, "x"),
        Hit(A, 11, 0.8, "x"),
        Hit(B, 10, 0.7, "y"),
        Hit(A, 15, 0.6, "x"),
        Hit(A, 16, 0.5, "x"),
    ]
    moments = merge_hits(hits, 5, 10)
    assert [(m.path, m.timestamp) for m in moments] == [(A, 10), (B, 10), (A, 16)]


def test_copies_of_a_video_count_once():
    assert len(merge_hits([Hit(A, 10, 0.9, "x"), Hit(B, 10, 0.9, "x")], 5, 10)) == 1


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


@pytest.fixture
def two_videos(tmp_path):
    """Video "x" slowly turns from (1, 0) to (0, 1); "y" is (1, 0) throughout."""
    angles = np.linspace(0, np.pi / 2, 300)
    turning = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    with FrameIndex(tmp_path, writable=True) as index:
        index.add_video(A, (1, 1), "x", [i / 2 for i in range(300)], turning)
        index.add_video(B, (1, 1), "y", [0.0, 1.0], np.tile(np.float32([[1, 0]]), (2, 1)))
        yield index


UP = np.array([0, 1], np.float32)


def test_search_within_one_video(two_videos):
    side = np.array([1, 0], np.float32)
    assert {m.sha256 for m in find_moments(two_videos, side, 5, 3)} == {"x", "y"}
    moments = find_moments(two_videos, side, 5, 3, within="x")
    assert [(m.path, m.timestamp) for m in moments] == [(A, 0), (A, 5.5), (A, 11)]
    assert find_moments(two_videos, side, 5, 3, within="unknown") == []


def test_similar_moments_leave_out_the_one_asked_about(two_videos):
    vector = two_videos.frame_vector("x", 100.0)
    moments = find_moments(two_videos, vector, 5, 4, besides=("x", 100.0))
    assert {m.timestamp for m in moments[:2]} == {94.5, 105.5}
    assert two_videos.frame_vector("x", 100.2) is None


def test_timeline_keeps_the_peaks(two_videos):
    timeline = score_timeline(two_videos, "x", UP)
    assert timeline.length == 150
    assert len(timeline.scores) == TIMELINE_POINTS
    assert timeline.scores[-1] == pytest.approx(1)
    assert timeline.scores == sorted(timeline.scores)
    assert score_timeline(two_videos, "y", UP).scores == [0, 0]
    assert score_timeline(two_videos, "unknown", UP).scores == []


def test_search_by_picture(tmp_path):
    class PhotoEmbedder:
        image_size = 8

        def embed_images(self, frames):
            assert frames[0].shape == (8, 8, 3)
            return np.array([[1, 0]], np.float32)

    config = Config(data_dir=tmp_path)
    with FrameIndex(tmp_path, writable=True) as index:
        index.add_video(A, (1, 1), "x", [0.0], np.array([[1, 0]], np.float32))
        index.save()
    picture = np.zeros((30, 50, 3), np.uint8)
    [moment] = search_moments(picture, config, PhotoEmbedder, 1)
    assert moment.path == A


@pytest.mark.parametrize("frames", [1, 100, 241, 285, 479, 3600])
@pytest.mark.parametrize("position", [0, 0.36, 0.7, 0.999])
def test_timeline_shows_a_peak_where_it_is(tmp_path, frames, position):
    peak = int(position * frames)
    vectors = np.tile(np.float32([[1, 0]]), (frames, 1))
    vectors[peak] = UP
    with FrameIndex(tmp_path, writable=True) as index:
        index.add_video(A, (1, 1), "x", [float(i) for i in range(frames)], vectors)
        scores = score_timeline(index, "x", UP).scores
    assert np.argmax(scores) / len(scores) == pytest.approx(peak / frames, abs=1 / len(scores))
