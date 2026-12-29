import numpy as np
import pytest

from framefind.index import FrameIndex
from framefind.suggest import PHRASES, load_phrase_vectors, suggest


def fake_embed(text):
    return np.eye(len(PHRASES), dtype=np.float32)[[p[0] for p in PHRASES].index(text)]


def test_phrases_are_unique():
    for language in (0, 1):
        assert len({phrase[language] for phrase in PHRASES}) == len(PHRASES)


def test_vectors_are_computed_once_per_model(tmp_path):
    calls = []

    def embed(text):
        calls.append(text)
        return fake_embed(text)

    cache = tmp_path / "data" / "suggestions.npz"
    first = load_phrase_vectors(cache, "a", embed)
    np.testing.assert_array_equal(load_phrase_vectors(cache, "a", embed), first)
    assert len(calls) == len(PHRASES)
    load_phrase_vectors(cache, "b", embed)
    assert len(calls) == 2 * len(PHRASES)
    cache.write_bytes(b"damaged")
    load_phrase_vectors(cache, "b", embed)
    assert len(calls) == 3 * len(PHRASES)


def test_suggestions_cover_the_videos_and_leave_out_weak_matches(tmp_path):
    vectors = np.stack([fake_embed(english) for english, _ in PHRASES])
    with FrameIndex(tmp_path, writable=True) as index:
        assert suggest(index, vectors, 0.1, 6) == []
        index.add_video(tmp_path / "a", (1, 1), "a", [0.0, 1.0, 2.0], vectors[[3, 5, 8]])
        index.add_video(tmp_path / "b", (1, 1), "b", [0.0], vectors[[7]] * 0.5)
        index.add_video(tmp_path / "c", (1, 1), "c", [0.0], vectors[[9]] * 0.05)
        chosen = suggest(index, vectors, 0.1, 3)
    # The best of each video first, languages alternating, nothing below the minimum.
    assert [(s.text, s.language) for s in chosen] == [
        (PHRASES[3][0], "en"),
        (PHRASES[7][1], "tr"),
        (PHRASES[5][0], "en"),
    ]


@pytest.mark.parametrize("count", [0, 1])
def test_count_is_respected(tmp_path, count):
    vectors = np.stack([fake_embed(english) for english, _ in PHRASES])
    with FrameIndex(tmp_path, writable=True) as index:
        index.add_video(tmp_path / "a", (1, 1), "a", [0.0, 1.0], vectors[[3, 5]])
        assert len(suggest(index, vectors, 0.1, count)) == count
