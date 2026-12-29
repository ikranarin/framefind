"""Find the moments that best match a text query."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from framefind.config import Config
from framefind.index import FrameIndex, Hit, ImageEmbedder, covered_seconds
from framefind.ingest import resize_image


class TextEmbedder(Protocol):
    """What searching needs from the embedding model."""

    def embed_text(self, text: str) -> np.ndarray:
        """Return the query as one unit vector."""
        ...


def format_clock(seconds: float) -> str:
    """Return a time as HH:MM:SS."""
    whole = int(seconds)
    return f"{whole // 3600:02}:{whole // 60 % 60:02}:{whole % 60:02}"


def embed_photo(embedder: ImageEmbedder, image: np.ndarray) -> np.ndarray:
    """Return an RGB image of any size as a query vector."""
    return embedder.embed_images([resize_image(image, embedder.image_size)])[0]


@dataclass(frozen=True)
class Moment:
    """A point in a video, placed at its best-matching frame."""

    path: Path
    timestamp: float
    score: float
    sha256: str

    @property
    def clock(self) -> str:
        """The timestamp as HH:MM:SS."""
        return format_clock(self.timestamp)

    @property
    def play_command(self) -> str:
        """A shell command that opens the video at this moment."""
        start = f"{self.timestamp:.3f}".rstrip("0").rstrip(".")
        return f"ffplay -ss {start} {shlex.quote(str(self.path))}"


def merge_hits(hits: Iterable[Hit], merge_seconds: float, top_k: int) -> list[Moment]:
    """Reduce frame hits, best first, to at most ``top_k`` distinct moments.

    A hit within ``merge_seconds`` of an already chosen one in the same video is
    dropped, so one long scene does not fill the results with near-identical frames.
    Copies of a video count as the same video.
    """
    moments: list[Moment] = []
    for hit in hits:
        if len(moments) == top_k:
            break
        if not any(
            hit.sha256 == moment.sha256 and abs(hit.timestamp - moment.timestamp) <= merge_seconds
            for moment in moments
        ):
            moments.append(Moment(hit.path, hit.timestamp, hit.score, hit.sha256))
    return moments


def find_moments(
    index: FrameIndex,
    vector: np.ndarray,
    merge_seconds: float,
    top_k: int,
    *,
    within: str | None = None,
    besides: tuple[str, float] | None = None,
) -> list[Moment]:
    """Return the ``top_k`` best moments for a query vector, best first.

    ``within`` limits the search to the video with that content hash. ``besides`` is a
    (content hash, timestamp) whose own moment is left out, for finding others like it.
    """

    def is_new(hit: Hit) -> bool:
        if besides is None or hit.sha256 != besides[0]:
            return True
        return abs(hit.timestamp - besides[1]) > merge_seconds

    if within is not None:
        path = index.find_video(within)
        if path is None:
            return []
        timestamps, scores = index.score_video(within, vector)
        ranked = np.argsort(-scores, kind="stable")
        hits = (Hit(path, timestamps[i], float(scores[i]), within) for i in ranked)
        return merge_hits(filter(is_new, hits), merge_seconds, top_k)
    count = top_k * 10
    while True:
        moments = merge_hits(filter(is_new, index.search(vector, count)), merge_seconds, top_k)
        if len(moments) == top_k or count >= len(index):
            return moments
        count *= 4  # merging used up the candidates; look further down the ranking


@dataclass(frozen=True)
class Timeline:
    """How well a query matches a video from beginning to end."""

    length: float
    """Seconds covered by ``scores``."""
    scores: list[float]
    """The best score in each of up to ``TIMELINE_POINTS`` equal stretches."""


TIMELINE_POINTS = 240


def score_timeline(index: FrameIndex, sha256: str, vector: np.ndarray) -> Timeline:
    """Score a whole video against a query vector."""
    timestamps, scores = index.score_video(sha256, vector)
    if not timestamps:
        return Timeline(0, [])
    points = min(TIMELINE_POINTS, len(scores))
    # Spread evenly: np.array_split would put all longer stretches first and shift the rest.
    starts = np.arange(points) * len(scores) // points
    # Best rather than average, so that a brief match in a long video stays visible.
    best = np.maximum.reduceat(scores, starts)
    return Timeline(covered_seconds(timestamps), [round(float(score), 4) for score in best])


def search_moments(
    query: str | np.ndarray,
    config: Config,
    load_embedder: Callable[[], TextEmbedder | ImageEmbedder],
    top_k: int,
) -> list[Moment]:
    """Return the ``top_k`` best moments for a description or an RGB image, best first."""
    with FrameIndex(config.data_dir) as index:
        # Checked before the slow model load.
        index.check_setting("model", config.model_name)
        if len(index) == 0:
            return []
        embedder = load_embedder()
        if isinstance(query, str):
            vector = embedder.embed_text(query)
        else:
            vector = embed_photo(embedder, query)
        return find_moments(index, vector, config.merge_seconds, top_k)
