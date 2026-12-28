"""Find the moments that best match a text query."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from framefind.config import Config
from framefind.index import FrameIndex, Hit


class TextEmbedder(Protocol):
    """What searching needs from the embedding model."""

    def embed_text(self, text: str) -> np.ndarray:
        """Return the query as one unit vector."""
        ...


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
        seconds = int(self.timestamp)
        return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"

    @property
    def play_command(self) -> str:
        """A shell command that opens the video at this moment."""
        start = f"{self.timestamp:.3f}".rstrip("0").rstrip(".")
        return f"ffplay -ss {start} {shlex.quote(str(self.path))}"


def merge_hits(hits: Iterable[Hit], merge_seconds: float, top_k: int) -> list[Moment]:
    """Reduce frame hits, best first, to at most ``top_k`` distinct moments.

    A hit within ``merge_seconds`` of an already chosen one in the same video is
    dropped, so one long scene does not fill the results with near-identical frames.
    """
    moments: list[Moment] = []
    for hit in hits:
        if len(moments) == top_k:
            break
        if not any(
            hit.path == moment.path and abs(hit.timestamp - moment.timestamp) <= merge_seconds
            for moment in moments
        ):
            moments.append(Moment(hit.path, hit.timestamp, hit.score, hit.sha256))
    return moments


def find_moments(
    index: FrameIndex, vector: np.ndarray, merge_seconds: float, top_k: int
) -> list[Moment]:
    """Return the ``top_k`` best moments for a query vector, best first."""
    count = top_k * 10
    while True:
        moments = merge_hits(index.search(vector, count), merge_seconds, top_k)
        if len(moments) == top_k or count >= len(index):
            return moments
        count *= 4  # merging used up the candidates; look further down the ranking


def search_moments(
    query: str, config: Config, load_embedder: Callable[[], TextEmbedder], top_k: int
) -> list[Moment]:
    """Return the ``top_k`` best moments for ``query``, best first."""
    with FrameIndex(config.data_dir) as index:
        # Checked before the slow model load.
        index.check_setting("model", config.model_name)
        if len(index) == 0:
            return []
        return find_moments(index, load_embedder().embed_text(query), config.merge_seconds, top_k)
