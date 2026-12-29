"""All tunable settings, in one place."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"})


class FramefindError(Exception):
    """An expected failure whose message can be shown to the user as is."""


@dataclass(frozen=True)
class Config:
    """Settings shared by indexing and search."""

    data_dir: Path
    """Directory holding the index files."""
    model_name: str = "google/siglip2-so400m-patch14-384"
    """Hugging Face name of the embedding model."""
    fps: float = 1.0
    """Frames sampled per second of video."""
    batch_size: int = 64
    """Frames embedded per forward pass."""
    merge_seconds: float = 5.0
    """Hits in one video this close to a better hit count as the same moment."""
    top_k: int = 5
    """Moments returned by default."""
    checkpoint_seconds: float = 60.0
    """Minimum time between index saves during a long run."""
    serve_device: str = "cpu"
    """Where the web server runs the text model; "cpu" leaves the GPU free for indexing."""
    serve_port: int = 8000
    """Default port of the web server."""
    serve_top_k: int = 12
    """Moments shown on the web page."""

    suggestions: int = 6
    """Example searches offered on the web page."""
    suggestion_score: float = 0.1
    """Minimum score of an example's best match; weaker ones were often not in the videos."""
    max_photo_bytes: int = 30_000_000
    """Largest picture the web server accepts as a search."""
    max_clip_seconds: float = 60.0
    """Longest clip the web server cuts out of a video."""

    def __post_init__(self) -> None:
        """Reject values that would fail obscurely later."""
        if not (math.isfinite(self.fps) and self.fps > 0):
            raise FramefindError(f"fps must be a positive number, got {self.fps}")

    @property
    def thumbnail_dir(self) -> Path:
        """Where the web server keeps preview images, in one directory per video."""
        return self.data_dir / "thumbnails"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, data_dir: Path | None = None) -> Config:
        """Build a config from defaults, ``FRAMEFIND_*`` variables and an explicit data directory.

        Reads ``FRAMEFIND_DATA_DIR``, ``FRAMEFIND_MODEL``, ``FRAMEFIND_FPS`` and
        ``FRAMEFIND_SERVE_DEVICE``.
        """
        env = os.environ if env is None else env
        if data_dir is None:
            if custom := env.get("FRAMEFIND_DATA_DIR"):
                data_dir = Path(custom)
            else:
                data_home = env.get("XDG_DATA_HOME") or "~/.local/share"
                data_dir = Path(data_home) / "framefind"
        fps = env.get("FRAMEFIND_FPS") or cls.fps
        try:
            fps = float(fps)
        except ValueError:
            raise FramefindError(f"FRAMEFIND_FPS must be a number, got {fps!r}") from None
        return cls(
            data_dir=data_dir.expanduser(),
            model_name=env.get("FRAMEFIND_MODEL") or cls.model_name,
            fps=fps,
            serve_device=env.get("FRAMEFIND_SERVE_DEVICE") or cls.serve_device,
        )
