"""Persistent index: vectors in FAISS, everything else in SQLite.

SQLite is the source of truth. A save writes the FAISS file first and commits SQLite
second, so a crash in between leaves the two out of step in ways that opening the
index for writing can detect and repair.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from framefind.config import Config, FramefindError
from framefind.ingest import VideoError, file_stat, find_videos, probe_duration, sample_frames

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL REFERENCES videos (id) ON DELETE CASCADE,
    timestamp REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS frames_by_video ON frames (video_id);
"""

NO_INDEX = "no index yet; run 'framefind index <folder>' first"


class ImageEmbedder(Protocol):
    """What indexing needs from the embedding model."""

    image_size: int

    def embed_images(self, frames: list[np.ndarray]) -> np.ndarray:
        """Return one unit vector per frame."""
        ...


@dataclass(frozen=True)
class VideoRecord:
    """An indexed video and the file state it was indexed from."""

    id: int
    path: Path
    size: int
    mtime_ns: int
    sha256: str


@dataclass(frozen=True)
class LibraryVideo:
    """An indexed video as shown in a listing."""

    path: Path
    sha256: str
    frames: int
    length: float
    """Seconds covered by the sampled frames."""
    poster: float
    """Timestamp of a frame that can represent the video."""


@dataclass(frozen=True)
class Hit:
    """One frame returned by a vector search."""

    path: Path
    timestamp: float
    score: float
    sha256: str


class FrameIndex:
    """The index files in one directory. Use as a context manager."""

    def __init__(self, data_dir: Path, *, writable: bool = False) -> None:
        """Open the index, creating it if ``writable``; only one writer at a time."""
        self._faiss_path = data_dir / "index.faiss"
        db_path = data_dir / "index.db"
        self._lock = None
        if writable:
            data_dir.mkdir(parents=True, exist_ok=True)
            self._lock = open(data_dir / "index.lock", "w")  # noqa: SIM115
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self._lock.close()
                raise FramefindError("another 'framefind index' is already running") from None
        elif not db_path.is_file():
            raise FramefindError(NO_INDEX)
        # LiveIndex shares one connection between server threads, behind a lock.
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._vectors: faiss.IndexIDMap2 | None = None
        if self._faiss_path.is_file():
            self._vectors = faiss.read_index(str(self._faiss_path))
        if writable:
            self._db.executescript(SCHEMA)
            self._repair()
        elif not self._db.execute("SELECT 1 FROM sqlite_master WHERE name = 'frames'").fetchone():
            self._db.close()  # opened in the instant before the first run creates its tables
            raise FramefindError(NO_INDEX)

    def __enter__(self) -> FrameIndex:
        """Return the open index."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the index; unsaved changes are discarded."""
        self.close()

    def close(self) -> None:
        """Release the files; unsaved changes are discarded."""
        self._db.close()
        if self._lock is not None:
            self._lock.close()

    def _repair(self) -> None:
        """Undo whatever an interrupted save left half done."""
        in_db = {row[0] for row in self._db.execute("SELECT id FROM frames")}
        in_faiss: set[int] = set()
        if self._vectors is not None:
            in_faiss = set(faiss.vector_to_array(self._vectors.id_map).tolist())
        self._remove_vectors(list(in_faiss - in_db))
        if missing := in_db - in_faiss:
            broken = {
                video_id
                for frame_id, video_id in self._db.execute("SELECT id, video_id FROM frames")
                if frame_id in missing
            }
            for video_id in broken:
                self.remove_video(video_id)

    def check_setting(self, key: str, value: str) -> None:
        """Fail if the index was built with a different value; an empty index adopts it."""
        row = self._db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        writable = self._lock is not None
        if writable and (row is None or len(self) == 0):
            self._db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))
        elif row is not None and row[0] != value:
            raise FramefindError(
                f"this index was built with {key}={row[0]}, not {value}; "
                f"use another --data-dir or delete {self._faiss_path.parent} and index again"
            )

    def videos(self) -> list[VideoRecord]:
        """Return all indexed videos."""
        rows = self._db.execute("SELECT id, path, size, mtime_ns, sha256 FROM videos ORDER BY path")
        return [VideoRecord(row[0], Path(row[1]), *row[2:]) for row in rows]

    def library(self) -> list[LibraryVideo]:
        """Return what is indexed, one entry per file, sorted by name."""
        rows = self._db.execute("SELECT id, path, sha256 FROM videos").fetchall()
        library = []
        for video_id, path, sha256 in rows:
            times = [timestamp for _, timestamp in self._frames(video_id)]
            # A third of the way in: past fades and title cards, before the credits.
            poster = times[len(times) // 3]
            library.append(
                LibraryVideo(Path(path), sha256, len(times), covered_seconds(times), poster)
            )
        return sorted(library, key=lambda video: video.path.name.lower())

    def _frames(self, video_id: int) -> list[tuple[int, float]]:
        return self._db.execute(
            "SELECT id, timestamp FROM frames WHERE video_id = ? ORDER BY timestamp", (video_id,)
        ).fetchall()

    def frame_vector(self, sha256: str, timestamp: float) -> np.ndarray | None:
        """Return the stored vector of one frame, or None if it is not indexed."""
        row = self._db.execute(
            "SELECT frames.id FROM frames JOIN videos ON videos.id = video_id"
            " WHERE sha256 = ? AND timestamp = ?",
            (sha256, timestamp),
        ).fetchone()
        if row is None or self._vectors is None:
            return None
        try:
            return self._vectors.reconstruct(row[0])
        except RuntimeError:  # a writer is between its two save steps
            return None

    def score_video(self, sha256: str, vector: np.ndarray) -> tuple[list[float], np.ndarray]:
        """Compare every frame of one video; returns its timestamps and their scores."""
        row = self._db.execute("SELECT id FROM videos WHERE sha256 = ?", (sha256,)).fetchone()
        frames = [] if row is None else self._frames(row[0])
        if not frames or self._vectors is None:
            return [], np.empty(0, np.float32)
        ids = np.array([frame_id for frame_id, _ in frames], np.int64)
        try:
            vectors = self._vectors.reconstruct_batch(ids)
        except RuntimeError:  # a writer is between its two save steps
            return [], np.empty(0, np.float32)
        return [timestamp for _, timestamp in frames], vectors @ vector

    def find_video(self, sha256: str) -> Path | None:
        """Return the path of the indexed video with this content hash.

        Of several copies, one that still exists is preferred.
        """
        rows = self._db.execute(
            "SELECT path FROM videos WHERE sha256 = ? ORDER BY path", (sha256,)
        ).fetchall()
        paths = [Path(row[0]) for row in rows]
        return next((path for path in paths if path.is_file()), paths[0] if paths else None)

    def has_frame(self, sha256: str, timestamp: float) -> bool:
        """Return whether a frame was sampled from this video at exactly ``timestamp``."""
        row = self._db.execute(
            "SELECT 1 FROM frames JOIN videos ON videos.id = video_id"
            " WHERE sha256 = ? AND timestamp = ?",
            (sha256, timestamp),
        ).fetchone()
        return row is not None

    def __len__(self) -> int:
        """Return the number of indexed frames."""
        return 0 if self._vectors is None else self._vectors.ntotal

    def add_video(
        self,
        path: Path,
        stat: tuple[int, int],
        sha256: str,
        timestamps: list[float],
        vectors: np.ndarray,
    ) -> None:
        """Add a video and one unit vector per timestamp."""
        cursor = self._db.execute(
            "INSERT INTO videos (path, size, mtime_ns, sha256) VALUES (?, ?, ?, ?)",
            (str(path), *stat, sha256),
        )
        video_id = cursor.lastrowid
        frame_ids = [
            self._db.execute(
                "INSERT INTO frames (video_id, timestamp) VALUES (?, ?)", (video_id, timestamp)
            ).lastrowid
            for timestamp in timestamps
        ]
        if len(self) == 0:  # an emptied index may hold another model's vector size
            self._vectors = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
        self._vectors.add_with_ids(vectors, np.array(frame_ids, np.int64))

    def remove_video(self, video_id: int) -> None:
        """Remove a video and its frames."""
        rows = self._db.execute("SELECT id FROM frames WHERE video_id = ?", (video_id,))
        self._remove_vectors([row[0] for row in rows])
        self._db.execute("DELETE FROM videos WHERE id = ?", (video_id,))

    def _remove_vectors(self, frame_ids: list[int]) -> None:
        if frame_ids and self._vectors is not None:
            self._vectors.remove_ids(np.array(frame_ids, np.int64))

    def update_stat(self, video_id: int, stat: tuple[int, int]) -> None:
        """Record a new size and modification time for unchanged content."""
        self._db.execute("UPDATE videos SET size = ?, mtime_ns = ? WHERE id = ?", (*stat, video_id))

    def save(self) -> None:
        """Write all changes to disk."""
        if self._vectors is not None:
            temporary = self._faiss_path.with_suffix(".tmp.faiss")
            faiss.write_index(self._vectors, str(temporary))
            os.replace(temporary, self._faiss_path)
        self._db.commit()

    def search(self, vector: np.ndarray, count: int) -> list[Hit]:
        """Return the ``count`` most similar frames, best first."""
        if self._vectors is None or count < 1:
            return []
        scores, ids = self._vectors.search(vector[np.newaxis], min(count, len(self)))
        hits = []
        for frame_id, score in zip(ids[0].tolist(), scores[0].tolist(), strict=True):
            row = self._db.execute(
                "SELECT path, timestamp, sha256 FROM frames JOIN videos ON videos.id = video_id"
                " WHERE frames.id = ?",
                (frame_id,),
            ).fetchone()
            if row is not None:  # None if a writer is between its two save steps
                hits.append(Hit(Path(row[0]), row[1], score, row[2]))
        return hits


def covered_seconds(timestamps: list[float]) -> float:
    """Return the length of video that evenly sampled frames stand for."""
    interval = timestamps[1] - timestamps[0] if len(timestamps) > 1 else 1.0
    return timestamps[-1] + interval


class LiveIndex:
    """A read-only index kept in memory, reopened when an indexing run has changed it."""

    def __init__(self, config: Config) -> None:
        """Remember which index to use; nothing is opened until it is needed."""
        self._config = config
        self._lock = threading.Lock()
        self._index: FrameIndex | None = None
        self._version: tuple[tuple[int, int], ...] | None = None

    def _current_version(self) -> tuple[tuple[int, int], ...] | None:
        # Every save replaces the FAISS file, so its identity changes even if its size
        # does not. The database is included to notice a deleted and rebuilt index.
        try:
            faiss_stat = os.stat(self._config.data_dir / "index.faiss")
            db_stat = os.stat(self._config.data_dir / "index.db")
        except FileNotFoundError:
            return None
        return (faiss_stat.st_ino, faiss_stat.st_mtime_ns), (db_stat.st_dev, db_stat.st_ino)

    @contextmanager
    def open(self) -> Iterator[FrameIndex]:
        """Lend out the up-to-date index to one thread at a time.

        Raises FramefindError if there is no index or it was built with another model.
        """
        with self._lock:
            # Taken before opening: a save in between only causes one extra reload.
            version = self._current_version()
            if self._index is None or version is None or version != self._version:
                self._close()
                index = FrameIndex(self._config.data_dir)
                try:
                    index.check_setting("model", self._config.model_name)
                except BaseException:
                    index.close()
                    raise
                self._index, self._version = index, version
            yield self._index

    def close(self) -> None:
        """Release the files."""
        with self._lock:
            self._close()

    def _close(self) -> None:
        if self._index is not None:
            self._index.close()
            self._index = None


@dataclass
class IndexReport:
    """What an indexing run did."""

    indexed: int = 0
    unchanged: int = 0
    removed: int = 0
    frames: int = 0
    failed: list[tuple[Path, str]] = field(default_factory=list)


def hash_file(path: Path) -> str:
    """Return the SHA-256 of a file's contents."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _embed_video(
    path: Path, config: Config, embedder: ImageEmbedder, on_progress: Callable[[float], None]
) -> tuple[list[float], np.ndarray]:
    duration = probe_duration(path)
    timestamps: list[float] = []
    vectors: list[np.ndarray] = []
    on_progress(0)
    frames: Iterator[tuple[float, np.ndarray]] = sample_frames(
        path, config.fps, embedder.image_size
    )
    for batch in batched(frames, config.batch_size):
        timestamps += [timestamp for timestamp, _ in batch]
        vectors.append(embedder.embed_images([frame for _, frame in batch]))
        if duration:
            on_progress(min(timestamps[-1] / duration, 1))
    return timestamps, np.concatenate(vectors)


def _remove_thumbnails(config: Config, index: FrameIndex, hashes: set[str]) -> None:
    """Delete the preview images of content that is no longer indexed."""
    for sha256 in hashes - {video.sha256 for video in index.videos()}:
        shutil.rmtree(config.thumbnail_dir / sha256, ignore_errors=True)


def index_folder(
    folder: Path,
    config: Config,
    load_embedder: Callable[[], ImageEmbedder],
    log: Callable[[str], None] = lambda message: None,
    on_progress: Callable[[str], None] = lambda message: None,
) -> IndexReport:
    """Bring the index up to date with the videos in ``folder``.

    Files with the same size and modification time are skipped without being read;
    otherwise the content hash decides. Videos that disappeared from ``folder`` are
    removed. ``load_embedder`` is called only if something needs embedding.
    ``log`` receives lasting messages, ``on_progress`` how far the current video is.
    """
    report = IndexReport()
    paths = find_videos(folder)
    root = folder.resolve()
    embedder: ImageEmbedder | None = None
    with FrameIndex(config.data_dir, writable=True) as index:
        index.check_setting("model", config.model_name)
        index.check_setting("fps", str(float(config.fps)))
        known = {video.path: video for video in index.videos()}
        dropped: set[str] = set()
        last_save = time.monotonic()
        try:
            for path in known.keys() - set(paths):
                if path.is_relative_to(root):
                    index.remove_video(known[path].id)
                    dropped.add(known[path].sha256)
                    report.removed += 1
                    log(f"removed {path} (file is gone)")
            for number, path in enumerate(paths, 1):
                progress = f"[{number}/{len(paths)}]"
                old = known.get(path)
                try:
                    stat = file_stat(path)
                    if old and (old.size, old.mtime_ns) == stat:
                        report.unchanged += 1
                        continue
                    sha256 = hash_file(path)
                    if old and old.sha256 == sha256:
                        index.update_stat(old.id, stat)
                        report.unchanged += 1
                        continue
                    if old:
                        index.remove_video(old.id)  # its content no longer exists
                        dropped.add(old.sha256)
                    if embedder is None:
                        log("loading model...")
                        embedder = load_embedder()
                    started = time.monotonic()
                    label = f"{progress} {path.name}"
                    timestamps, vectors = _embed_video(
                        path,
                        config,
                        embedder,
                        lambda done, label=label: on_progress(f"{label}  {done:.0%}"),
                    )
                except (VideoError, OSError) as error:
                    report.failed.append((path, str(error)))
                    log(f"{progress} skipped {path}: {error}")
                    continue
                index.add_video(path, stat, sha256, timestamps, vectors)
                report.indexed += 1
                report.frames += len(timestamps)
                elapsed = time.monotonic() - started
                log(f"{progress} indexed {path} ({len(timestamps)} frames, {elapsed:.1f} s)")
                if time.monotonic() - last_save >= config.checkpoint_seconds:
                    index.save()
                    last_save = time.monotonic()
        finally:
            index.save()  # also on Ctrl-C: keep the videos finished so far
            _remove_thumbnails(config, index, dropped)
    return report
