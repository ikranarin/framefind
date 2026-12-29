"""Local web server: search, preview images, video playback and clips.

Videos are addressed by the hash of their content and only served if they are in the
index, so no request can name a file on disk.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Protocol

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from framefind.config import Config, FramefindError
from framefind.index import FrameIndex, ImageEmbedder, LiveIndex
from framefind.ingest import VideoError, read_image, save_clip, save_frame
from framefind.search import (
    Moment,
    TextEmbedder,
    embed_photo,
    find_moments,
    format_clock,
    score_timeline,
)
from framefind.suggest import load_phrase_vectors, suggest

WEB = Path(__file__).parent / "web"
THUMBNAIL_SIZE = (640, 480)
# A thumbnail's address contains the video's content hash, so it never changes.
CACHE_FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}

Count = Annotated[int, Query(ge=1, le=100)]
Within = Annotated[str | None, Query(alias="video", max_length=64)]

log = logging.getLogger(__name__)


class SearchEmbedder(TextEmbedder, ImageEmbedder, Protocol):
    """What the server needs from the embedding model."""


def _thumb_url(sha256: str, timestamp: float) -> str:
    return f"/api/thumb/{sha256}/{timestamp}.jpg"


def _describe(moment: Moment) -> dict[str, Any]:
    return {
        "video": moment.sha256,
        "name": moment.path.name,
        "timestamp": moment.timestamp,
        "clock": moment.clock,
        "score": round(moment.score, 4),
        "video_url": f"/api/video/{moment.sha256}",
        "thumb_url": _thumb_url(moment.sha256, moment.timestamp),
        "play_command": moment.play_command,
    }


def create_app(
    config: Config,
    load_embedder: Callable[[], SearchEmbedder],
    on_ready: Callable[[], None] = lambda: None,
) -> FastAPI:
    """Create the web application; the model is loaded once, when the server starts."""
    index = LiveIndex(config)
    # A page of results asks for many at once, and decoding 4K video is heavy.
    thumbnail_slots = threading.Semaphore(4)
    # Encoding a clip already uses every core.
    clip_slot = threading.Semaphore(1)

    def prepare_suggestions(app: FastAPI) -> None:
        def embed_text(text: str) -> np.ndarray:
            if app.state.stopping:
                raise InterruptedError
            return app.state.embedder.embed_text(text)

        try:
            app.state.phrase_vectors = load_phrase_vectors(
                config.data_dir / "suggestions.npz", config.model_name, embed_text
            )
        except InterruptedError:
            pass
        except Exception:  # only an extra: searching works without it
            app.state.phrase_vectors = np.empty((0, 0))
            log.warning("cannot prepare example searches", exc_info=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.embedder = await run_in_threadpool(load_embedder)
        # The first query is slower than the rest; take that hit before anyone waits.
        await run_in_threadpool(app.state.embedder.embed_text, "warm up")
        app.state.stopping = False
        app.state.phrase_vectors = None
        # Takes some seconds the first time, so the page does not wait for it.
        preparing = threading.Thread(target=prepare_suggestions, args=[app], daemon=True)
        preparing.start()
        on_ready()
        yield
        app.state.stopping = True
        await run_in_threadpool(preparing.join)
        index.close()

    app = FastAPI(title="framefind", lifespan=lifespan, docs_url=None, redoc_url=None)
    # Stops other websites from reaching this server through a domain they control.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(FramefindError)
    def show_error(request: Request, error: FramefindError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=503)

    def find_video(sha256: str) -> Path:
        with index.open() as current:
            path = current.find_video(sha256)
        if path is None or not path.is_file():
            raise HTTPException(404, "video not found")
        return path

    def answer(
        current: FrameIndex,
        vector: np.ndarray,
        started: float,
        k: int,
        within: str | None,
        besides: tuple[str, float] | None = None,
    ) -> dict[str, Any]:
        moments = find_moments(
            current, vector, config.merge_seconds, k, within=within, besides=besides
        )
        timelines = {}
        for sha256 in {moment.sha256 for moment in moments}:
            timeline = score_timeline(current, sha256, vector)
            timelines[sha256] = {"length": timeline.length, "scores": timeline.scores}
        elapsed = (time.perf_counter() - started) * 1000
        return {
            "ms": round(elapsed, 1),
            "results": [_describe(moment) for moment in moments],
            "timelines": timelines,
        }

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/style.css")
    def style() -> FileResponse:
        return FileResponse(WEB / "style.css", headers={"Cache-Control": "no-cache"})

    @app.get("/app.js")
    def script() -> FileResponse:
        return FileResponse(WEB / "app.js", headers={"Cache-Control": "no-cache"})

    @app.get("/api/library")
    def library() -> dict[str, Any]:
        """List the indexed videos."""
        with index.open() as current:
            videos = current.library()
        return {
            "frames": sum(video.frames for video in videos),
            "seconds": sum(video.length for video in videos),
            "videos": [
                {
                    "video": video.sha256,
                    "name": video.path.name,
                    "length": video.length,
                    "video_url": f"/api/video/{video.sha256}",
                    "thumb_url": _thumb_url(video.sha256, video.poster),
                    "poster": video.poster,
                    "play_command": Moment(video.path, 0, 0, video.sha256).play_command,
                }
                for video in videos
            ],
        }

    @app.get("/api/suggestions")
    def suggestions() -> dict[str, Any]:
        """Example searches that match the indexed videos; not ready right after a first start."""
        vectors = app.state.phrase_vectors
        if vectors is None:
            return {"ready": False, "suggestions": []}
        if len(vectors) == 0:
            return {"ready": True, "suggestions": []}
        with index.open() as current:
            chosen = suggest(current, vectors, config.suggestion_score, config.suggestions)
        return {
            "ready": True,
            "suggestions": [{"text": item.text, "language": item.language} for item in chosen],
        }

    @app.get("/api/search")
    def search(
        q: Annotated[str, Query(max_length=500)],
        k: Count = config.serve_top_k,
        within: Within = None,
    ) -> dict[str, Any]:
        """Find the moments that match a description."""
        if not q.strip():
            raise HTTPException(400, "the query is empty")
        started = time.perf_counter()
        vector = app.state.embedder.embed_text(q)
        with index.open() as current:
            return answer(current, vector, started, k, within)

    @app.get("/api/similar/{sha256}/{timestamp:float}")
    def similar(
        sha256: str, timestamp: float, k: Count = config.serve_top_k, within: Within = None
    ) -> dict[str, Any]:
        """Find other moments that look like an indexed one."""
        started = time.perf_counter()
        with index.open() as current:
            vector = current.frame_vector(sha256, timestamp)
            if vector is None:
                raise HTTPException(404, "frame not found")
            return answer(current, vector, started, k, within, besides=(sha256, timestamp))

    @app.post("/api/search")
    async def search_photo(
        request: Request, k: Count = config.serve_top_k, within: Within = None
    ) -> dict[str, Any]:
        """Find the moments that look like a picture, sent as the request body."""
        # Browsers do not let other websites send this type without asking first.
        if not request.headers.get("content-type", "").startswith("image/"):
            raise HTTPException(415, "send a picture")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > config.max_photo_bytes:
                raise HTTPException(413, "this picture is too large")

        def find() -> dict[str, Any]:
            started = time.perf_counter()
            try:
                image = read_image(bytes(data))
            except FramefindError as error:
                raise HTTPException(400, str(error)) from error
            vector = embed_photo(app.state.embedder, image)
            with index.open() as current:
                return answer(current, vector, started, k, within)

        return await run_in_threadpool(find)

    @app.get("/api/thumb/{sha256}/{timestamp:float}.jpg")
    def thumbnail(sha256: str, timestamp: float) -> FileResponse:
        path = find_video(sha256)
        with index.open() as current:
            if not current.has_frame(sha256, timestamp):
                raise HTTPException(404, "frame not found")
        image = config.thumbnail_dir / sha256 / f"{timestamp}.jpg"
        if not image.is_file():
            with thumbnail_slots:
                try:
                    save_frame(path, timestamp, image, THUMBNAIL_SIZE)
                except VideoError as error:
                    raise HTTPException(404, str(error)) from error
        return FileResponse(image, headers=CACHE_FOREVER)

    @app.get("/api/video/{sha256}")
    def video(sha256: str) -> FileResponse:
        path = find_video(sha256)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type)

    @app.get("/api/clip/{sha256}")
    def clip(
        sha256: str,
        start: Annotated[float, Query(ge=0, allow_inf_nan=False)],
        seconds: Annotated[float, Query(gt=0, allow_inf_nan=False)] = 10,
    ) -> FileResponse:
        """Cut a clip out of a video and send it as a download."""
        if seconds > config.max_clip_seconds:
            raise HTTPException(422, f"a clip can be at most {config.max_clip_seconds:g} s long")
        path = find_video(sha256)
        handle, name = tempfile.mkstemp(prefix="framefind-", suffix=".mp4")
        os.close(handle)
        output = Path(name)
        try:
            with clip_slot:
                save_clip(path, start, seconds, output)
        except BaseException as error:
            output.unlink()
            if isinstance(error, VideoError):
                raise HTTPException(422, str(error)) from error
            raise
        clock = format_clock(start).replace(":", "-")
        return FileResponse(
            output,
            media_type="video/mp4",
            filename=f"{path.stem} {clock}.mp4",
            background=BackgroundTask(output.unlink, missing_ok=True),
        )

    return app
