"""Local web server: search, preview images and video playback.

Videos are addressed by the hash of their content and only served if they are in the
index, so no request can name a file on disk.
"""

from __future__ import annotations

import mimetypes
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from framefind.config import Config, FramefindError
from framefind.index import LiveIndex
from framefind.ingest import VideoError, save_frame
from framefind.search import Moment, TextEmbedder, find_moments

PAGE = Path(__file__).parent / "web" / "index.html"
THUMBNAIL_SIZE = (640, 480)
# A thumbnail's address contains the video's content hash, so it never changes.
CACHE_FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}


def _describe(moment: Moment) -> dict[str, Any]:
    return {
        "name": moment.path.name,
        "timestamp": moment.timestamp,
        "clock": moment.clock,
        "score": round(moment.score, 4),
        "video_url": f"/api/video/{moment.sha256}",
        "thumb_url": f"/api/thumb/{moment.sha256}/{moment.timestamp}.jpg",
        "play_command": moment.play_command,
    }


def create_app(
    config: Config,
    load_embedder: Callable[[], TextEmbedder],
    on_ready: Callable[[], None] = lambda: None,
) -> FastAPI:
    """Create the web application; the model is loaded once, when the server starts."""
    index = LiveIndex(config)
    thumbnails = config.data_dir / "thumbnails"
    # A page of results asks for many at once, and decoding 4K video is heavy.
    thumbnail_slots = threading.Semaphore(4)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.embedder = await run_in_threadpool(load_embedder)
        # The first query is slower than the rest; take that hit before anyone waits.
        await run_in_threadpool(app.state.embedder.embed_text, "warm up")
        on_ready()
        yield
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

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(PAGE, headers={"Cache-Control": "no-cache"})

    @app.get("/api/search")
    def search(
        q: Annotated[str, Query(max_length=500)],
        k: Annotated[int, Query(ge=1, le=100)] = config.serve_top_k,
    ) -> dict[str, Any]:
        if not q.strip():
            raise HTTPException(400, "the query is empty")
        started = time.perf_counter()
        vector = app.state.embedder.embed_text(q)
        with index.open() as current:
            moments = find_moments(current, vector, config.merge_seconds, k)
        elapsed = (time.perf_counter() - started) * 1000
        return {"ms": round(elapsed, 1), "results": [_describe(moment) for moment in moments]}

    @app.get("/api/thumb/{sha256}/{timestamp:float}.jpg")
    def thumbnail(sha256: str, timestamp: float) -> FileResponse:
        path = find_video(sha256)
        with index.open() as current:
            if not current.has_frame(sha256, timestamp):
                raise HTTPException(404, "frame not found")
        image = thumbnails / sha256 / f"{timestamp}.jpg"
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

    return app
