"""Command-line interface."""

from __future__ import annotations

import argparse
import shutil
import socket
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from framefind.config import Config, FramefindError
from framefind.index import FrameIndex, index_folder
from framefind.ingest import read_image
from framefind.search import format_clock, search_moments

if TYPE_CHECKING:
    from framefind.embed import Embedder


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _port(text: str) -> int:
    value = int(text)
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError("must be between 0 and 65535")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``framefind`` command."""
    parser = argparse.ArgumentParser(
        prog="framefind", description="Search your local videos with natural language."
    )
    parser.add_argument(
        "--data-dir", type=Path, help="index location (default: ~/.local/share/framefind)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="index every video in a folder")
    index.add_argument("folder", type=Path)

    search = commands.add_parser("search", help="find moments matching a description")
    wanted = search.add_mutually_exclusive_group(required=True)
    wanted.add_argument("query", nargs="?", help="what to look for, in your own words")
    wanted.add_argument("--image", type=Path, help="look for moments similar to this picture")
    search.add_argument(
        "-k", "--top-k", type=_positive_int, default=Config.top_k, help="default: %(default)s"
    )

    commands.add_parser("list", help="show the indexed videos")

    serve = commands.add_parser("serve", help="search in the browser")
    serve.add_argument(
        "-p", "--port", type=_port, default=Config.serve_port, help="default: %(default)s"
    )
    return parser


def _load_embedder(config: Config) -> Embedder:
    # Imported late: torch and transformers take seconds to load, and neither
    # --help nor an index run with nothing to do needs them.
    from framefind.embed import Embedder

    return Embedder(config.model_name)


def run_index(folder: Path, config: Config) -> int:
    """Index a folder and print a summary; returns 1 if any video failed."""
    started = time.monotonic()
    live = sys.stdout.isatty()

    def clear() -> None:
        if live:
            print("\r\x1b[K", end="")

    def log(text: str) -> None:
        clear()
        print(text, flush=True)

    def show_progress(text: str) -> None:
        if live:  # one line that keeps changing; no use in a file or a pipe
            clear()
            print(text[: shutil.get_terminal_size().columns - 1], end="", flush=True)

    try:
        report = index_folder(
            folder, config, lambda: _load_embedder(config), log=log, on_progress=show_progress
        )
    finally:
        clear()
    print(
        f"{report.indexed} indexed ({report.frames} frames), {report.unchanged} unchanged, "
        f"{report.removed} removed, {len(report.failed)} failed "
        f"in {time.monotonic() - started:.1f} s"
    )
    return 1 if report.failed else 0


def run_list(config: Config) -> int:
    """Print the indexed videos with their lengths."""
    with FrameIndex(config.data_dir) as index:
        videos = index.library()
    for video in videos:
        missing = "" if video.path.is_file() else "  (file is gone)"
        print(f"{format_clock(video.length)}  {video.path}{missing}")
    total = format_clock(sum(video.length for video in videos))
    print(f"{len(videos)} videos, {total} in total, {sum(v.frames for v in videos)} frames")
    return 0


def run_search(query: str | Path, top_k: int, config: Config) -> int:
    """Print the best moments for a description or picture, each with a command to play it."""
    if isinstance(query, Path):
        try:
            query = read_image(query.read_bytes())
        except OSError as error:
            raise FramefindError(f"cannot open {query}: {error.strerror}") from None
    elif not query.strip():
        raise FramefindError("the query is empty")
    moments = search_moments(query, config, lambda: _load_embedder(config), top_k)
    if not moments:
        print("The index contains no videos.")
    for moment in moments:
        print(f"{moment.score:.2f}  {moment.path.name} @ {moment.clock}")
        print(f"      {moment.play_command}")
    return 0


def open_socket(port: int) -> socket.socket:
    """Listen on this computer only; port 0 picks a free one."""
    # Without the explicit protocol asyncio leaves TCP_NODELAY off, which adds 40 ms per reply.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", port))
        # Before the slow model load, so that a second server fails at once.
        listener.listen()
    except OSError as error:
        listener.close()
        raise FramefindError(
            f"cannot use port {port} ({error.strerror}); try another with --port"
        ) from None
    return listener


def run_serve(port: int, config: Config) -> int:
    """Run the web server until it is interrupted."""
    with open_socket(port) as listener:
        import uvicorn

        from framefind.api import create_app
        from framefind.embed import QueryEmbedder

        def load() -> QueryEmbedder:
            print("loading model...", flush=True)
            return QueryEmbedder(config.model_name, config.serve_device)

        def announce() -> None:
            address = f"http://127.0.0.1:{listener.getsockname()[1]}"
            print(f"framefind is ready at {address} (Ctrl+C to stop)", flush=True)

        app = create_app(config, load, on_ready=announce)
        # Warnings only: the access log would record every query.
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        config = Config.from_env(data_dir=args.data_dir)
        if args.command == "index":
            return run_index(args.folder, config)
        if args.command == "serve":
            return run_serve(args.port, config)
        if args.command == "list":
            return run_list(config)
        return run_search(args.image or args.query, args.top_k, config)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except FramefindError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
