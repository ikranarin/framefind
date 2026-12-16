"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from framefind.config import Config, FramefindError
from framefind.index import index_folder
from framefind.search import search_moments

if TYPE_CHECKING:
    from framefind.embed import Embedder


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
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
    search.add_argument("query")
    search.add_argument(
        "-k", "--top-k", type=_positive_int, default=Config.top_k, help="default: %(default)s"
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
    report = index_folder(
        folder, config, lambda: _load_embedder(config), log=lambda text: print(text, flush=True)
    )
    print(
        f"{report.indexed} indexed ({report.frames} frames), {report.unchanged} unchanged, "
        f"{report.removed} removed, {len(report.failed)} failed "
        f"in {time.monotonic() - started:.1f} s"
    )
    return 1 if report.failed else 0


def run_search(query: str, top_k: int, config: Config) -> int:
    """Print the best moments for a query, each with a command to play it."""
    if not query.strip():
        raise FramefindError("the query is empty")
    moments = search_moments(query, config, lambda: _load_embedder(config), top_k)
    if not moments:
        print("The index contains no videos.")
    for moment in moments:
        print(f"{moment.score:.2f}  {moment.path.name} @ {moment.clock}")
        print(f"      {moment.play_command}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        config = Config.from_env(data_dir=args.data_dir)
        if args.command == "index":
            return run_index(args.folder, config)
        return run_search(args.query, args.top_k, config)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except FramefindError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
