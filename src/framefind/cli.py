"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from framefind.config import Config, FramefindError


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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        Config.from_env(data_dir=args.data_dir)
        raise FramefindError(f"'{args.command}' is not implemented yet")
    except FramefindError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
