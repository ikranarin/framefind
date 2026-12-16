"""Measure search quality and speed on the labelled queries.

Uses the real indexing and search code, with its own index directory so that the user's
index is never touched.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from framefind.config import Config, FramefindError
from framefind.index import FrameIndex, index_folder
from framefind.search import Moment, search_moments

QUERIES_PATH = Path(__file__).parent / "queries.jsonl"
INDEX_ROOT = Path.home() / ".cache" / "framefind-eval"
LANGUAGES = ("en", "tr")
KS = (1, 5, 10)
DEPTH = max(KS)

Json = dict[str, Any]


def load_queries(path: Path = QUERIES_PATH) -> list[Json]:
    """Read the labelled query pairs."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def first_correct_rank(moments: Sequence[Moment], answers: Sequence[Json]) -> int | None:
    """Return the 1-based position of the first moment inside any answer, or None."""
    for rank, moment in enumerate(moments, 1):
        for answer in answers:
            if (
                moment.path.name == answer["video"]
                and answer["start"] <= moment.timestamp <= answer["end"]
            ):
                return rank
    return None


def summarize(ranks: Sequence[int | None]) -> Json:
    """Return the query count, Recall@K and mean reciprocal rank for a group of queries.

    Recall@K is the share of queries with at least one correct moment in the top K. A
    query whose answer was not found contributes 0 to the mean reciprocal rank.
    """
    found = [rank for rank in ranks if rank is not None]
    summary: Json = {"queries": len(ranks)}
    for k in KS:
        summary[f"recall@{k}"] = sum(rank <= k for rank in found) / len(ranks)
    summary["mrr"] = sum(1 / rank for rank in found) / len(ranks)
    return summary


def summarize_groups(results: Sequence[Json]) -> dict[str, Json]:
    """Summarize answerable queries overall, per language and per type and language."""
    answerable = [result for result in results if result["type"] != "absent"]
    groups: dict[str, list[int | None]] = {"all": [result["rank"] for result in answerable]}
    for result in sorted(answerable, key=lambda result: LANGUAGES.index(result["language"])):
        groups.setdefault(result["language"], []).append(result["rank"])
    for result in answerable:
        name = f"{result['type']} {result['language']}"
        groups.setdefault(name, []).append(result["rank"])
    return {name: summarize(ranks) for name, ranks in groups.items()}


def compare(old: Sequence[Json], new: Sequence[Json]) -> list[str]:
    """Describe what changed between two runs over the same queries."""

    def ranks(results: Sequence[Json]) -> dict[tuple[str, str], int | None]:
        return {
            (result["id"], result["language"]): result["rank"]
            for result in results
            if result["type"] != "absent"
        }

    before, after = ranks(old), ranks(new)
    if before.keys() != after.keys():
        raise FramefindError("the two runs used different queries")

    def within(rank: int | None, k: int) -> bool:
        return rank is not None and rank <= k

    lines = []
    for k in KS:
        gained = sum(within(after[q], k) and not within(before[q], k) for q in before)
        lost = sum(within(before[q], k) and not within(after[q], k) for q in before)
        lines.append(f"top {k}: {gained} gained, {lost} lost, net {gained - lost:+}")
    for query in before:
        if before[query] != after[query]:
            name, language = query
            lines.append(
                f"  {name} ({language}): {before[query] or 'miss'} -> {after[query] or 'miss'}"
            )
    return lines


def run_queries(queries: Sequence[Json], search: Callable[[str], list[Moment]]) -> list[Json]:
    """Search for every query in every language and record the outcome."""
    results = []
    for query in queries:
        for language in LANGUAGES:
            started = time.perf_counter()
            moments = search(query[language])
            elapsed = time.perf_counter() - started
            best = moments[0]
            results.append(
                {
                    "id": query["id"],
                    "type": query["type"],
                    "language": language,
                    "rank": first_correct_rank(moments, query["answers"]),
                    "best": f"{best.path.name} @ {best.timestamp:g}",
                    "score": round(best.score, 4),
                    "ms": round(elapsed * 1000, 2),
                }
            )
    return results


def evaluate(videos: Path, config: Config) -> Json:
    """Index ``videos`` if needed, run all queries and return settings and results."""
    import torch

    from framefind.embed import Embedder

    queries = load_queries()
    wanted = {answer["video"] for query in queries for answer in query["answers"]}
    missing = wanted - {path.name for path in videos.rglob("*")}
    if missing:
        raise FramefindError(f"labelled videos not in {videos}: {', '.join(sorted(missing))}")

    started = time.perf_counter()
    embedder = Embedder(config.model_name)
    embedder.embed_text("warm up")
    load_seconds = time.perf_counter() - started

    started = time.perf_counter()
    report = index_folder(videos, config, lambda: embedder, log=lambda text: print(text))
    index_seconds = time.perf_counter() - started
    if report.failed:
        raise FramefindError("some videos could not be indexed; results would be misleading")
    with FrameIndex(config.data_dir) as index:
        video_count, frame_count = len(index.videos()), len(index)

    results = run_queries(
        queries, lambda text: search_moments(text, config, lambda: embedder, top_k=DEPTH)
    )
    peak_gpu_mb = None
    if torch.cuda.is_available():
        # Reserved rather than allocated: it is what other programs cannot use.
        peak_gpu_mb = round(torch.cuda.max_memory_reserved() / 2**20)
    return {
        "model": config.model_name,
        "fps": config.fps,
        "merge_seconds": config.merge_seconds,
        "videos": video_count,
        "frames": frame_count,
        "model_load_seconds": round(load_seconds, 2),
        # Only meaningful if this run did all the work.
        "index_seconds": round(index_seconds, 2) if report.frames == frame_count else None,
        # Excludes the CUDA context, a few hundred MB; covers indexing only if it ran.
        "peak_gpu_mb": peak_gpu_mb,
        "search_ms_median": round(statistics.median(result["ms"] for result in results), 2),
        "summary": summarize_groups(results),
        "results": results,
    }


def format_run(run: Json) -> str:
    """Render a run as readable text with a Markdown table."""
    indexing = f"{run['index_seconds']} s" if run["index_seconds"] is not None else "reused"
    lines = [
        f"{run['model']}, {run['fps']:g} fps, merge {run['merge_seconds']:g} s, "
        f"{run['videos']} videos, {run['frames']} frames",
        f"model load {run['model_load_seconds']} s, indexing {indexing}, "
        f"search {run['search_ms_median']} ms (median, model loaded), "
        f"peak GPU memory {run['peak_gpu_mb']} MB",
        "",
        "| Group | Queries | " + " | ".join(f"R@{k}" for k in KS) + " | MRR |",
        "|---|---|" + "---|" * (len(KS) + 1),
    ]
    for name, row in run["summary"].items():
        recalls = " | ".join(f"{row[f'recall@{k}']:.1%}" for k in KS)
        lines.append(f"| {name} | {row['queries']} | {recalls} | {row['mrr']:.3f} |")

    lines += ["", "Not ranked first:"]
    for result in run["results"]:
        if result["type"] != "absent" and result["rank"] != 1:
            lines.append(
                f"  {result['id']} ({result['language']}): {result['rank'] or 'miss'}, "
                f"top was {result['best']}"
            )
    lines += ["", "Best score for queries with no answer:"]
    for result in run["results"]:
        if result["type"] == "absent":
            lines.append(f"  {result['score']:.3f} {result['id']} ({result['language']})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the evaluation from the command line."""
    defaults = Config.from_env({})
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", type=Path, help="folder with the labelled videos")
    parser.add_argument("--model", default=defaults.model_name)
    parser.add_argument("--fps", type=float, default=defaults.fps)
    parser.add_argument("--merge-seconds", type=float, default=defaults.merge_seconds)
    parser.add_argument("--output", type=Path, help="write the full results as JSON")
    parser.add_argument("--compare", type=Path, help="earlier --output file to compare with")
    args = parser.parse_args(argv)
    try:
        config = dataclasses.replace(
            defaults,
            data_dir=INDEX_ROOT / f"{args.model.replace('/', '--')}-{args.fps:g}fps",
            model_name=args.model,
            fps=args.fps,
            merge_seconds=args.merge_seconds,
        )
        run = evaluate(args.videos, config)
        print(format_run(run))
        if args.compare:
            old = json.loads(args.compare.read_text(encoding="utf-8"))
            print(f"\nCompared with {args.compare}:")
            print("\n".join(compare(old["results"], run["results"])))
    except FramefindError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(run, ensure_ascii=False, indent=1)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
