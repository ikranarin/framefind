# framefind

Search your own videos by describing what you want to see. Everything runs locally: the only
network access is downloading the model on first use.

```console
$ framefind search "a barista making coffee" -k 1
0.16  man making coffee.mp4 @ 00:00:07
      ffplay -ss 7 '/home/you/videos/man making coffee.mp4'
```

## Setup

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and ffmpeg (which provides `ffprobe`
and `ffplay`). An NVIDIA GPU is used if present; otherwise the model runs on the CPU, more
slowly.

```sh
uv sync
```

## Usage

```sh
uv run framefind index ~/videos
uv run framefind search "a yellow umbrella"
uv run framefind search "kalabalık bir sokak" --top-k 3
```

Each result shows a similarity score, the video and time, and a command that plays it from
that moment. Scores are only for ranking, not percentages: correct matches here score
between about 0.06 and 0.19.

Run `index` again after adding, changing or deleting videos. Unchanged files are skipped, and
videos deleted from the folder are removed from the index.

| Setting | Default | Override |
|---|---|---|
| Index location | `~/.local/share/framefind` | `--data-dir` (before the command) or `FRAMEFIND_DATA_DIR` |
| Model | `google/siglip2-base-patch16-224` | `FRAMEFIND_MODEL` |
| Frames per second | 1 | `FRAMEFIND_FPS` |

An index keeps the model and frame rate it was built with. To change either, use a new index
location.

## How it works

1. ffmpeg samples one frame per second.
2. SigLIP 2 turns each frame into a vector. FAISS stores the vectors, SQLite the video and
   timestamp of each.
3. A query becomes a vector in the same space. The closest frames win, and hits close
   together in one video are merged into a single moment.

[docs/decisions.md](docs/decisions.md) explains why.

## Results

Baseline with the default settings on an RTX 4050 Laptop GPU with 6 GB: 11 videos, 13.7 minutes,
826 sampled frames. [eval/](eval/README.md) has the queries, labelling rules and script, and
[eval/results/baseline.json](eval/results/baseline.json) every individual result.

### Accuracy

40 requests with a known answer, each asked in English and Turkish. Recall@K is the share with
at least one correct moment in the top K; MRR is the mean of 1 / rank.

| Queries | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| **English** (40) | 95.0% | 97.5% | 97.5% | 0.963 |
| **Turkish** (40) | 80.0% | 95.0% | 97.5% | 0.858 |

Recall@1 by type of query:

| Type | Pairs | English | Turkish |
|---|---|---|---|
| Main scene | 12 | 100% | 100% |
| Specific moment | 14 | 100% | 71% |
| Small object or detail | 8 | 75% | 63% |
| Telling lookalikes apart | 6 | 100% | 83% |

- **Turkish finds the right moment, but ranks it lower.** Six requests came first in English but
  not in Turkish, and none the other way round. By the top 10 the two languages are equal.
- **One request fails in both languages**: the yellow umbrella, a few pixels wide in the
  background. A yellow parasail in another video outranks it. In English, merging also hides
  it: its best frame is 5 seconds from a higher-scoring wrong one.

### Other models and settings

The larger `so400m` model puts 90% of Turkish queries first instead of 80%, with no change in
English, but takes 1.8 times as long to index and 3.8 GB of GPU memory instead of 1 GB.
[eval/results/comparison.md](eval/results/comparison.md) has the full comparison, including
merge windows from 0 to 8 seconds.

### Speed

| Measurement | Result |
|---|---|
| Indexing all 13.7 minutes, model already loaded (median of 3) | 30.4 s |
| Re-index with nothing changed (7 videos) | 0.2 s |
| Loading the model | about 3 s |
| Search with the model loaded (median) | about 9 ms |
| One `search` command, including startup | about 5 s |
| Peak GPU memory | about 1 GB |

### Limitations

- **The evaluation set is small.** One query is 2.5 points of a language's score, most of the new
  footage is aerial, and the labels have not been independently checked. One label
  was corrected after the first run, because a bridge visible in the distance had been missed;
  that raised Recall@1 from 92.5% to 95.0% in English and from 77.5% to 80.0% in Turkish.
- **There are always results.** Searching for something in none of the videos returns the least
  bad matches. A score cutoff would not fix this cleanly: "an airplane on a runway" scored 0.095
  on a tractor in a field, higher than 6 of the 70 correct first results.

## Development

```sh
uv run pytest                 # everything; downloads the model on first run
uv run pytest -m "not slow"   # without the real model
uv run ruff format . && uv run ruff check .
```
