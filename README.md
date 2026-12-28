# framefind

![Searching for a cargo barge in Turkish, then playing the best match from that moment](docs/images/demo.gif)

Search your own videos by describing what you want to see. Everything runs locally: the only
network access is downloading the model (4.5 GB) on first use.

```console
$ framefind search "a barista making coffee" -k 1
0.15  man making coffee.mp4 @ 00:00:00
      ffplay -ss 0 '/home/you/videos/man making coffee.mp4'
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
uv run framefind serve
```

Each result shows a similarity score, the video and time, and a command that plays it from
that moment. Scores are only for ranking, not percentages: correct matches here score
between about 0.05 and 0.21.

`serve` opens the same search in the browser, at <http://127.0.0.1:8000> (change the port with
`--port`). Results have preview images, and clicking one plays the video from that moment. The
model is loaded once, when the server starts. If the browser cannot play a file, as with some
MKV and AVI videos, the page shows the `ffplay` command instead.

The server accepts connections from this computer only, serves only indexed videos, and does
not log queries. It can stay open while `index` runs: new videos appear in the next search.

Run `index` again after adding, changing or deleting videos. Unchanged files are skipped, and
videos deleted from the folder are removed from the index.

| Setting | Default | Override |
|---|---|---|
| Index location | `~/.local/share/framefind` | `--data-dir` (before the command) or `FRAMEFIND_DATA_DIR` |
| Model | `google/siglip2-so400m-patch14-384` | `FRAMEFIND_MODEL` |
| Frames per second | 1 | `FRAMEFIND_FPS` |
| Device for the web server's model | `cpu` | `FRAMEFIND_SERVE_DEVICE`, for example `cuda` |

An index keeps the model and frame rate it was built with. To change either, use a new index
location, or delete the old one and index again.

## Try it with the demo videos

The example searches on the web page were chosen for these three videos from Pexels. Download
them into one folder under these names:

| File name | Video |
|---|---|
| `mississippi_river_montage.mp4` | <https://www.pexels.com/video/a-video-montage-of-locations-around-mississippi-river-4060782/> |
| `lisbon_sintra_aerial.mp4` | <https://www.pexels.com/video/4823566/> |
| `cancun_beach_montage.mp4` | <https://www.pexels.com/video/a-video-montage-of-a-beach-in-cancun-7136306/> |

```sh
uv run framefind index ~/videos/framefind-demo
uv run framefind serve
```

Then open <http://127.0.0.1:8000> and click an example. With other videos the examples still
return results, but not meaningful ones.

## How it works

1. ffmpeg samples one frame per second.
2. SigLIP 2 turns each frame into a vector. FAISS stores the vectors, SQLite the video and
   timestamp of each.
3. A query becomes a vector in the same space. The closest frames win, and hits close
   together in one video are merged into a single moment.

[docs/decisions.md](docs/decisions.md) explains why.

## Results

Default settings on an RTX 4050 Laptop GPU with 6 GB: 11 videos, 13.7 minutes, 826 sampled
frames. [eval/](eval/README.md) has the queries, labelling rules and script, and
[eval/results/so400m-384.json](eval/results/so400m-384.json) every individual result.

### Accuracy

40 requests with a known answer, each asked in English and Turkish. Recall@K is the share with
at least one correct moment in the top K; MRR is the mean of 1 / rank.

| Queries | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| **English** (40) | 95.0% | 97.5% | 97.5% | 0.955 |
| **Turkish** (40) | 90.0% | 97.5% | 97.5% | 0.927 |

Recall@1 by type of query:

| Type | Pairs | English | Turkish |
|---|---|---|---|
| Main scene | 12 | 100% | 100% |
| Specific moment | 14 | 100% | 93% |
| Small object or detail | 8 | 75% | 63% |
| Telling lookalikes apart | 6 | 100% | 100% |

- **Small objects and details are the weak spot** in both languages. The yellow umbrella, a few
  pixels wide in the background, is not in the top 10 in either.
- **Turkish is close to English.** Two requests came first in English but not in Turkish, and
  none the other way round.

### Speed

| Measurement | Result |
|---|---|
| Indexing all 13.7 minutes, model already loaded (median of 3) | 53.6 s |
| Re-index with nothing changed | 0.2 s |
| Loading the model | about 4 s |
| Search with the model loaded (median) | 17 ms |
| One `search` command, including startup | about 6 s |
| Peak GPU memory | 3.8 GB |

The web server, with its default of running on the CPU (Core i7-13700H):

| Measurement | Result |
|---|---|
| Starting, including the model | about 4 s |
| Search (median of 92 queries) | 224 ms |
| Preview image, first time | 0.14 s for 720p, 0.55 s for 4K (medians) |
| Preview image, saved from before | about 1 ms |
| Memory | 2.7 GB of RAM, no GPU memory |

### A lighter model

`google/siglip2-base-patch16-224` indexes in 57% of the time and needs 1 GB of GPU memory. It
matches the default in English, but puts only 80% of Turkish queries first. Consider it for a
smaller GPU or for running on the CPU:

```sh
export FRAMEFIND_MODEL=google/siglip2-base-patch16-224
```

It needs its own index. [eval/results/comparison.md](eval/results/comparison.md) has the full
comparison, including merge windows from 0 to 8 seconds.

### Limitations

- **The evaluation set is small.** One query is 2.5 points of a language's score, most of the new
  footage is aerial, and the labels have not been independently checked. One label
  was corrected after the first run, because a bridge visible in the distance had been missed.
- **There are always results.** Searching for something in none of the videos returns the least
  bad matches. A score cutoff would not fix this cleanly: the Turkish query for "an airplane on a
  runway" scored 0.066 on a sea view, higher than 2 of the 74 correct first results.

## Development

```sh
uv run pytest                 # everything; downloads the model on first run
uv run pytest -m "not slow"   # without the real model
uv run ruff format . && uv run ruff check .
```
