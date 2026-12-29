# framefind

Find a moment in your own videos by describing it. "The palace on the hill", "kahve yapan
biri", or a photo of something similar: framefind shows where it appears and plays it from that
second.

![Searching for a palace in Turkish, jumping to another match on the timeline, then finding similar moments](docs/images/demo.gif)

- **Search in English or Turkish**, by what is visible. No tags, no file names, no transcripts.
- **Search with a photo**: drop it on the page, paste it, or pick a file.
- **See where a video matches.** Every result has a timeline of the whole video; the peaks are
  the parts that fit your search. Click one to jump there.
- **Find more like this** from any result, or search inside a single video.
- **Save a clip** of 10 seconds around a moment, as an MP4 that plays anywhere.
- **Private.** Everything runs on your computer. The only network access is downloading the
  model (4.5 GB) on first use.

## Setup

Requires Linux, macOS (Apple silicon) or WSL2. It does not run directly on Windows, because it
locks the index with `fcntl`, which Windows does not have; use WSL2 there. It is developed and
tested on Ubuntu 24.04 under WSL2, and has not been tested on macOS.

Also requires Python 3.12, [uv](https://docs.astral.sh/uv/) and ffmpeg (which provides `ffprobe`
and `ffplay`). An NVIDIA GPU is used if present; otherwise the model runs on the CPU, more
slowly.

```sh
git clone https://github.com/ikranarin/framefind.git
cd framefind
uv sync
```

## Usage

```sh
uv run framefind index ~/videos    # once, and again after adding or deleting videos
uv run framefind serve             # then open http://127.0.0.1:8000
```

### In the browser

| To | Do this |
|---|---|
| Preview a moment without opening it | Rest the pointer on it |
| Go to the next or previous moment | <kbd>↓</kbd> <kbd>↑</kbd> |
| Start a new search | <kbd>/</kbd> |
| Close the player | <kbd>Esc</kbd> |

The example searches on the start page are picked to match your own videos. The first time the
server runs, they take about 15 seconds to appear.

If the browser cannot play a file, as with some MKV and AVI videos, the page shows an `ffplay`
command instead. Saving a clip works for those files too.

The server accepts connections from this computer only, serves only indexed videos, and does
not log queries. It can stay open while `index` runs: new videos appear by themselves. Use
`--port` if 8000 is taken.

### In the terminal

```console
$ uv run framefind search "a barista making coffee" -k 1
0.15  man making coffee.mp4 @ 00:00:00
      ffplay -ss 0 '/home/you/videos/man making coffee.mp4'
```

```sh
uv run framefind search --image photo.jpg    # moments that look like a picture
uv run framefind list                        # what is indexed
```

Each result shows a similarity score, the video and time, and a command that plays it from
that moment. Scores are only for ranking, not percentages: correct matches for a description
score between about 0.05 and 0.21, and matches for a photo much higher.

### Updating the index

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

No videos at hand? The recording above uses the second of these three from Pexels. Download them
into one folder:

| File name | Video |
|---|---|
| `mississippi_river_montage.mp4` | <https://www.pexels.com/video/a-video-montage-of-locations-around-mississippi-river-4060782/> |
| `lisbon_sintra_aerial.mp4` | <https://www.pexels.com/video/4823566/> |
| `cancun_beach_montage.mp4` | <https://www.pexels.com/video/a-video-montage-of-a-beach-in-cancun-7136306/> |

```sh
uv run framefind index ~/videos/framefind-demo
uv run framefind serve
```

Then open <http://127.0.0.1:8000> and try "a red and yellow palace on a forested hill", "nehirde
uzun bir yük mavnası" (a long cargo barge on a river) or "a hotel with swimming pools seen from
above".

## How it works

1. ffmpeg samples one frame per second.
2. SigLIP 2 turns each frame into a vector. FAISS stores the vectors, SQLite the video and
   timestamp of each.
3. A description or photo becomes a vector in the same space. The closest frames win, and hits
   close together in one video are merged into a single moment.
4. The timeline is the same comparison, shown for every frame of the video.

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
| Search by description (median of 92 queries) | 224 ms |
| Search by photo (median of 7) | 2.1 s, plus about 2.5 s for the first |
| More like this (median of 12) | 7 ms |
| Saving a 10 s clip | 2 to 3 s for 720p, 14 s for 4K |
| Preview image, first time | 0.14 s for 720p, 0.55 s for 4K (medians) |
| Preview image, saved from before | about 1 ms |
| Memory | 2.7 GB of RAM, 4.5 GB after the first photo search; no GPU memory |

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

## License

[MIT](LICENSE). The test and demo videos are not part of this repository and have their own
licenses.
