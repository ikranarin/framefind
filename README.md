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
between about 0.07 and 0.16.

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

## First results

Measured on 7 short phone-style clips (88 seconds in total, 720p to 4K), on an RTX 4050 Laptop
GPU with 6 GB. This is a sanity check, not a benchmark: the set is tiny and most clips show
a single scene.

### Speed

| Measurement | Result |
|---|---|
| First index, 93 frames, including model load | 20.3 s |
| Slowest clip (27 s of 4K at 60 fps) | 7.1 s |
| Re-index with nothing changed | 0.2 s |
| One `search` command | about 5 s, nearly all of it loading the model |
| Search with the model already loaded (median) | 6–7 ms |
| Peak GPU memory | about 1 GB |

### English and Turkish queries

14 query pairs with the expected answer chosen by looking at the frames before searching.
One label was corrected afterwards: the headscarf query's second result was right, but that
moment had been missed when labelling. "Rank" is the position of the first correct moment in
the top 5.

| English | Rank | Turkish | Rank |
|---|---|---|---|
| a cat with blue eyes | 1 | mavi gözlü bir kedi | 1 |
| a Christmas tree with lights | 1 | ışıklı bir yılbaşı ağacı | 1 |
| a crowded street | 1 | kalabalık bir sokak | 1 |
| a flower stall at a market | 1 | pazarda bir çiçek tezgahı | 1 |
| a barista making coffee | 1 | kahve yapan bir barista | 1 |
| waves in the sea under a cloudy sky | 1 | bulutlu gökyüzü altında dalgalı deniz | 1 |
| a house in the snow | 1 | karlar içinde bir ev | 1 |
| a globe on a wooden table | 1 | ahşap masanın üzerinde bir dünya küresi | 1 |
| a rainy day | 1 | yağmurlu bir gün | 1 |
| a man wearing a light blue beret | 1 | açık mavi bereli bir adam | 1 |
| cups on shelves | 1 | raflarda fincanlar | **4** |
| a person in a hood blocking the camera | 1 | kameranın önünü kapatan kapüşonlu biri | **3** |
| a woman wearing a headscarf | **2** | başörtülü bir kadın | **2** |
| a yellow umbrella | **not found** | sarı bir şemsiye | **not found** |

| | English | Turkish |
|---|---|---|
| Correct moment ranked first | 12 of 14 | 10 of 14 |
| Correct moment in the top 5 | 13 of 14 | 13 of 14 |
| Mean score of the best frame in the right video | 0.121 | 0.103 |
| Mean lead over the best frame from any other video | 0.063 | 0.035 |

Turkish works well for the main subject of a scene. It is less certain than English: the
right video leads by about half as much, and two queries about details or more complex
situations slipped from first place.

### Known limitations

- **Small objects are hard.** Frames are shrunk to 224 × 224 pixels, so the yellow umbrella in
  the background of the flower market is only a few pixels wide.
- **Merging can hide a correct moment.** The umbrella is visible at 0–2 s. In English, the frame
  at 0 s ranked fourth, but was dropped for being within 5 seconds of a better-scoring wrong
  frame. The 5-second window needs tuning against a proper evaluation set.
- **There are always results.** A search for something that is in none of the videos still
  returns the least bad matches. "A dog playing football" scored 0.02.

## Development

```sh
uv run pytest                 # everything; downloads the model on first run
uv run pytest -m "not slow"   # without the real model
uv run ruff format . && uv run ruff check .
```
