# Evaluation set

`queries.jsonl` holds one query pair per line: the same request in English and Turkish, and
every moment in the test videos that answers it.

| Field | Meaning |
|---|---|
| `id` | Short unique name |
| `type` | `scene` (main subject of a video or long section), `moment` (a specific part), `detail` (small object or attribute), `similar` (must be told apart from lookalikes), `absent` (in none of the videos) |
| `seen_before` | Derived from a query already tried in week 1, so its results were known when labelling |
| `en`, `tr` | The query in each language |
| `answers` | Video file names with inclusive `start` and `end` in whole seconds; empty for `absent` |

## Labelling rules

- Labels come from looking at one frame per second, before running any search on this set.
- Every clearly visible occurrence is an answer. A subject that is only a speck in the
  distance is not.
- A cross-fade frame counts if the subject is recognizable in it.
- A label mistake found later is fixed in its own commit, and every configuration being
  compared is measured again.

The videos are not in the repository. Five pairs (`foamy-waves`, `rainy-umbrellas`,
`blue-cap`, `headscarf-shawl` and `cups-on-shelves`) were reworded from week 1 because the
original wording was vague, unnatural, inaccurate or matched scenes it was not meant to.

## Test videos

| File name | Source |
|---|---|
| `cancun_beach_montage.mp4` | [Pexels 7136306](https://www.pexels.com/video/a-video-montage-of-a-beach-in-cancun-7136306/) |
| `green_heron_nature.mp4` | [Pexels 9401427](https://www.pexels.com/video/9401427/) |
| `lisbon_sintra_aerial.mp4` | [Pexels 4823566](https://www.pexels.com/video/4823566/) |
| `mississippi_river_montage.mp4` | [Pexels 4060782](https://www.pexels.com/video/a-video-montage-of-locations-around-mississippi-river-4060782/) |
| `cat.mp4` | Pexels (link not recorded) |
| `christmas tree in home.mp4` | Pexels (link not recorded) |
| `crowded street.mp4` | Pexels (link not recorded) |
| `flower shop.mp4` | Pexels (link not recorded) |
| `man making coffee.mp4` | Pexels (link not recorded) |
| `sea and sky.mp4` | Pexels (link not recorded) |
| `snowy lake.mp4` | Pexels (link not recorded) |

## Running it

```sh
uv run python eval/evaluate.py ~/videos/framefind-test --output eval/results/new.json
uv run python eval/evaluate.py ~/videos/framefind-test --merge-seconds 2 \
    --compare eval/results/so400m-384.json
```

Only the labelled videos should be in the folder: any other video can push correct answers
down. `results/so400m-384.json` is the run with the current defaults. Indexes are kept in `~/.cache/framefind-eval`, separate from your own, and reused
between runs with the same model and frame rate.

- **Recall@K**: share of queries with at least one correct moment in the top K.
- **MRR**: mean of 1 / rank of the first correct moment, counting 0 if it is not in the top 10.

`absent` queries are left out of both; only their best scores are listed.
