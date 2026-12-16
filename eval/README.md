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

The videos are not in the repository. Five pairs (`foamy-waves`, `rainy-umbrellas`, `blue-cap`,
`headscarf-shawl` and `cups-on-shelves`) were reworded from week 1 because the original wording was vague, unnatural,
inaccurate or matched scenes it was not meant to.
