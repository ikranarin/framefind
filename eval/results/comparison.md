# Model and merge window comparison

**Outcome:** the default model changed from base 224 to so400m 384; the merge window stayed at 5 s.
"Default" below means the settings before that change.

Same 40 query pairs, 11 videos and 826 frames as the baseline, at 1 frame per second on an RTX
4050 Laptop GPU with 6 GB. All models are SigLIP 2.

**Decision rule, set before measuring:** change a default only if at least 4 more queries,
net over both languages, get a correct result.

## Models

Merge window 5 s (the default). Speed figures are medians of three runs, each indexing from
scratch.

| | base, 224 px (default) | base, 384 px | so400m, 384 px |
|---|---|---|---|
| Recall@1 English | 95.0% | 95.0% | 95.0% |
| Recall@1 Turkish | 80.0% | 80.0% | **90.0%** |
| Recall@5 English | 97.5% | 95.0% | 97.5% |
| Recall@5 Turkish | 95.0% | 92.5% | **97.5%** |
| Recall@10 English | 97.5% | 95.0% | 97.5% |
| Recall@10 Turkish | 97.5% | 95.0% | 97.5% |
| MRR English | **0.963** | 0.950 | 0.955 |
| MRR Turkish | 0.858 | 0.847 | **0.927** |
| Net change in correct first results | - | 0 (1 gained, 1 lost) | **+4** (5 gained, 1 lost) |
| Indexing | 30.4 s | 32.1 s | 53.6 s |
| Search, model loaded | 9.6 ms | 10.0 ms | 17.0 ms |
| Full `search` command | 5.4 s | 5.2 s | 6.2 s |
| Peak GPU memory | 1.0 GB | 1.6 GB | 3.8 GB |
| Download | 1.5 GB | 1.5 GB | 4.5 GB |

Indexing excludes loading the model. Peak memory is what PyTorch reserved while indexing 64
frames at a time; the CUDA context adds to it.

- **so400m meets the rule exactly, at +4.** All of the gain is in Turkish, in specific moments and
  lookalikes. The one loss is the statue query in Turkish, where a nearly black frame from the
  end of the same shot comes first. With 5 gained and 1 lost, chance is still a possible
  explanation (two-sided sign test, p = 0.22).
- **More resolution alone did not help.** base at 384 px did not improve first results. With the
  5-second window it also lost the headscarf query in both languages; with 3 seconds that
  query is back in the top 10.
- **Small objects stay hard.** No model puts the yellow umbrella first.

## Merge window

Recall over both languages (80 queries). Recall@1 does not depend on the window, because the
best frame is never merged away: it is 87.5% for both base models and 92.5% for so400m.

| Window | base 224: R@5 | R@10 | base 384: R@5 | R@10 | so400m: R@5 | R@10 |
|---|---|---|---|---|---|---|
| 0 s | 91.2% | 93.8% | 88.8% | 95.0% | 96.2% | 97.5% |
| 1 s | 91.2% | 97.5% | 92.5% | 97.5% | 97.5% | 98.8% |
| 2 s | 96.2% | 98.8% | 95.0% | 100.0% | 98.8% | 100.0% |
| 3 s | 96.2% | 100.0% | 95.0% | 100.0% | 97.5% | 100.0% |
| **5 s** (default) | 96.2% | 97.5% | 93.8% | 95.0% | 97.5% | 97.5% |
| 8 s | 97.5% | 98.8% | 93.8% | 95.0% | 95.0% | 95.0% |

Merging is worth having: without it, near-identical frames push other answers out of the top
5. For the default model no window reaches the rule. 3 seconds gives 100% Recall@10 with every
model, but compared with 5 seconds that is only the yellow umbrella in two languages, plus the
headscarf query for base 384.

## Reproducing

```sh
uv run python eval/evaluate.py ~/videos/framefind-test \
    --model google/siglip2-so400m-patch14-384 --merge-seconds 5 \
    --compare eval/results/base-224.json
```

Per-query results: [base-224.json](base-224.json), [base-384.json](base-384.json),
[so400m-384.json](so400m-384.json).
