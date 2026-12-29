# Design decisions

Why framefind works the way it does, and what would make us change each choice.

## Model: SigLIP 2 so400m, 384 px, half precision

`google/siglip2-so400m-patch14-384` maps images and text into the same vector space, so a
text query can be compared directly with video frames. It is multilingual, so queries are
not limited to English.

We started with the smaller `base-patch16-224` and changed after measuring both on the
[evaluation set](../eval/results/comparison.md):

| | base 224 | so400m 384 |
|---|---|---|
| Correct moment first, English | 95% | 95% |
| Correct moment first, Turkish | 80% | 90% |
| Indexing 13.7 minutes of video | 30 s | 54 s |
| Peak GPU memory | 1.0 GB | 3.8 GB |

- The rule, set in advance, was a net gain of at least 4 queries. so400m gained exactly 4, all
  in Turkish. On a set this small that is encouraging, not conclusive.
- Turkish search matters for this project, and slower indexing is paid once per video.
- It fits on a 6 GB GPU, but leaves no room for the re-ranking model. The two must never be
  loaded together, which was already a rule.
- `base-patch16-384` was also tried. Higher resolution alone did not help.

Two details matter for quality. Queries are lowercased and padded to 64 tokens, because the
model was trained that way. Scores are only useful for ranking: a low number such as 0.06 can
be a correct match, and unrelated queries still return their least bad frames.

**Revisit when** a larger evaluation set contradicts the gain, or indexing time becomes a problem.

## Sampling: 1 frame per second

Neighbouring frames are nearly identical, so embedding all 30 per second would cost about 30
times more for little new information. One per second finds anything on screen for at least a
second, and keeps the index small: 3,600 vectors per hour of video.

The cost is that events shorter than a second can be missed.

ffmpeg's `fps` filter is run with `round=up`. In a test clip whose brightness encodes time,
the default setting returned frames about 0.4 s later than their timestamp; `round=up`
matched exactly.

**Revisit when** short events are missed. Changing the rate means re-indexing.

## Search: exact FAISS (`IndexFlatIP`)

Every query is compared with every frame. Vectors have length 1, so the inner product is
the cosine similarity.

- Results are exact, so a bad result is the model's fault, never the index's.
- There is nothing to train or tune, and videos can be removed easily.
- 100 hours of video is 360,000 vectors of 1,152 floats, about 1.7 GB of memory.

Approximate indexes (IVF, HNSW) are faster at large scale but can miss matches and add
parameters to tune.

**Revisit when** search time or memory becomes a problem, likely in the millions of frames.

## Metadata: SQLite is the source of truth

FAISS stores only vectors and ids; SQLite maps each id to a video and timestamp. Two files
can fall out of step if the program is killed while saving. FAISS is therefore written first
and SQLite committed second, and the next `index` run removes or re-indexes anything that
does not match.

The index also records its model and sampling rate, and refuses to mix them: vectors from
different models are not comparable.

## Change detection: size and mtime first, then hash

A file whose size and modification time are unchanged is skipped without being read. If
either differs, its SHA-256 decides whether it needs re-indexing, so merely touching a
file costs one read rather than a full re-embed. New files are hashed once, to have
something to compare with later.

The blind spot is an edit that preserves both size and modification time, which is rare.

## Results: moments, not frames

A 20-second scene produces about 20 similar hits. After picking the best frame, other hits
in the same video within 5 seconds of it are dropped, so results show different moments. A
scene longer than that can still appear more than once.

The first real test showed the cost: a correct frame was dropped because a better-scoring
wrong one was 5 seconds away.

We then measured windows from 0 to 8 seconds on the
[evaluation set](../eval/results/comparison.md). Not merging at all clearly hurt. 3 seconds
did slightly better than 5, but only on one request, below the 4-query rule, so 5 stayed.

**Revisit when** a larger evaluation set shows a clearer difference.

## Web server: text model only, on the CPU

Searching needs a vector for the query; the frames already have theirs. The server therefore
loads only the text half of the model. On all 92 evaluation queries it gives the same ranks
as the full model.

| Text model on | Time per query | Memory |
|---|---|---|
| GPU | 7 to 13 ms | 1.4 GB of GPU memory, plus about 0.3 GB for CUDA |
| CPU | 185 to 230 ms | 2.6 GB of RAM |

The aim, set in advance, was about 200 ms on the CPU, and the result is right at that limit.
GPU memory decided it. Indexing next to a GPU text model did work, but peaked at 5.6 of 6.1
GB, which leaves little margin and no room for a re-ranking model. A quarter of a second is
still quick for someone typing a query. `FRAMEFIND_SERVE_DEVICE=cuda` switches it.

**Revisit when** re-ranking is added, or searches start to feel slow.

Searching by photo needs the image half as well. It is loaded for the first photo rather than at
startup, because it adds 1.8 GB of RAM that most sessions never use. A photo then takes about 2
seconds on the CPU. "More like this" needs no model at all: the frame's vector is in the index.

## Timeline: every frame's score, on one scale

Each result shows how well the whole video matches, as up to 240 bars. A bar is the best score in
its stretch, not the average, so that a two-second match in a long video stays visible.

All videos in one search share a scale, from the median score to the best one. A video without a
good match therefore looks flat next to one that has it, and half of all frames count as "no
match". Scores have no absolute meaning, so a fixed scale would mislead.

Computing it takes about 5 ms for all 11 test videos, because the vectors are already in memory.

## Example searches: chosen by the index

Fixed examples only make sense for the videos they were written for. The server instead compares
48 everyday phrases with the index and offers those that match best, at most one per video until
every matching video has one.

The minimum score is 0.10. On the test videos 17 phrases pass it. Looking at their best frames, 16
fit, and "someone cooking" is a man making coffee. Just below it the errors start: "a lighthouse"
(0.094) is a castle on a distant hill. This is not a cutoff for searches:
there, correct matches score as low as 0.05.

**Revisit when** the model changes, since scores are not comparable between models.

## Clips: re-encoded

Copying the video stream would be instant, but a copy can only start at a keyframe, often seconds
before the moment. Re-encoding cuts exactly and turns formats the browser cannot play into plain
MP4.

## Web server: private by construction

- It listens on 127.0.0.1 and rejects requests addressed to any other host name, so other
  devices, and websites that point their own domain at this address, cannot use it.
- Videos are requested by content hash and looked up in the index. No request contains a file
  path, so none can reach another file.
- Photos are accepted only as an image content type, which browsers do not let other websites send
  without permission. They are kept in memory for the search and never written to disk.
- The page is three plain files without external scripts, fonts or a build step.

Preview images are made by ffmpeg when first shown and kept in the index directory. Making them
all while indexing would slow down every run for images that are mostly never seen. When a video
leaves the index, its preview images are deleted too.

**Revisit when** the server should be reachable from other devices. That needs a login first.
