# Design decisions

Why framefind works the way it does, and what would make us change each choice.

## Model: SigLIP 2 base, 224 px, half precision

`google/siglip2-base-patch16-224` maps images and text into the same vector space, so a
text query can be compared directly with video frames.

- It is multilingual, so queries are not limited to English.
- It is small enough to run comfortably on a 6 GB GPU.
- The larger `so400m` variant may be more accurate, but is slower. Without an evaluation
  set we could not tell whether it is worth it.

Two details matter for quality. Queries are lowercased and padded to 64 tokens, because the
model was trained that way. Scores are only useful for ranking: a low number such as 0.13 can
be a correct match, and unrelated queries still return their least bad frames.

**Revisit when** Recall@K on the evaluation set shows the base model is the bottleneck.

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
- 100 hours of video is 360,000 vectors of 768 floats, about 1.1 GB of memory.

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

**Revisit when** there is an evaluation set to tune the window against.
