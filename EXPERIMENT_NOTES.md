# Stage 1 Experiment Notes

## Baseline configuration

  Item                            Value
  ------------------------------- -----------------------------------------------
  Image-text model                `openai/clip-vit-base-patch32`
  Device                          CPU
  Sampling strategy               Uniform frame sampling
  Sampling rate                   2 FPS
  Approximate sampling interval   0.5 seconds
  Embedding dimension             512
  Ranking score                   Cosine similarity of L2-normalized embeddings

## Why use 2 FPS?

Uniform sampling at 2 FPS gives a consistent temporal coverage of the
supplied clips while keeping the number of frames and indexing cost
manageable for a CPU-only environment. It samples approximately one
frame every 0.5 seconds. A limitation is that brief actions or
transitions can occur between sampled frames.

## Measured indexing results

  Metric                        Result
  ------------------ -----------------
  Videos                             2
  Frames processed                 240
  Index size             521,221 bytes
  Indexing time        168.962 seconds
  Device                           CPU

## Measured search results

  Metric                                         Result
  -------------------- --------------------------------
  Queries processed                                   5
  Warm query latency                     2.0443 seconds
  Model                  `openai/clip-vit-base-patch32`
  Device                                            CPU

Warm query latency is the value reported by the current search
implementation. It should not be described as total end-to-end runtime
unless the code measures all output and file-writing steps too.

## Manual contact-sheet review

  -----------------------------------------------------------------------
  Query                   Retrieved clip/time     Assessment
  ----------------------- ----------------------- -----------------------
  Q01                     V1, 39.0 s              Appears relevant:
                                                  indoor waiting area
                                                  with rows of benches.

  Q02                     V2, 20.0 s              Appears relevant: large
                                                  white bus in parking
                                                  lot.

  Q03                     V2, 35.5 s              Appears relevant:
                                                  cyclist between parked
                                                  cars.

  Q04                     V1, 8.5 s               Appears relevant:
                                                  person seated near
                                                  pink/red bench and
                                                  window.

  Q05                     V2, 20.5 s              Weak: bus remains
                                                  visible; requested
                                                  temporal condition is
                                                  not met.
  -----------------------------------------------------------------------

This is a manual visual assessment of the contact sheet, not a
ground-truth evaluation.

## Weak-result analysis --- Q05

**Query:** Show a pedestrian walking left across the foreground after
the bus and bicycle are gone.

**Observed result:** The selected frame at V2 20.5 seconds still
contains the white bus.

**Possible explanation:** The baseline compares individual frame
embeddings with the query text. CLIP can match visible scene content,
but a single frame does not reliably encode temporal relationships such
as "after" or motion direction. Uniform sampling at 2 FPS may also miss
the exact transition or action.

**Testable improvement:** For Q05, inspect a short sequence of
neighboring frames around candidate timestamps. Check whether the bus
and bicycle are absent and whether the pedestrian changes position from
right to left across consecutive frames. Compare this temporal
verification against the original single-frame baseline.

## Reproducibility check

A fresh terminal was used to run:

``` powershell
python main.py search --index index --queries queries.json --out outputs/answers.json
```

The command saved five answers and reported a warm query latency of
2.0443 seconds. The indexing command was not rerun.

## Further experiments to consider

-   Compare 1 FPS, 2 FPS and 4 FPS sampling for retrieval quality and
    indexing cost.
-   Test neighboring-frame temporal verification for action and
    before/after queries.
-   Record any changed configuration and measured results before
    claiming an improvement.
