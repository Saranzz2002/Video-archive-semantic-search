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



# Stage 2 — Experiment Notes

## 1. Objective

Extend the Stage 1 CLIP-based semantic video retrieval system to support four videos (V1–V4) and thirteen queries (Q01–Q13).

The objective was to investigate a weak retrieval result, implement one improvement, and compare its performance against the original baseline.

## 2. Baseline Configuration

- Model: `openai/clip-vit-base-patch32`
- Device: CPU
- Videos processed: 4
- Frames indexed: 480
- Sampling rate: 2 FPS
- Embedding dimension: 512
- Retrieval: Full-frame cosine similarity

### Baseline Performance

- Indexing time: 297.684 seconds
- Index size: 1,042,311 bytes
- Warm query latency: 2.2462 seconds
- Queries evaluated: 13

## 3. Failure Investigation — Q08

**Query:** Find the silver drink dispensers on a table near the gym bleachers.

The baseline retrieved a frame from V4 at 11.5 seconds. Visual inspection showed a corridor with lockers and a table, rather than clearly showing the gym bleachers.

### Possible cause

The global CLIP image embedding may have matched general visual concepts such as tables, people and drink containers, while failing to capture the more specific gym context.

This is a hypothesis based on visual inspection, not a confirmed internal explanation of the model.

## 4. Implemented Improvement — Multi-Crop Candidate Reranking

The improvement uses the existing full-frame index to retrieve the top 10 candidate frames for each query.

Three crops are generated from each candidate frame:

1. Center crop.
2. Lower-half crop.
3. Central-lower crop.

The existing CLIP image encoder generates embeddings for these crops. Candidate frames are then reranked using the maximum cosine similarity across the original full frame and its three crops.

No new model training or full video re-indexing is required.

## 5. Results Comparison

| Query | Baseline | Multi-crop |
|---|---|---|
| Q01 | V1 – 39.0s | V1 – 39.0s |
| Q02 | V2 – 20.0s | V2 – 20.0s |
| Q03 | V2 – 35.5s | V2 – 34.0s |
| Q04 | V1 – 8.5s | V1 – 8.5s |
| Q05 | V2 – 20.5s | V2 – 19.5s |
| Q06 | V1 – 39.5s | V1 – 15.5s |
| Q07 | V2 – 24.5s | V2 – 24.5s |
| Q08 | V4 – 11.5s | V4 – 16.0s |
| Q09 | V4 – 21.0s | V4 – 4.5s |
| Q10 | V3 – 38.5s | V3 – 10.5s |
| Q11 | V1 – 3.5s | V1 – 57.5s |
| Q12 | V3 – 33.5s | V3 – 7.5s |
| Q13 | V4 – 58.0s | V4 – 43.0s |

The Q01–Q05 results were also checked for regressions. Their video IDs remained unchanged, with small timestamp changes for Q03 and Q05.

The changed timestamps do not necessarily indicate improved retrieval accuracy; visual relevance must be evaluated separately.

## 6. Performance Trade-off

| Metric | Baseline | Multi-crop |
|---|---:|---:|
| Warm query latency | 2.2462s | 165.1265s |
| Queries | 13 | 13 |
| Candidate crops | 0 | 390 |

Multi-crop retrieval substantially increases query latency because it encodes additional image crops on the CPU.

## 7. Automated Testing

An automated test was added to verify that candidate crop generation produces three valid image crops, including the lower-half and central-lower regions.

Test result: **1 passed**.

This validates crop generation, not the semantic accuracy of Q08 retrieval.

## 8. Conclusion

Multi-crop candidate reranking was successfully implemented and evaluated against the original baseline.

It changes several retrieved timestamps but does not consistently demonstrate better semantic accuracy. It also introduces a substantial latency cost.

The baseline is therefore retained as the faster reference implementation, while multi-crop is documented as an experimental improvement with a clear accuracy-versus-computation trade-off.


## Stage 3: Rejecting absent scenes (NOT_FOUND)

### Method
The Stage 2 index and the multi-crop reranking (top 10 frames, 3 crops each) are unchanged. A query returns NOT_FOUND when its best full-frame or crop cosine similarity is below `REJECTION_THRESHOLD = 0.305798`. This value is the midpoint between the Q14 score (0.292790, absent) and the Q17 score (0.318805, present).

### Ground truth
Labels for Q01-Q20 are in `ground_truth_stage3.json`: 16 present, 4 absent. They were prepared with AI assistance from frames sampled at 1 FPS, so time windows are approximate. Q12 and Q19 are judgement calls.

### Results (F1)
| Queries | Baseline, found/not found | Rejection, found/not found | Baseline, with location | Rejection, with location |
|---|---|---|---|---|
| All Q01-Q20 | 0.89 | 0.45 | 0.50 | 0.36 |
| Calibration Q14-Q17 | 0.67 | 0.67 | 0.33 | 0.67 |
| Held-out Q18-Q20 | 0.50 | 0.00 | 0.00 | 0.00 |

"With location" also requires the correct video and a time inside the labelled window. A wrong location counts as one false positive and one false negative.

### Findings
- On all 20 queries, rejection cut false positives (found/not found) from 4 to 1 but raised false negatives from 0 to 11.
- Present and absent scores overlap. Q15 (present) scores 0.249, below the absent queries Q14 (0.293) and Q16 (0.276).
- On held-out queries, Q18 is a false positive and Q19 is missed.
- A single global CLIP similarity threshold did not improve on the baseline on this data.

### Limitations
- Only 4 calibration and 3 held-out queries, so one query changes the scores a lot.
- The "all queries" row includes calibration queries, so it is not a held-out result.
- Many baseline matches are in the wrong place, which a threshold cannot fix.

### Reproduce
`python evaluate_stage3.py ground_truth_stage3.csv`
(metrics are written to `outputs/stage3_evaluation/metrics.json`)