# Changelog

## Stage 1 --- Current baseline

-   Added CLIP-based image-text retrieval using
    `openai/clip-vit-base-patch32`.
-   Added video frame sampling at 2 FPS.
-   Generated 512-dimensional image embeddings.
-   Persisted the frame embeddings and metadata for later search.
-   Added text-query ranking using cosine similarity.
-   Generated `answers.json` and a contact sheet of retrieved frames.
-   Added indexing metrics output (`metrics.json`, depending on the
    configured output filename).
-   Added `search_metrics.json` containing model, device, query count,
    warm query latency and score definition.
-   Verified that search can run again using the saved index without
    rerunning indexing.

## Current measured run

-   Device: CPU
-   Videos: 2
-   Frames processed: 240
-   Indexing time: 168.962 seconds
-   Index size: 521,221 bytes
-   Queries: 5
-   Warm query latency: 2.0443 seconds


## [Stage 2] — Video Collection Expansion and Multi-Crop Retrieval

### Added
- Added support for videos V3 and V4.
- Expanded the query collection from Q01–Q05 to Q01–Q13.
- Added `queries_stage2.json`.
- Added a separate Stage 2 baseline index and result outputs.
- Added multi-crop candidate reranking using three image crops per candidate.
- Added an automated test for candidate crop generation.
- Added Stage 2 experiment notes and retrieval comparison.

### Changed
- Extended evaluation to four videos and thirteen queries.
- Added visual comparison between baseline and multi-crop retrieval.
- Updated development documentation with failure analysis and performance observations.

### Performance
- Baseline warm query latency: 2.2462 seconds.
- Multi-crop warm query latency: 165.1265 seconds.
- Multi-crop introduces a significant CPU latency trade-off.

### Testing
- Candidate crop generation test: 1 passed.

### Notes
- Original baseline outputs were preserved.
- Multi-crop is documented as an experimental improvement; consistent accuracy gains have not been established.


## [Stage 3] — Rejection of Absent Scenes

### Added
- Added 20 Stage 3 queries in `queries_stage3_new.json`.
- Added a `NOT_FOUND` result when the best similarity is below the threshold (0.305798).
- Added ground truth files `ground_truth_stage3.csv` and `ground_truth_stage3.json`.
- Added `evaluate_stage3.py` for precision, recall and F1.
- Added `test/test_rejection.py`.

### Changed
- The contact sheet shows only `FOUND` results.
- Search metrics record the threshold, rejection rule and query split.

### Results
- False positives (found/not found, Q01–Q20): 4 to 1.
- False negatives: 0 to 11.
- F1: 0.89 to 0.45.

### Testing
- 3 tests passed.

### Notes
- Stage 3 baseline outputs were preserved.
- A single global threshold did not improve overall performance.

