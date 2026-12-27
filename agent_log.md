# Agent Log

## Entry --- Stage 1 baseline verification

**Instruction:** Implement a reproducible natural-language video search
baseline that indexes supplied videos once and searches the saved index.

**Check performed:** Ran the indexing pipeline for V1 and V2 at 2 FPS.
Confirmed 240 frames were processed and 512-dimensional CLIP embeddings
were produced.

**Decision:** Used `openai/clip-vit-base-patch32` with CPU execution and
cosine similarity between L2-normalized image and text embeddings.

**Instruction:** Verify that the saved index can be queried by a
separate search process.

**Check performed:** Opened a new terminal and ran:

``` powershell
python main.py search --index index --queries queries.json --out outputs/answers.json
```

The command saved five answers and reported a warm query latency of
2.0443 seconds. Indexing was not rerun.

**Decision:** Treat saved-index search as verified for this local run.

**Instruction:** Inspect the retrieved frames and identify one weak
result.

**Check performed:** Reviewed `outputs/contact_sheet.jpg`. Q01--Q04
appeared visually relevant. Q05 at V2 20.5 seconds still contained the
bus, despite the query asking for a pedestrian after the bus and bicycle
were gone.

**Decision:** Record Q05 as a weak result. A future experiment could
inspect neighboring frames and add temporal checks for object absence
and pedestrian movement.

## Notes

This log records the actual checks performed in this run. Add new
entries when further experiments or code changes are made.


# Stage 2 Development Log

## Stage 2 — Dataset Expansion and Retrieval Evaluation

### 1. Dataset Expansion
- Added V3.mp4 and V4.mp4 to the existing video collection.
- Expanded the evaluation from 2 videos to 4 videos.
- Added queries Q06–Q13 while retaining the original Q01–Q05.
- Created `queries_stage2.json` containing all 13 queries.

### 2. Baseline Evaluation
- Preserved the original Stage 1 retrieval implementation.
- Built a separate Stage 2 baseline index.
- Indexed 480 frames at 2 FPS across four videos.
- Used `openai/clip-vit-base-patch32` on CPU.
- Generated baseline answers and a contact sheet for all 13 queries.

### 3. Failure Investigation
- Investigated Q08: silver drink dispensers on a table near gym bleachers.
- The baseline retrieved a corridor scene from V4.
- Visual inspection suggested that general table, people and drink-related features may have influenced retrieval.
- Recorded this as a hypothesis for the retrieval failure.

### 4. Implemented Improvement
- Implemented multi-crop candidate reranking.
- Retrieved the top 10 full-frame candidates per query.
- Generated three image crops per candidate.
- Used the existing CLIP image encoder to encode candidate crops.
- Reranked candidates using maximum cosine similarity across the full frame and crops.

### 5. Testing and Evaluation
- Evaluated all 13 queries using the multi-crop approach.
- Compared the improved results with the frozen baseline.
- Reviewed Q01–Q05 for possible regressions.
- Added an automated test for candidate crop generation.
- Test result: 1 passed.

### 6. Observations
- Multi-crop changed several retrieval timestamps.
- It did not consistently establish better semantic accuracy.
- Warm query latency increased significantly on CPU.
- Retained baseline results separately for reproducibility.

### 7. Development Outcome
Stage 2 extended the retrieval system, investigated a weak result, implemented and tested a retrieval improvement, and documented the performance trade-off between the baseline and multi-crop approaches.


# Stage 3 Development Log

## Stage 3 — Rejection of Absent Scenes

AI assistance (Claude) was used for ground-truth labelling, code review, tests, the evaluation script and documentation.

### 1. Problem
- The baseline returned a match for all 20 queries, including scenes that are absent.

### 2. Ground Truth
- Built a checklist for Q01–Q20 with AI assistance from frames sampled at 1 FPS.
- Earlier manual notes differed for Q03, Q05, Q06, Q15 and Q19. Used the CSV checklist as the final labels.
- Q12 and Q19 are recorded as judgement calls.

### 3. Implementation Check
- Inspected the rejection logic in `src/retrieval.py`.
- The threshold had been changed by hand to 0.38, above every baseline score (highest 0.337), which would reject all queries.
- Restored it to 0.305798, the value recorded in `outputs/stage3_improved/search_metrics.json`.

### 4. Testing
- Added `test/test_rejection.py` for accepted and rejected results.
- Test result: 3 passed.

### 5. Evaluation
- Added `evaluate_stage3.py` and `ground_truth_stage3.json`.
- F1 (found/not found), all queries: baseline 0.89, with rejection 0.45.
- F1 (found/not found), held-out Q18–Q20: baseline 0.50, with rejection 0.00.

### 6. Decision
- Report that rejection did not improve on the baseline.
- Did not retune the threshold on held-out queries.

