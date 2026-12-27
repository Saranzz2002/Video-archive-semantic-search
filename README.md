# AI2SEE — Semantic Video Archive Search

A CLIP-based natural-language video retrieval system that searches a collection of videos and returns the most relevant frame, video ID, timestamp, and similarity score for each text query.

This repository documents three development stages:
- **Stage 1:** A full-frame semantic retrieval baseline.
- **Stage 2:** Evaluation on an expanded video collection and an experimental multi-crop candidate-reranking approach.
- **Stage 3:** A rejection rule that returns `NOT_FOUND` for absent scenes, evaluated against labelled ground truth.

## Project Overview

The system samples frames from supplied videos, encodes them with CLIP, stores the image embeddings on disk, and compares text-query embeddings against the indexed frames using cosine similarity.

The search process can run separately from indexing by loading the saved index.

## Model and Environment

- **Model:** `openai/clip-vit-base-patch32`
- **Framework:** PyTorch and Hugging Face Transformers
- **Execution device:** CPU
- **Frame sampling:** Uniform sampling at 2 frames per second
- **Embedding dimension:** 512
- **Similarity:** Cosine similarity between L2-normalized image and text embeddings

## Repository Structure

```text
AI2SEE_Stage_1/
├── main.py
├── evaluate_stage3.py
├── ground_truth_stage3.csv
├── ground_truth_stage3.json
├── src/
│   ├── clip_encoder.py
│   ├── retrieval.py
│   └── video_processor.py
├── test/
│   ├── test_rejection.py
│   └── test_retrieval.py
├── queries.json
├── queries_stage2.json
├── queries_stage3_new.json
├── requirements.txt
├── CREDIT.txt
├── CHANGELOG.md
├── EXPERIMENT_NOTES.md
├── agent_log.md
└── outputs/
    ├── stage2_baseline/
    ├── stage2_multicrop/
    ├── stage3_baseline/
    ├── stage3_improved/
    └── stage3_evaluation/
```

The supplied video files, virtual environment, and generated index directories are excluded from version control. Place the authorized input videos in `videos/` locally before running the pipeline.

## Setup

Use Python 3.10 or later.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

If PowerShell blocks activation for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

> **Note on reproducing earlier stages:** the current `src/retrieval.py` always applies multi-crop reranking and the Stage 3 rejection rule. The Stage 1 and Stage 2 results below came from earlier versions of the code. Check out the matching commit to reproduce them, and do not write new runs into their output folders.

## Stage 1 — Baseline

Stage 1 used two videos (V1 and V2) and five text queries (Q01–Q05).

Index the videos:

```powershell
python main.py index --videos videos --out index
```

Search the saved index:

```powershell
python main.py search --index index --queries queries.json --out outputs/answers.json
```

The search command loads the saved index, so indexing does not need to be repeated for each search run.

### Stage 1 Recorded Results

| Metric | Result |
|---|---:|
| Videos indexed | 2 |
| Frames processed | 240 |
| Sampling rate | 2 FPS |
| Embedding dimension | 512 |
| Indexing time | 168.962 seconds |
| Index size | 521,221 bytes |
| Queries | 5 |
| Warm query latency | 2.0443 seconds |
| Device | CPU |

These are measurements from the recorded local run. Runtime and latency may vary across machines.

## Stage 2 — Expanded Evaluation

Stage 2 expanded the collection to four videos (V1–V4) and thirteen queries (Q01–Q13). The original Stage 1 queries were retained, and Q06–Q13 were added in `queries_stage2.json`.

### 1. Build the Stage 2 Baseline Index

```powershell
python main.py index --videos videos --out index_stage2_baseline
```

### 2. Run the Frozen Full-Frame Baseline

```powershell
python main.py search --index index_stage2_baseline --queries queries_stage2.json --out outputs/stage2_baseline/answers.json
```

### 3. Run the Multi-Crop Experiment

The experimental approach reuses the Stage 2 baseline index. It retrieves the top 10 full-frame candidates per query, generates three crops per candidate, encodes those crops with the existing CLIP image encoder, and reranks candidate frames using the maximum similarity across the full frame and its crops.

No new model training is performed.

```powershell
python main.py search --index index_stage2_baseline --queries queries_stage2.json --out outputs/stage2_multicrop/answers.json
```

### Stage 2 Recorded Results

| Metric | Baseline | Multi-crop |
|---|---:|---:|
| Videos | 4 | 4 |
| Frames indexed | 480 | Reuses baseline index |
| Queries | 13 | 13 |
| Warm query latency | 2.2462 seconds | 165.1265 seconds |
| Candidate crops encoded | 0 | 390 |

The multi-crop experiment changed the selected timestamps for several queries. It did not establish consistent semantic-accuracy improvements, and its CPU query latency was substantially higher. The baseline is therefore retained as the faster reference implementation.

### Investigated Weak Retrieval

Query Q08 asks for silver drink dispensers on a table near gym bleachers. The baseline returned a corridor scene from V4. Visual inspection suggested that general visual features such as a table, people, and drink containers may have contributed to the match, while the gym context was not adequately represented. This is a visual hypothesis, not a confirmed explanation of CLIP's internal behavior.

The experiment methodology, per-query comparison, observations, and limitations are documented in `EXPERIMENT_NOTES.md`.

## Stage 3 — Rejecting Absent Scenes

Earlier versions returned a match for every query, even when the scene was not in any video. Stage 3 adds a rejection rule and evaluates it on 20 queries (Q01–Q20) in `queries_stage3_new.json`.

### Rejection Rule

A query returns `NOT_FOUND` when its best cosine similarity, taken over the top 10 full frames and their crops, is below `REJECTION_THRESHOLD = 0.305798` in `src/retrieval.py`. The value is the midpoint between the Q14 score (absent) and the Q17 score (present).

### Run the Search

```powershell
python main.py search --index index_stage2_baseline --queries queries_stage3_new.json --out outputs/stage3_improved/answers.json
```

`outputs/stage3_baseline/` holds the results from before the rejection rule was added. Keep it unchanged.

### Evaluate

```powershell
python evaluate_stage3.py ground_truth_stage3.csv
```

This compares both saved runs with the ground truth and writes `outputs/stage3_evaluation/metrics.json`.

### Ground Truth

The labels cover 16 present and 4 absent scenes. They were prepared with AI assistance from frames sampled at 1 FPS, so time windows are approximate. Q12 and Q19 are judgement calls.

### Results (F1)

| Queries | Baseline, found/not found | Rejection, found/not found | Baseline, with location | Rejection, with location |
|---|---:|---:|---:|---:|
| All Q01–Q20 | 0.89 | 0.45 | 0.50 | 0.36 |
| Calibration Q14–Q17 | 0.67 | 0.67 | 0.33 | 0.67 |
| Held-out Q18–Q20 | 0.50 | 0.00 | 0.00 | 0.00 |

"With location" also requires the correct video and a time inside the labelled window.

**The rejection rule did not improve on the baseline overall.** On all 20 queries it reduced false positives (found/not found) from 4 to 1, but raised false negatives from 0 to 11. Scores for present and absent scenes overlap, so a single global threshold does not separate them.

## Automated Tests

- `test/test_retrieval.py` checks that the multi-crop helper returns the three expected crops.
- `test/test_rejection.py` checks that a score above the threshold returns `FOUND` and a score below it returns `NOT_FOUND`, using a fake encoder.

Run all tests from the repository root:

```powershell
python -m pytest test -v
```

Latest recorded result: 3 passed. These tests check code behavior, not retrieval accuracy.

## Outputs

Depending on the run, the pipeline generates:

- `answers.json` — one result per query: `FOUND` with video ID, timestamp and score, or `NOT_FOUND`. Runs made before Stage 3 have no rejected results.
- `contact_sheet.jpg` — visual summary of retrieved frames.
- `metrics.json` — indexing configuration and performance measurements.
- `search_metrics.json` — search configuration, query count, latency, and score information.

Stage 2 outputs are kept separately:

- `outputs/stage2_baseline/` — baseline answers, contact sheet, and metrics.
- `outputs/stage2_multicrop/` — multi-crop answers, contact sheet, and metrics.

Stage 3 outputs:

- `outputs/stage3_baseline/` — answers without rejection.
- `outputs/stage3_improved/` — answers with rejection, contact sheet, and search metrics.
- `outputs/stage3_evaluation/` — precision, recall, F1 and error lists.

## Limitations

- CLIP image-text similarity is not a dedicated action-recognition or temporal-reasoning model.
- A single frame may not establish temporal conditions such as an object being absent before or after an event.
- Small objects and specific attributes can be difficult to distinguish in low-resolution surveillance footage.
- Multi-crop reranking increases computation and query latency, particularly on CPU.
- Stage 1 and Stage 2 comparisons rest on visual inspection, not labelled ground truth.
- The Stage 3 set is very small (4 calibration and 3 held-out queries), so one query changes the scores a lot.
- Many matches point to the wrong video or time, which a threshold cannot fix.

## Attribution and Data Handling

Retain `CREDIT.txt` with the project and follow the supplied footage attribution and licensing instructions. Do not publish supplied footage unless redistribution is explicitly permitted.

The repository excludes the local `videos/` directory, virtual environments, and generated index directories. Do not commit credentials, secrets, or restricted source footage.

## Documentation

- `EXPERIMENT_NOTES.md` — Stage 1, 2 and 3 experiment records and comparisons.
- `agent_log.md` — development activity and decisions.
- `CHANGELOG.md` — implementation changes.
- `CREDIT.txt` — dataset and footage attribution.

## Reproduction Checklist

- [ ] Install dependencies in a clean virtual environment.
- [ ] Place the authorized input videos in `videos/`.
- [ ] Run the appropriate indexing command.
- [ ] Run the search command in a separate process using the saved index.
- [ ] Review the generated answers and contact sheet.
- [ ] Run the automated tests.
- [ ] Run the Stage 3 evaluation.
- [ ] Keep baseline and experimental outputs separate.
- [ ] Verify that no restricted videos, secrets, virtual environments, or generated indexes are committed.
- [ ] Include the public repository URL and full commit SHA with the submission.
