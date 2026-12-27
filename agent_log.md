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
