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
