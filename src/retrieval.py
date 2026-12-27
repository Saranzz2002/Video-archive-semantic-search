"""Load a saved embedding index and retrieve the strongest frame per query."""

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.clip_encoder import ClipEncoder


def _make_contact_sheet(results, metadata, index_dir, output_path):
    lookup = {
        (item["video_id"], item["time_s"]): item
        for item in metadata
    }
    cards = []
    for result in results:
        key = (result["video_id"], result["time_s"])
        record = lookup[key]
        frame_path = index_dir / record["frame_path"]
        image = Image.open(frame_path).convert("RGB")
        image.thumbnail((480, 270))
        cards.append((result, image.copy()))

    if not cards:
        return

    cols = 2
    card_w, card_h = 520, 330
    rows = (len(cards) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * card_w, rows * card_h), "white")
    draw = ImageDraw.Draw(sheet)

    for i, (result, image) in enumerate(cards):
        x, y = (i % cols) * card_w, (i // cols) * card_h
        draw.text(
            (x + 12, y + 8),
            f'{result["id"]} | {result["video_id"]} | {result["time_s"]:.2f}s | score={result["score"]:.4f}',
            fill="black",
        )
        sheet.paste(image, (x + 12, y + 38))
        draw.rectangle((x + 10, y + 36, x + 494, y + 312), outline="#999999", width=1)

    sheet.save(output_path, quality=92)


def search_queries(index_dir, queries_path, output_path, batch_size=16):
    index_dir = Path(index_dir)
    output_path = Path(output_path)

    embeddings_path = index_dir / "embeddings.npy"
    metadata_path = index_dir / "metadata.json"
    if not embeddings_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Saved index is incomplete. Run the index command first.")

    embeddings = np.load(embeddings_path).astype(np.float32)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))

    if not isinstance(queries, list):
        raise ValueError("queries.json must contain a JSON array.")
    if any("id" not in q or "text" not in q for q in queries):
        raise ValueError('Every query must contain "id" and "text".')

    encoder = ClipEncoder()
    query_texts = [q["text"] for q in queries]

    started = time.perf_counter()
    text_embeddings = encoder.encode_texts(query_texts)
    # Embeddings are already L2-normalized, so dot product is cosine similarity.
    similarities = text_embeddings @ embeddings.T

    results = []
    for query, scores in zip(queries, similarities):
        best_idx = int(np.argmax(scores))
        best = metadata[best_idx]
        results.append({
            "id": query["id"],
            "status": "FOUND",
            "video_id": best["video_id"],
            "time_s": round(float(best["time_s"]), 2),
            "score": round(float(scores[best_idx]), 6),
        })

    warm_latency_s = time.perf_counter() - started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    contact_path = output_path.parent / "contact_sheet.jpg"
    _make_contact_sheet(results, metadata, index_dir, contact_path)

    metrics = {
        "model_id": encoder.model_id,
        "device": encoder.device,
        "query_count": len(queries),
        "warm_query_latency_s": round(warm_latency_s, 4),
        "contact_sheet": str(contact_path),
        "score_definition": "Cosine similarity between L2-normalized CLIP text and image embeddings.",
    }
        # Save search metrics to JSON
    metrics_path = output_path.parent / "search_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Search metrics saved to: {metrics_path}")
    
    return results, metrics
