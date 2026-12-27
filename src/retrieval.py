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



def _make_candidate_crops(image):
    """Create complementary crops while retaining the original full-frame score."""
    width, height = image.size

    crops = []

    # Center crop: focuses on objects near the middle of the scene.
    left = int(width * 0.15)
    top = int(height * 0.15)
    right = int(width * 0.85)
    bottom = int(height * 0.85)
    crops.append(image.crop((left, top, right, bottom)))

    # Lower half: focuses on tables, benches and objects near the floor.
    crops.append(image.crop((0, height // 2, width, height)))

    # Central lower region: focuses on objects placed on tables.
    crops.append(
        image.crop((
            int(width * 0.20),
            int(height * 0.35),
            int(width * 0.80),
            height
        ))
    )

    return crops


def search_queries(index_dir, queries_path, output_path, batch_size=16):
    index_dir = Path(index_dir)
    output_path = Path(output_path)

    embeddings_path = index_dir / "embeddings.npy"
    metadata_path = index_dir / "metadata.json"

    if not embeddings_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Saved index is incomplete. Run the index command first."
        )

    embeddings = np.load(embeddings_path).astype(np.float32)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    queries = json.loads(Path(queries_path).read_text(encoding="utf-8"))

    if not isinstance(queries, list):
        raise ValueError("queries.json must contain a JSON array.")

    if any("id" not in q or "text" not in q for q in queries):
        raise ValueError('Every query must contain "id" and "text".')

    if len(metadata) != len(embeddings):
        raise ValueError("Index metadata and embeddings have different lengths.")

    encoder = ClipEncoder()
    query_texts = [q["text"] for q in queries]

    started = time.perf_counter()

    text_embeddings = encoder.encode_texts(query_texts)
    similarities = text_embeddings @ embeddings.T

    # Retrieve top 10 full-frame candidates for each query.
    top_k = min(10, len(metadata))
    crop_images = []
    crop_owners = []

    for query_idx, scores in enumerate(similarities):
        candidate_indices = np.argsort(scores)[-top_k:][::-1]

        for frame_idx in candidate_indices:
            frame_path = index_dir / metadata[int(frame_idx)]["frame_path"]

            with Image.open(frame_path) as image:
                image = image.convert("RGB")
                crops = _make_candidate_crops(image)

            for crop in crops:
                crop_images.append(crop)
                crop_owners.append((query_idx, int(frame_idx)))

    # Encode all candidate crops in small batches.
    crop_embeddings = []

    for start in range(0, len(crop_images), batch_size):
        batch = crop_images[start:start + batch_size]
        crop_embeddings.append(
            encoder.encode_images(batch, batch_size=batch_size)
        )

    for crop in crop_images:
        crop.close()

    if crop_embeddings:
        crop_embeddings = np.concatenate(crop_embeddings, axis=0)
    else:
        crop_embeddings = np.empty((0, embeddings.shape[1]), dtype=np.float32)

    # Re-rank using the strongest full-frame or crop similarity.
    best_results = []

    for query_idx, query in enumerate(queries):
        best_score = -1.0
        best_idx = -1

        # Original full-frame candidates.
        candidate_indices = np.argsort(similarities[query_idx])[-top_k:]

        for frame_idx in candidate_indices:
            score = float(similarities[query_idx, frame_idx])

            if score > best_score:
                best_score = score
                best_idx = int(frame_idx)

        # Crop candidates.
        for crop_idx, owner in enumerate(crop_owners):
            owner_query, frame_idx = owner

            if owner_query != query_idx:
                continue

            score = float(
                text_embeddings[query_idx] @ crop_embeddings[crop_idx]
            )

            if score > best_score:
                best_score = score
                best_idx = frame_idx

        best = metadata[best_idx]

        best_results.append({
            "id": query["id"],
            "status": "FOUND",
            "video_id": best["video_id"],
            "time_s": round(float(best["time_s"]), 2),
            "score": round(best_score, 6),
        })

    warm_latency_s = time.perf_counter() - started

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(best_results, indent=2),
        encoding="utf-8"
    )

    contact_path = output_path.parent / "contact_sheet.jpg"
    _make_contact_sheet(
        best_results, metadata, index_dir, contact_path
    )

    metrics = {
        "model_id": encoder.model_id,
        "device": encoder.device,
        "query_count": len(queries),
        "top_k_candidates": top_k,
        "crops_per_candidate": 3,
        "total_candidate_crops": len(crop_images),
        "warm_query_latency_s": round(warm_latency_s, 4),
        "contact_sheet": str(contact_path),
        "score_definition": (
            "Maximum cosine similarity across original full-frame "
            "candidates and their three image crops."
        ),
        "method": "Multi-crop candidate reranking"
    }

    metrics_path = output_path.parent / "search_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print(f"Search metrics saved to: {metrics_path}")

    return best_results, metrics
