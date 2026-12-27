"""Uniform temporal sampling and persistent CLIP frame index creation."""

import json
import time
from pathlib import Path

import cv2
from PIL import Image
import numpy as np

from src.clip_encoder import ClipEncoder


def _sample_video(video_path, frame_dir, sample_fps):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or frame_count <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video metadata: {video_path}")

    duration_s = frame_count / fps
    step_frames = max(1, round(fps / sample_fps))
    records = []

    frame_idx = 0
    saved_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step_frames == 0:
            time_s = frame_idx / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            filename = f"{video_path.stem}_{saved_idx:06d}.jpg"
            image.save(frame_dir / filename, quality=92)
            records.append({
                "video_id": video_path.stem,
                "time_s": round(time_s, 4),
                "frame_index": frame_idx,
                "frame_path": str(Path("frames") / filename),
            })
            saved_idx += 1
        frame_idx += 1

    cap.release()
    video_info = {
        "video_id": video_path.stem,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "width": width,
        "height": height,
        "sampled_frames": len(records),
        "sampling_interval_s_approx": step_frames / fps,
    }
    return records, video_info


def build_video_index(video_dir, index_dir, sample_fps=2.0, batch_size=16):
    if sample_fps <= 0:
        raise ValueError("--sample-fps must be greater than zero")
    if batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")

    started = time.perf_counter()
    video_dir = Path(video_dir)
    index_dir = Path(index_dir)
    frame_dir = index_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)

    video_paths = sorted(video_dir.glob("*.mp4"))
    if not video_paths:
        raise FileNotFoundError(f"No .mp4 files found in {video_dir}")

    encoder = ClipEncoder()
    all_records, video_infos = [], []

    for video_path in video_paths:
        records, info = _sample_video(video_path, frame_dir, sample_fps)
        all_records.extend(records)
        video_infos.append(info)

    # Encode cached frames in small batches to keep RAM usage manageable.
    embedding_batches = []
    for start in range(0, len(all_records), batch_size):
        batch_records = all_records[start:start + batch_size]
        images = []
        for record in batch_records:
            image_path = index_dir / record["frame_path"]
            with Image.open(image_path) as image:
                images.append(image.convert("RGB").copy())
        embedding_batches.append(
            encoder.encode_images(images, batch_size=batch_size)
        )
        for image in images:
            image.close()

    embeddings = np.concatenate(embedding_batches, axis=0).astype(np.float32)
    np.save(index_dir / "embeddings.npy", embeddings)

    with (index_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2)
    metrics = {
        "model_id": encoder.model_id,
        "device": encoder.device,
        "sampling_fps": sample_fps,
        "videos": video_infos,
        "frames_processed": len(all_records),
        "embedding_dimensions": int(embeddings.shape[1]),
        "index_size_bytes": int(
            (index_dir / "embeddings.npy").stat().st_size
            + (index_dir / "metadata.json").stat().st_size
        ),
        "indexing_time_s": round(time.perf_counter() - started, 3),
        "score_definition": "Cosine similarity between L2-normalized CLIP text and image embeddings.",
    }
    with (index_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics
