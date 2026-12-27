import json

import numpy as np
import pytest
from PIL import Image

from src import retrieval


@pytest.mark.parametrize(
    "offset, expected",
    [(0.05, "FOUND"), (-0.05, "NOT_FOUND")],
)
def test_rejection_threshold(tmp_path, monkeypatch, offset, expected):
    """Scores above the threshold are accepted; scores below are rejected."""
    score = retrieval.REJECTION_THRESHOLD + offset
    vector = np.array([[score, np.sqrt(1 - score**2)]], dtype=np.float32)

    class FakeEncoder:
        model_id = "fake"
        device = "cpu"

        def encode_texts(self, texts):
            return np.array([[1.0, 0.0]], dtype=np.float32)

        def encode_images(self, images, batch_size=16):
            return np.repeat(vector, len(images), axis=0)

    monkeypatch.setattr(retrieval, "ClipEncoder", FakeEncoder)

    np.save(tmp_path / "embeddings.npy", vector)
    Image.new("RGB", (100, 80)).save(tmp_path / "frame.jpg")
    (tmp_path / "metadata.json").write_text(json.dumps(
        [{"video_id": "V1", "time_s": 2.0, "frame_path": "frame.jpg"}]
    ))
    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps([{"id": "T1", "text": "test"}]))

    results, _ = retrieval.search_queries(
        tmp_path, queries, tmp_path / "out" / "answers.json"
    )

    assert results[0]["status"] == expected
    if expected == "FOUND":
        assert results[0]["video_id"] == "V1"
        assert results[0]["time_s"] == 2.0
        assert results[0]["score"] == pytest.approx(score, abs=1e-5)
    else:
        assert "video_id" not in results[0]
