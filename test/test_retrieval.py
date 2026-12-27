
from PIL import Image

from src.retrieval import _make_candidate_crops


def test_candidate_crops_include_lower_context():
    """
    Verify that multi-crop retrieval generates
    the expected three image regions.
    """
    image = Image.new("RGB", (100, 80), color="white")

    crops = _make_candidate_crops(image)

    assert len(crops) == 3

    for crop in crops:
        assert isinstance(crop, Image.Image)
        assert crop.width > 0
        assert crop.height > 0

    # Lower-half crop must cover the full image width.
    assert crops[1].size == (100, 40)

    # Central-lower crop must cover the lower image region.
    assert crops[2].size == (60, 52)
