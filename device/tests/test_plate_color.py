import numpy as np
import pytest

from plate_detector.color import classify_plate_hls


@pytest.mark.parametrize(
    ("shade", "evidence", "expected"),
    [(128, "gray", "light_green"), (255, "white", "white"), (0, "black", "black")],
)
def test_neutral_plate_color(shade, evidence, expected):
    image = np.full((96, 96, 3), shade, dtype=np.uint8)
    polygon = np.array([[10, 10], [85, 10], [85, 85], [10, 85]], dtype=np.int32)
    color, scores, _ = classify_plate_hls(image, polygon)
    assert color == expected
    assert scores[evidence] == 1.0
