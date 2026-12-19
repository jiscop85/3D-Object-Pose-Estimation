import numpy as np
import pytest

from src.utils import (
    convert_keypoints_to_dict,
    get_bounding_box,
    load_image_from_bytes,
    normalize_image,
    resize_image,
)


def test_load_image_roundtrip(marker_png):
    img = load_image_from_bytes(marker_png)
    assert img.shape == (480, 640, 3) and img.dtype == np.uint8


@pytest.mark.parametrize("bad", [b"", b"not an image"])
def test_load_image_rejects_invalid(bad):
    with pytest.raises(ValueError):
        load_image_from_bytes(bad)


def test_resize_only_downscales():
    big, (s, _) = resize_image(np.zeros((2000, 1000, 3), np.uint8), 1000)
    assert max(big.shape[:2]) == 1000 and s == 0.5
    small, (s2, _) = resize_image(np.zeros((100, 50, 3), np.uint8), 1000)
    assert small.shape[:2] == (100, 50) and s2 == 1.0


def test_normalize_range():
    out = normalize_image(np.array([[0, 255]], np.uint8))
    assert out.dtype == np.float32 and out.min() == 0.0 and out.max() == 1.0


def test_bounding_box_ignores_zero_confidence():
    kp = np.array([[10, 20, 1.0], [30, 60, 1.0], [999, 999, 0.0]])
    assert get_bounding_box(kp) == {"x": 10.0, "y": 20.0, "width": 20.0, "height": 40.0}
    assert get_bounding_box(np.zeros((3, 3)))["width"] == 0.0


def test_keypoints_to_dict():
    assert convert_keypoints_to_dict(np.array([[1, 2, 0.5], [3, 4, 0.9]]))[1] == \
        {"x": 3.0, "y": 4.0, "confidence": 0.9}
