import io

import cv2
import numpy as np
import pytest

CONFIG = {
    "models": {
        "human_pose": {"backend": "mock", "device": "cpu"},
        "object_pose": {"backend": "aruco", "dictionary": "DICT_4X4_50", "marker_length_m": 0.1},
    },
    "inference": {"confidence_threshold": 0.5, "max_image_side": 1280, "max_upload_mb": 1},
}
MARKER_PX = 200  # marker side in pixels on a 640x480 canvas -> z = fx * L / px = 0.32 m


def marker_image(marker_id: int = 7, size: int = MARKER_PX) -> np.ndarray:
    canvas = np.full((480, 640, 3), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    y0, x0 = (480 - size) // 2, (640 - size) // 2
    canvas[y0:y0 + size, x0:x0 + size] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return canvas


def to_png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return io.BytesIO(buf.tobytes()).getvalue()


@pytest.fixture
def config():
    return CONFIG


@pytest.fixture
def marker_png():
    return to_png(marker_image())
