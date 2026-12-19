"""Utility functions for pose estimation."""
import io
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode bytes into a BGR uint8 image. Raises ValueError for invalid input."""
    if not image_bytes:
        raise ValueError("Empty file")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = np.array(img.convert("RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("File is not a valid image") from exc
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def resize_image(image: np.ndarray, max_size: int = 1280) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Downscale so the longest side is <= max_size (never upscales)."""
    height, width = image.shape[:2]
    scale = min(max_size / max(height, width), 1.0)
    if scale == 1.0:
        return image, (1.0, 1.0)
    resized = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, (scale, scale)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Scale a uint8 image to float32 in [0, 1]."""
    return image.astype(np.float32) / 255.0


def draw_keypoints(image: np.ndarray, keypoints: np.ndarray,
                   confidence_threshold: float = 0.5,
                   color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Draw keypoints (x, y, conf) on a copy of the image."""
    result = image.copy()
    for kpt in keypoints:
        if len(kpt) >= 3 and kpt[2] > confidence_threshold:
            cv2.circle(result, (int(kpt[0]), int(kpt[1])), 5, color, -1)
    return result


def draw_skeleton(image: np.ndarray, keypoints: np.ndarray,
                  skeleton_pairs: List[Tuple[int, int]],
                  color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Draw skeleton connections on a copy of the image."""
    result = image.copy()
    for a, b in skeleton_pairs:
        if len(keypoints) > max(a, b):
            p1, p2 = keypoints[a], keypoints[b]
            cv2.line(result, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, 2)
    return result


def get_bounding_box(keypoints: np.ndarray) -> Dict[str, Any]:
    """Axis-aligned box around keypoints with confidence > 0."""
    keypoints = np.asarray(keypoints, dtype=float)
    valid = keypoints[keypoints[:, 2] > 0] if keypoints.size else keypoints
    if len(valid) == 0:
        return {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}
    x_min, y_min = valid[:, :2].min(axis=0)
    x_max, y_max = valid[:, :2].max(axis=0)
    return {"x": float(x_min), "y": float(y_min),
            "width": float(x_max - x_min), "height": float(y_max - y_min)}


def convert_keypoints_to_dict(keypoints: np.ndarray) -> List[Dict[str, float]]:
    """Convert an (N, 2|3) array to [{x, y, confidence}, ...]."""
    return [{"x": float(k[0]), "y": float(k[1]),
             "confidence": float(k[2]) if len(k) > 2 else 1.0} for k in keypoints]
