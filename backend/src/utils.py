"""
Utility functions for 3D pose estimation
"""
import cv2
import numpy as np
from typing import Tuple, List, Dict, Any
import io
from PIL import Image

def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Load image from bytes"""
    image = Image.open(io.BytesIO(image_bytes))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

def resize_image(image: np.ndarray, max_size: int = 1280) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Resize image maintaining aspect ratio"""
    height, width = image.shape[:2]
    scale = min(max_size / max(height, width), 1.0)
    new_width = int(width * scale)
    new_height = int(height * scale)
    resized = cv2.resize(image, (new_width, new_height))
    return resized, (scale, scale)

def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize image for model input"""
    return image.astype(np.float32) / 255.0

def draw_keypoints(image: np.ndarray, keypoints: np.ndarray, 
                   confidence_threshold: float = 0.5, 
                   color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Draw keypoints on image"""
    result = image.copy()
    for kpt in keypoints:
        if len(kpt) >= 3 and kpt[2] > confidence_threshold:
            x, y = int(kpt[0]), int(kpt[1])
            cv2.circle(result, (x, y), 5, color, -1)
    return result

def draw_skeleton(image: np.ndarray, keypoints: np.ndarray, 
                  skeleton_pairs: List[Tuple[int, int]],
                  color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Draw skeleton connections on image"""
    result = image.copy()
    for pair in skeleton_pairs:
        if len(keypoints) > max(pair):
            pt1 = keypoints[pair[0]]
            pt2 = keypoints[pair[1]]
            if len(pt1) >= 2 and len(pt2) >= 2:
                cv2.line(result, (int(pt1[0]), int(pt1[1])), 
                        (int(pt2[0]), int(pt2[1])), color, 2)
    return result

def get_bounding_box(keypoints: np.ndarray) -> Dict[str, Any]:
    """Get bounding box from keypoints"""
    valid_kpts = keypoints[keypoints[:, 2] > 0]
    if len(valid_kpts) == 0:
        return {"x": 0, "y": 0, "width": 0, "height": 0}
    
    x_min, y_min = valid_kpts[:, :2].min(axis=0)
    x_max, y_max = valid_kpts[:, :2].max(axis=0)
    
    return {
        "x": float(x_min),
        "y": float(y_min),
        "width": float(x_max - x_min),
        "height": float(y_max - y_min)
    }

def convert_keypoints_to_dict(keypoints: np.ndarray) -> List[Dict[str, float]]:
    """Convert keypoints array to dictionary format"""
    result = []
    for kpt in keypoints:
        result.append({
            "x": float(kpt[0]),
            "y": float(kpt[1]),
            "confidence": float(kpt[2]) if len(kpt) > 2 else 1.0
        })
    return result
