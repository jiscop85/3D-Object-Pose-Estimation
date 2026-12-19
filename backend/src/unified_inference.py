"""Unified human + object pose inference."""
from typing import Any, Dict, Tuple

import numpy as np

from .human_pose import HumanPoseEstimator
from .object_pose import ObjectPoseEstimator
from .utils import load_image_from_bytes, resize_image


class UnifiedPoseEstimator:
    """Facade used by the API. Raises ValueError for undecodable images."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.human = HumanPoseEstimator(config)
        self.object = ObjectPoseEstimator(config)
        self.max_side = int((config.get("inference") or {}).get("max_image_side", 1280))

    def _prepare(self, data: bytes) -> Tuple[np.ndarray, Dict[str, int]]:
        image, _ = resize_image(load_image_from_bytes(data), self.max_side)
        h, w = image.shape[:2]
        return image, {"width": w, "height": h}

    @staticmethod
    def _wrap(key: str, result: Dict[str, Any], size: Dict[str, int]) -> Dict[str, Any]:
        out = {"success": bool(result.get("success")), key: result, "image_size": size}
        if not out["success"]:
            out["error"] = result.get("error", "estimation failed")
        return out

    def estimate_human_pose(self, data: bytes) -> Dict[str, Any]:
        image, size = self._prepare(data)
        return self._wrap("human_pose", self.human.estimate(image), size)

    def estimate_object_pose(self, data: bytes) -> Dict[str, Any]:
        image, size = self._prepare(data)
        return self._wrap("object_pose", self.object.estimate(image), size)

    def estimate_unified(self, data: bytes) -> Dict[str, Any]:
        image, size = self._prepare(data)
        human, obj = self.human.estimate(image), self.object.estimate(image)
        out = {"success": bool(human.get("success") and obj.get("success")),
               "human_pose": human, "object_pose": obj, "image_size": size}
        errors = [r["error"] for r in (human, obj) if not r.get("success")]
        if errors:
            out["error"] = "; ".join(errors)
        return out
