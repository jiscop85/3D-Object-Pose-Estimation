"""Human pose estimation (COCO-17 keypoints).

Backends (config ``models.human_pose.backend``):
  * ``mmpose`` - real inference with MMPose (needs requirements-mmpose.txt).
  * ``mock``   - deterministic demo skeleton, clearly flagged in the response.
  * ``auto``   - MMPose if importable, otherwise ``mock`` (default).
"""
import logging
from typing import Any, Dict, List

import numpy as np

from .utils import convert_keypoints_to_dict, get_bounding_box

log = logging.getLogger(__name__)

BACKENDS = ("auto", "mmpose", "mock")

# Standing skeleton in box-relative coordinates (COCO order: nose, eyes, ears,
# shoulders, elbows, wrists, hips, knees, ankles).
_DEMO_POSE = np.array([
    [0.50, 0.06], [0.52, 0.04], [0.48, 0.04], [0.55, 0.06], [0.45, 0.06],
    [0.62, 0.20], [0.38, 0.20], [0.70, 0.36], [0.30, 0.36], [0.72, 0.52],
    [0.28, 0.52], [0.57, 0.52], [0.43, 0.52], [0.58, 0.74], [0.42, 0.74],
    [0.58, 0.96], [0.42, 0.96],
])


class HumanPoseEstimator:
    """Human pose estimator with a pluggable backend."""

    def __init__(self, config: Dict[str, Any]):
        cfg = (config.get("models") or {}).get("human_pose") or {}
        self.backend = cfg.get("backend", "auto")
        if self.backend not in BACKENDS:
            raise ValueError(f"models.human_pose.backend must be one of {BACKENDS}")
        self.device = cfg.get("device", "cpu")
        self.min_score = float((config.get("inference") or {}).get("confidence_threshold", 0.5))
        self.active_backend = None
        self._inferencer = None

    def initialize(self) -> None:
        if self.active_backend:
            return
        if self.backend in ("auto", "mmpose"):
            try:
                from mmpose.apis import MMPoseInferencer  # heavy, optional

                self._inferencer = MMPoseInferencer("human", device=self.device)
                self.active_backend = "mmpose"
                return
            except Exception as exc:  # ImportError, missing weights, bad device...
                if self.backend == "mmpose":
                    raise RuntimeError(f"MMPose backend unavailable: {exc}") from exc
                log.warning("MMPose not available (%s); using demo skeleton.", exc)
        self.active_backend = "mock"

    def estimate(self, image: np.ndarray) -> Dict[str, Any]:
        """Estimate poses for a BGR uint8 image."""
        try:
            self.initialize()
            people = (self._run_mmpose(image) if self.active_backend == "mmpose"
                      else self._run_demo(image))
            people = sorted((p for p in people if p["score"] >= self.min_score),
                            key=lambda p: p["score"], reverse=True)
            result: Dict[str, Any] = {
                "success": True,
                "num_detections": len(people),
                "backend": self.active_backend,
                "model": f"human_pose/{self.active_backend}",
                "people": [{"score": p["score"],
                            "keypoints": convert_keypoints_to_dict(p["kpts"]),
                            "bounding_box": get_bounding_box(p["kpts"])} for p in people],
                "keypoints": [],
                "bounding_box": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0},
            }
            if people:
                result["keypoints"] = result["people"][0]["keypoints"]
                result["bounding_box"] = result["people"][0]["bounding_box"]
            if self.active_backend == "mock":
                result["warning"] = "Demo skeleton, not real inference. Install MMPose (see README)."
            return result
        except Exception as exc:
            log.exception("human pose estimation failed")
            return {"success": False, "error": str(exc), "model": "human_pose"}

    def _run_demo(self, image: np.ndarray) -> List[Dict[str, Any]]:
        h, w = image.shape[:2]
        box_h, box_w = 0.8 * h, 0.4 * h
        x0, y0 = (w - box_w) / 2, 0.1 * h
        xy = _DEMO_POSE * np.array([box_w, box_h]) + np.array([x0, y0])
        kpts = np.column_stack([np.clip(xy[:, 0], 0, w), np.clip(xy[:, 1], 0, h), np.full(17, 0.9)])
        return [{"score": 0.9, "kpts": kpts}]

    def _run_mmpose(self, image: np.ndarray) -> List[Dict[str, Any]]:
        out = next(self._inferencer(image, show=False))
        people = []
        for inst in out["predictions"][0]:
            kp = np.asarray(inst["keypoints"], dtype=float)
            sc = np.asarray(inst.get("keypoint_scores", np.ones(len(kp))), dtype=float)
            people.append({"score": float(sc.mean()),
                           "kpts": np.column_stack([kp[:, :2], sc])})
        return people

    @staticmethod
    def get_coco_skeleton() -> list:
        """COCO skeleton pairs (0-indexed)."""
        return [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12),
                (5, 6), (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2),
                (1, 3), (2, 4), (3, 5), (4, 6)]
