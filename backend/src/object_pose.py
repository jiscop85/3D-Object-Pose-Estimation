"""Object 6-DoF pose estimation from a single RGB image using ArUco markers.

Real, CPU-only and testable: each detected marker (known physical size) gives
a full rotation + translation via PnP (IPPE-square). A cube of side
``marker_length_m`` standing on the marker is projected for visualization.
FoundationPose (model-free, needs depth + CAD mesh + CUDA) is on the roadmap.
"""
import logging
from typing import Any, Dict, List

import cv2
import numpy as np

from .utils import convert_keypoints_to_dict, get_bounding_box

log = logging.getLogger(__name__)


class ObjectPoseEstimator:
    """ArUco-based 6-DoF pose estimator."""

    def __init__(self, config: Dict[str, Any]):
        cfg = (config.get("models") or {}).get("object_pose") or {}
        self.dictionary_name = cfg.get("dictionary", "DICT_4X4_50")
        self.marker_length = float(cfg.get("marker_length_m", 0.05))
        self.camera = cfg.get("camera") or {}
        self.dist_coeffs = np.array(self.camera.get("dist_coeffs") or np.zeros(5), dtype=np.float64)
        self._detector = None

    def initialize(self) -> None:
        if self._detector is not None:
            return
        dict_id = getattr(cv2.aruco, self.dictionary_name, None)
        if dict_id is None:
            raise ValueError(f"Unknown ArUco dictionary: {self.dictionary_name}")
        self._detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dict_id), cv2.aruco.DetectorParameters())

    def _camera_matrix(self, w: int, h: int) -> np.ndarray:
        f = float(max(w, h))  # rough default when intrinsics are unknown
        return np.array([[self.camera.get("fx") or f, 0, self.camera.get("cx") or w / 2],
                         [0, self.camera.get("fy") or f, self.camera.get("cy") or h / 2],
                         [0, 0, 1]], dtype=np.float64)

    def _cube(self) -> np.ndarray:
        hl, length = self.marker_length / 2, self.marker_length
        base = [[-hl, hl, 0], [hl, hl, 0], [hl, -hl, 0], [-hl, -hl, 0]]
        return np.array(base + [[x, y, length] for x, y, _ in base], dtype=np.float64)

    def estimate(self, image: np.ndarray) -> Dict[str, Any]:
        """Estimate the pose of every ArUco marker in a BGR uint8 image."""
        try:
            self.initialize()
            h, w = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self._detector.detectMarkers(gray)
            k = self._camera_matrix(w, h)
            half = self.marker_length / 2
            square = np.array([[-half, half, 0], [half, half, 0],
                               [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
            cube = self._cube()
            objects: List[Dict[str, Any]] = []
            for marker_corners, marker_id in zip(corners, [] if ids is None else ids.flatten()):
                img_pts = marker_corners.reshape(4, 2).astype(np.float64)
                ok, rvec, tvec = cv2.solvePnP(square, img_pts, k, self.dist_coeffs,
                                              flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                rot = cv2.Rodrigues(rvec)[0]
                proj, _ = cv2.projectPoints(square, rvec, tvec, k, self.dist_coeffs)
                err = float(np.linalg.norm(proj.reshape(4, 2) - img_pts, axis=1).mean())
                cube_2d = cv2.projectPoints(cube, rvec, tvec, k, self.dist_coeffs)[0].reshape(8, 2)
                objects.append({
                    "id": int(marker_id),
                    "rotation_matrix": rot.tolist(),
                    "rotation_vector": rvec.flatten().tolist(),
                    "translation": tvec.flatten().tolist(),
                    "distance_m": float(np.linalg.norm(tvec)),
                    "corners_3d": (rot @ cube.T + tvec.reshape(3, 1)).T.tolist(),
                    "corners_2d": cube_2d.tolist(),
                    "reprojection_error_px": err,
                })
            objects.sort(key=lambda o: o["distance_m"])
            result: Dict[str, Any] = {
                "success": True, "num_detections": len(objects), "objects": objects,
                "backend": "aruco", "model": "object_pose/aruco-ippe-square",
                "keypoints": [], "bounding_box": {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0},
            }
            if objects:  # flatten the nearest object for simple clients
                best = objects[0]
                pts = np.column_stack([best["corners_2d"], np.ones(8)])
                result.update({key: best[key] for key in
                               ("rotation_matrix", "translation", "corners_3d", "corners_2d")})
                result["keypoints"] = convert_keypoints_to_dict(pts)
                result["bounding_box"] = get_bounding_box(pts)
            return result
        except Exception as exc:
            log.exception("object pose estimation failed")
            return {"success": False, "error": str(exc), "model": "object_pose"}
