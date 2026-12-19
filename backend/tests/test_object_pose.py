import cv2
import numpy as np

from src.object_pose import ObjectPoseEstimator
from tests.conftest import marker_image


def test_detects_marker_and_recovers_distance(config):
    res = ObjectPoseEstimator(config).estimate(marker_image(7))
    assert res["success"] and res["num_detections"] == 1
    obj = res["objects"][0]
    assert obj["id"] == 7
    # pinhole model: z = f * L / px = 640 * 0.1 / 200
    assert abs(obj["translation"][2] - 0.32) / 0.32 < 0.05
    assert abs(obj["translation"][0]) < 0.01 and abs(obj["translation"][1]) < 0.01
    assert obj["reprojection_error_px"] < 1.5


def test_rotation_matrix_is_valid(config):
    rot = np.array(ObjectPoseEstimator(config).estimate(marker_image())["rotation_matrix"])
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)
    assert abs(np.linalg.det(rot) - 1) < 1e-6


def test_fronto_parallel_marker_has_near_identity_tilt(config):
    rot = np.array(ObjectPoseEstimator(config).estimate(marker_image())["rotation_matrix"])
    rvec = cv2.Rodrigues(rot)[0].flatten()
    # flat marker facing the camera: rotation is ~180 deg about x (OpenCV marker frame), no tilt
    assert abs(abs(rvec[0]) - np.pi) < 0.1 and abs(rvec[1]) < 0.1


def test_cube_has_8_corners(config):
    res = ObjectPoseEstimator(config).estimate(marker_image())
    assert len(res["corners_3d"]) == 8 and len(res["corners_2d"]) == 8
    assert len(res["keypoints"]) == 8


def test_no_marker_is_success_with_zero_detections(config):
    res = ObjectPoseEstimator(config).estimate(np.full((240, 320, 3), 255, np.uint8))
    assert res["success"] and res["num_detections"] == 0 and res["objects"] == []


def test_unknown_dictionary_reports_error():
    res = ObjectPoseEstimator({"models": {"object_pose": {"dictionary": "NOPE"}}}).estimate(
        np.zeros((50, 50, 3), np.uint8))
    assert res["success"] is False
