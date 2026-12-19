import numpy as np
import pytest

from src.human_pose import HumanPoseEstimator


def test_demo_skeleton_is_deterministic_and_flagged(config):
    img = np.zeros((480, 640, 3), np.uint8)
    est = HumanPoseEstimator(config)
    a, b = est.estimate(img), est.estimate(img)
    assert a["success"] and a["backend"] == "mock" and "warning" in a
    assert a["keypoints"] == b["keypoints"]
    assert len(a["keypoints"]) == 17 and a["num_detections"] == 1


def test_keypoints_inside_image(config):
    res = HumanPoseEstimator(config).estimate(np.zeros((300, 500, 3), np.uint8))
    for k in res["keypoints"]:
        assert 0 <= k["x"] <= 500 and 0 <= k["y"] <= 300


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        HumanPoseEstimator({"models": {"human_pose": {"backend": "nope"}}})


def test_forced_mmpose_without_install_reports_error():
    est = HumanPoseEstimator({"models": {"human_pose": {"backend": "mmpose"}}})
    res = est.estimate(np.zeros((100, 100, 3), np.uint8))
    try:
        import mmpose  # noqa: F401
    except ImportError:
        assert res["success"] is False and "MMPose" in res["error"]
