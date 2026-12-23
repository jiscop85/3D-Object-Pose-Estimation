import json

import numpy as np
import pytest

from posebench import dataset as data
from posebench import evaluate as ev
from posebench.geometry import icp, pnp, ransac_rigid, rigid
from posebench.methods import METHODS, NETWORK, Estimate
from posebench.objects import objects

RESULTS = ev.RESULTS


# ---------------------------------------------------------------- data
def test_scene_is_reproducible_and_splits_do_not_overlap():
    a, b = data.load("test", 5), data.load("test", 5)
    assert (a.rgb == b.rgb).all() and (a.depth == b.depth).all()
    seeds = [tuple(data.scene_seed(s, 0)) for s in data.SPLITS]
    assert len(set(seeds)) == 3
    with pytest.raises(IndexError):
        data.load("test", data.SPLITS["test"][0])


def test_labels_coordinates_and_poses_are_consistent():
    """Object coordinates, moved by the true pose, must land on the pixel they were read from."""
    cam, checked = data.CAMERA, 0
    for i in range(20):
        s = data.load("val", i)
        for k in s.instances:
            y, x = np.nonzero(s.labels == k.object_id)
            p = s.coordinates[y, x] @ k.rotation.T + k.translation
            assert np.abs(cam.project(p) - np.stack([x, y], 1)).max() < 1e-2
            assert (np.abs(s.coordinates[y, x]) <= objects()[k.object_id - 1].extent + 1e-5).all()
            assert data.box_of(s.labels == k.object_id) == k.box
            checked += 1
    assert checked > 40


def test_splits_match_the_published_checksums():
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    now = data.checksum("val")
    assert now["sha256"] == manifest["val"]["sha256"]
    assert now["mean_rgb"] == pytest.approx(manifest["val"]["mean_rgb"], abs=.02)


# ---------------------------------------------------------------- geometry
def true_matches(i=0):
    s = data.load("val", i)
    k = s.instances[0]
    y, x = np.nonzero(s.labels == k.object_id)
    return objects()[k.object_id - 1], k, s.coordinates[y, x].astype(float), np.stack([x, y], 1)


def test_pnp_recovers_the_pose_with_a_third_of_the_matches_wrong():
    _, k, points, pixels = true_matches()
    rng = np.random.default_rng(0)
    bad = rng.random(len(points)) < .33
    points[bad] += rng.normal(0, .05, (bad.sum(), 3))
    r, t, share = pnp(points, pixels, data.CAMERA)
    assert np.abs(r - k.rotation).max() < .02 and np.linalg.norm(t - k.translation) < .003 and share < .75


def test_rigid_fits():
    mesh, k, points, _ = true_matches()
    seen = points @ k.rotation.T + k.translation
    assert np.allclose(rigid(points, seen)[0], k.rotation)
    noisy = seen.copy()
    noisy[::4] += .1
    r, t, _ = ransac_rigid(points, noisy, np.random.default_rng(0))
    assert np.abs(r - k.rotation).max() < 1e-6
    r, t = icp(mesh, seen, k.rotation, k.translation + .004)
    assert np.linalg.norm(t - k.translation) < .004 * np.sqrt(3)


def test_too_few_points_give_no_pose():
    assert pnp(np.zeros((3, 3)), np.zeros((3, 2)), data.CAMERA) is None
    assert ransac_rigid(np.zeros((3, 3)), np.zeros((3, 3)), np.random.default_rng(0)) is None


# ---------------------------------------------------------------- evaluation
class Oracle:
    """Knows the answer: ``evaluate`` must give it full marks."""

    def __init__(self, count, turn=np.eye(3), skip=None):
        self.scenes = {data.load("val", i).rgb.tobytes(): data.load("val", i) for i in range(count)}
        self.turn, self.skip = turn, skip

    def __call__(self, rgb, depth):
        s = self.scenes[rgb.tobytes()]
        return [Estimate(k.object_id, 1.0, s.labels == k.object_id, k.box, k.rotation @ self.turn, k.translation)
                for k in s.instances if k.object_id != self.skip]


def test_oracle_gets_full_marks():
    r = ev.evaluate(Oracle(12), "clean", 12, split="val")
    assert r["ap"] == r["ar"] == r["add_10"] == 1 and r["miou"] > .99


def test_missed_objects_count_as_zero():
    full, r = (ev.evaluate(Oracle(12, skip=s), "clean", 12, split="val") for s in (None, 3))
    assert r["instances"] == full["instances"] and r["by_object"]["block"]["ar"] == 0
    assert r["ar"] == pytest.approx(1 - r["by_object"]["block"]["instances"] / r["instances"])


def test_check_reports_a_drop_and_accepts_an_improvement():
    ref = {"methods": {"x": {"conditions": {"clean": {m: .5 for m in ("ap", "miou", *ev.POSE)}}}}}
    new = json.loads(json.dumps(ref))
    new["methods"]["x"]["conditions"]["clean"].update(ar=.4, ap=.9)
    assert ev.compare(ref, ref) == [] and ev.compare(new, ref) == ["x/clean/ar: 0.500 -> 0.400"]


@pytest.mark.skipif(not NETWORK.exists(), reason="no trained network")
@pytest.mark.parametrize("name", list(METHODS))
def test_methods_run_on_ordinary_and_empty_images(name):
    s = data.load("val", 0)
    method = METHODS[name]()
    found = method(s.rgb, s.depth)
    assert found and all(e.mask.shape == s.labels.shape for e in found)
    assert isinstance(method(np.full_like(s.rgb, 128), np.zeros_like(s.depth)), list)


def test_symmetric_loss_is_zero_for_any_equivalent_pose():
    torch = pytest.importorskip("torch")
    from posebench.model import coordinate_loss, symmetry_tensors
    s = data.load("val", 0)
    labels, target = torch.tensor(s.labels[None]).long(), torch.tensor(s.coordinates[None]).permute(0, 3, 1, 2)
    prediction = torch.zeros_like(target)
    for k, m in enumerate(objects(), 1):
        mask = s.labels == k
        prediction[0][:, mask] = torch.tensor((s.coordinates[mask] @ m.symmetries[-1] / m.extent).T,
                                              dtype=torch.float32)
    assert coordinate_loss(prediction, target, labels, symmetry_tensors()) < 1e-5
