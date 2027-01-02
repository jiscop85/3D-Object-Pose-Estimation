import json

import cv2
import numpy as np
import pytest

from posebench import dataset as data
from posebench import evaluate as ev
from posebench.geometry import icp, pnp, ransac_rigid, rigid
from posebench.methods import METHODS, Estimate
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


def test_changelog_of_the_data_fits_the_checksums_and_the_results():
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    versions = json.loads((RESULTS / "data_versions.json").read_text())
    assert ev.version_problems(manifest, versions) == []
    for name in ("benchmark.json", "reference.json"):          # published scores name data with today's test scenes
        assert ev.same_scenes(json.loads((RESULTS / name).read_text())["data_version"], data.DATA_VERSION, versions)


def test_grown_validation_split_keeps_its_first_scenes():
    """Version 2 added validation scenes; the first 100, on which the earlier ablations ran, are those of version 1."""
    first = json.loads((RESULTS / "data_versions.json").read_text())["versions"][0]["splits"]["val"]
    assert data.checksum("val", first["scenes"])["sha256"] == first["sha256"]


def test_changed_data_without_a_new_version_is_refused():
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    versions = json.loads((RESULTS / "data_versions.json").read_text())
    n = len(versions["versions"]) + 1                                   # the next version
    changed = {**manifest, "val": {**manifest["val"], "sha256": "0" * 64}}
    assert any("val differs" in p for p in ev.version_problems(changed, versions))
    splits = {**versions["versions"][-1]["splits"], "val": changed["val"]}
    added = {"versions": versions["versions"] + [{"version": n, "change": "new val scenes", "splits": splits}]}
    assert ev.version_problems(changed, added, version=n) == []
    assert ev.version_problems(changed, added) != []                     # the code must name the new version too
    same = {"versions": versions["versions"] + [{**versions["versions"][-1], "version": n}]}
    assert f"version {n} changes no split" in ev.version_problems(manifest, same, version=n)
    silent = {"versions": [{**added["versions"][0], "change": ""}, *added["versions"][1:]]}
    assert "version 1 says nothing about what changed" in ev.version_problems(changed, silent, version=n)


def test_check_refuses_scores_from_other_data():
    reference = json.loads((RESULTS / "reference.json").read_text())
    assert ev.compare({**reference, "data_version": data.DATA_VERSION + 1}, reference)
    versions = json.loads((RESULTS / "data_versions.json").read_text())
    one, two = versions["versions"][:2]
    assert ev.compare({**reference, "data_version": 2}, {**reference, "data_version": 1}, changelog=versions) == []
    other = {**two, "splits": {**two["splits"], "test": {**two["splits"]["test"], "sha256": "0" * 64}}}
    changed = {"versions": [one, other]}                                 # a version 2 with other test scenes
    assert ev.compare({**reference, "data_version": 2}, {**reference, "data_version": 1}, changelog=changed)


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


def test_plane_icp_finishes_where_point_to_point_icp_stops():
    """From 6 degrees and 1 cm off the true pose of a fully visible bracket, point-to-point ICP stops more than 2 % of
    the diameter away; point-to-plane ICP gets within 1 %."""
    from posebench.diagnose import pose_error
    from posebench.geometry import plane_icp
    mesh = objects()[0]
    turn = cv2.Rodrigues(np.radians(6) * np.array([1.0, 1, 0]) / np.sqrt(2))[0]
    for i in (3, 4, 5):
        s = data.load("val", i)
        k = next(g for g in s.instances if g.object_id == 1)
        assert k.visible > .9
        seen = data.CAMERA.backproject(s.depth)[(s.labels == 1) & (s.depth > 0)]
        start, truth = (k.rotation @ turn, k.translation + [.01, 0, 0]), (k.rotation, k.translation)
        assert pose_error(mesh, icp(mesh, seen, *start), truth) > .02
        assert pose_error(mesh, plane_icp(mesh, seen, *start), truth) < .01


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


def test_hidden_parts_weigh_more_in_the_segmentation_loss():
    torch = pytest.importorskip("torch")
    from posebench.train import hidden_pixels, segmentation_loss
    s = next(s for s in map(lambda i: data.load("train", i), range(50)) if any(g.visible < .5 for g in s.instances))
    hidden = hidden_pixels(s)
    expected = np.isin(s.labels, [g.object_id for g in s.instances if g.visible < .5])
    assert hidden.any() and (hidden == expected).all() and (s.labels[hidden] > 0).all()
    labels = torch.tensor(s.labels[None]).long()
    scores = torch.zeros(1, len(objects()) + 1, *s.labels.shape)
    scores[0, 0] = 5.0                                        # everything called background, as for the missed pins
    h = torch.tensor(hidden[None]).float()
    plain = torch.nn.functional.cross_entropy(scores, labels)
    assert segmentation_loss(scores, labels, h, 1.0) == plain
    assert torch.isclose(segmentation_loss(scores, labels, torch.zeros_like(h), 4.0), plain)
    each = torch.nn.functional.cross_entropy(scores, labels, reduction="none")
    assert torch.isclose(segmentation_loss(scores, labels, h, 4.0), plain + 3 * (each * h).mean())


def test_depth_conditions_change_only_the_depth():
    s = data.load("val", 0)
    for c in ("depth-noise", "depth-holes"):
        assert (data.degrade(s.rgb, c) == s.rgb).all()
        d = data.degrade_depth(s.depth, c)
        assert (d[s.depth == 0] == 0).all() and (d != s.depth).any()
    assert data.degrade_depth(s.depth, "blur") is s.depth
    holes = (data.degrade_depth(s.depth, "depth-holes") == 0).mean()
    assert .3 < holes < .5


def test_search_repairs_poses_that_do_not_explain_the_depth():
    """Mean depth agreement on ordinary scenes must be clearly higher than without the search."""
    from posebench.geometry import depth_agreement
    total = {}
    for name in ("coordinates-depth-icp", "coordinates-depth-search"):
        method, scores = METHODS[name](), []
        for i in range(12):
            s = data.load("val", i)
            for e in method(s.rgb, s.depth):
                scores.append(0 if e.rotation is None else depth_agreement(
                    objects()[e.object_id - 1], data.CAMERA, s.depth, e.mask, e.rotation, e.translation))
        total[name] = np.mean(scores)
    assert total["coordinates-depth-search"] > total["coordinates-depth-icp"] + .05


def test_looser_masks_only_extend_the_strict_mask():
    from posebench.methods import grow, object_labels
    p = np.zeros((5, 1, 6))                                            # five classes, background first; one row
    p[0, 0], p[1, 0] = [.2, .9, .6, .2, .6, .6], [.8, .1, .4, .8, .4, .4]
    assert object_labels(p).ravel().tolist() == [1, 0, 0, 1, 0, 0]          # the most likely class
    loose = object_labels(p, .3) == 1
    assert loose.ravel().tolist() == [True, False, True, True, True, True]
    assert (object_labels(p, .5) == object_labels(p)).all()
    seed = object_labels(p) == 1
    seed[0, 0] = False                                                 # the strict mask: only pixel 3
    assert grow(seed, loose).ravel().tolist() == [False, False, True, True, True, True]
    assert grow(np.zeros_like(seed), loose).sum() == 0                  # nothing to grow from


def test_onnx_and_torch_give_the_same_answer(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from posebench.runtime import Onnx, Torch, export
    export(tmp_path / "net.onnx")
    a, b = Torch(), Onnx(tmp_path / "net.onnx")
    for i in range(3):
        rgb = data.load("val", i).rgb
        for x, y in zip(a(rgb), b(rgb)):
            assert np.abs(x - y).max() < 1e-3


# ---------------------------------------------------------------- BOP format
def test_bop_files_hold_the_same_scene(tmp_path):
    import cv2

    from posebench import bop
    bop.write_dataset("val", tmp_path, 2)
    scene, s = tmp_path / "val" / "000001", data.load("val", 1)
    truth = json.loads((scene / "scene_gt.json").read_text())["1"]
    camera = json.loads((scene / "scene_camera.json").read_text())["1"]
    depth = cv2.imread(str(scene / "depth" / "000001.png"), cv2.IMREAD_UNCHANGED) * camera["depth_scale"] / 1e3
    assert np.abs(depth - s.depth).max() < 6e-5
    assert (cv2.imread(str(scene / "rgb" / "000001.png"))[..., ::-1] == s.rgb).all()
    for g, k in zip(truth, s.instances):
        assert g["obj_id"] == k.object_id and np.allclose(np.array(g["cam_t_m2c"]) / 1e3, k.translation)
        assert np.allclose(np.reshape(g["cam_R_m2c"], (3, 3)), k.rotation)


def test_bop_toolkit_reads_our_files(tmp_path):
    inout = pytest.importorskip("bop_toolkit_lib.inout")
    from posebench import bop
    bop.write_dataset("val", tmp_path, 2)
    truth = inout.load_scene_gt(str(tmp_path / "val" / "000001" / "scene_gt.json"))
    assert truth[0][0]["cam_R_m2c"].shape == (3, 3)
    model = inout.load_ply(str(tmp_path / "models" / "obj_000001.ply"))
    assert np.allclose(model["pts"] / 1e3, objects()[0].vertices, atol=1e-8)
    path = tmp_path / "method_posebench-val.csv"
    bop.write_results(METHODS["coordinates-depth-icp"](), "val", path, 2)
    rows = inout.load_bop_results(str(path))
    method, scenes = METHODS["coordinates-depth-icp"](), [data.load("val", i) for i in range(2)]
    found = [e for s in scenes for e in method(s.rgb, s.depth) if e.rotation is not None]
    assert len(rows) == len(found)
    assert np.allclose(rows[0]["R"], found[0].rotation) and np.allclose(rows[0]["t"][:, 0] / 1e3, found[0].translation)



def test_the_kept_network_is_the_one_compared_over_seeds():
    """``results/hidden_weight_4_seed_1.npz`` is the weight-4 network of seed 1 in ``results/seed_ablation.json``: it
    gives the same rows there, and rows unlike those of the weight-1 network of the same seed, or the test could not
    tell the two apart."""
    from posebench import diagnose as dg
    from posebench.runtime import Torch
    from posebench.train import restore
    path = RESULTS / "hidden_weight_4_seed_1.npz"
    assert restore(path)[1]["hidden_weight"] == 4 and "hidden_weight" not in restore(RESULTS / "coordinate_net.npz")[1]
    count = 4
    rows = json.loads((RESULTS / "seed_ablation.json").read_text())["instances"]
    kept, other = ([r for r in rows[k] if r["scene"] < count] for k in ("weight 4, seed 1", "weight 1, seed 1"))
    method = METHODS["coordinates-depth-search"]()
    method.net = Torch(path)
    mine = dg.instance_rows(method, count)
    assert [(r["scene"], r["object"]) for r in mine] == [(r["scene"], r["object"]) for r in kept]
    assert max(abs(a["iou"] - b["iou"]) for a, b in zip(mine, kept)) <= .01
    assert max(abs(a["iou"] - b["iou"]) for a, b in zip(mine, other)) > .01


def test_plain_methods_run_each_network_once():
    from posebench import diagnose as dg
    with pytest.raises(ValueError):
        dg.plain_methods(["a.npz", "a.npz"], 1)
    out = dg.plain_methods([RESULTS / "coordinate_net.npz"], 2, names=("coordinates-depth",))
    scores = out["networks"]["coordinate_net.npz"]["coordinates-depth"]
    assert out["split"] == "val" and set(scores) == {"ap", "miou", "ar", "add_10"} and 0 < scores["ar"] <= 1
