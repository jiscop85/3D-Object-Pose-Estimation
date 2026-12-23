import numpy as np
import pytest

from posebench import metrics as m
from posebench.core import ZBuffer, nearest, render_depth
from posebench.dataset import CAMERA
from posebench.objects import objects, rot_z

BRACKET, PIN, BLOCK, FLANGE = objects()
R0, T0 = rot_z(.4) @ np.array([[1, 0, 0], [0, 0, -1.0], [0, 1, 0]]), np.array([.02, -.01, .5])


@pytest.mark.parametrize("mesh", objects(), ids=lambda o: o.name)
def test_symmetries_really_leave_the_surface_unchanged(mesh):
    for s in mesh.symmetries:
        assert np.allclose(s @ s.T, np.eye(3)) and np.isclose(np.linalg.det(s), 1)
        assert nearest(mesh.vertices @ s.T, mesh.vertices)[0].max() < 1e-9


@pytest.mark.parametrize("mesh", objects(), ids=lambda o: o.name)
def test_a_perfect_pose_and_every_equivalent_pose_get_full_marks(mesh):
    depth = render_depth(mesh, R0, T0, CAMERA)
    for s in mesh.symmetries[::7]:
        e = m.pose_errors(mesh, CAMERA, depth, (R0 @ s, T0), (R0, T0))
        assert e["mssd"] < 1e-9 and e["mspd"] < 1e-6 and e["vsd"].max() == 0
        assert m.recalls(e)["ar"] == 1


def test_shift_gives_the_expected_errors():
    t = T0 + [.01, 0, 0]
    assert m.add(BRACKET.points, R0, t, R0, T0) == pytest.approx(.01)
    assert m.mssd(BRACKET.vertices, BRACKET.symmetries, R0, t, R0, T0) == pytest.approx(.01)
    z = (BRACKET.vertices @ R0.T + T0)[:, 2]
    assert m.mspd(BRACKET.vertices, BRACKET.symmetries, CAMERA, R0, t, R0, T0) == pytest.approx(200 * .01 / z.min())


def test_wrong_side_of_an_asymmetric_object_is_an_error():
    turned = R0 @ np.diag([-1.0, -1, 1])
    assert m.mssd(BRACKET.vertices, BRACKET.symmetries, turned, T0, R0, T0) > .5 * BRACKET.diameter
    assert m.mssd(BLOCK.vertices, BLOCK.symmetries, turned, T0, R0, T0) < 1e-9


def test_vsd_is_one_without_any_overlap_or_view():
    empty = np.zeros((CAMERA.height, CAMERA.width))
    far = m.vsd(BLOCK, CAMERA, empty, R0, T0 + [.3, 0, 0], R0, T0)
    assert (far == 1).all()
    wall = np.full_like(empty, .2)                               # everything hidden behind a wall
    assert (m.vsd(BLOCK, CAMERA, wall, R0, T0, R0, T0) == 1).all()


def test_object_behind_the_camera_is_rejected():
    assert m.mspd(PIN.vertices, PIN.symmetries, CAMERA, R0, -T0, R0, T0) == np.inf


def test_average_precision_by_hand():
    box = (10, 10, 20, 20)
    truths = [(0, box), (1, box)]
    assert m.average_precision([(0, .9, box), (1, .8, box)], truths).mean() == 1
    # one hit, then one false alarm: precision 1 up to recall 0.5, which is 51 of the 101 recall levels
    assert m.average_precision([(0, .9, box), (0, .8, (70, 70, 9, 9))], truths)[0] == pytest.approx(51 / 101)
    assert m.average_precision([], truths).mean() == 0
    assert np.isnan(m.average_precision([], [])).all()
    assert m.average_precision([(0, .9, box), (0, .8, box)], [(0, box)])[0] == 1       # double detection


def test_average_precision_agrees_with_pycocotools():
    coco = pytest.importorskip("pycocotools.coco")
    from pycocotools.cocoeval import COCOeval
    rng = np.random.default_rng(1)
    truths, found = [], []
    for image in range(1, 31):
        for _ in range(rng.integers(0, 4)):
            b = [*rng.uniform(0, 100, 2), *rng.uniform(10, 50, 2)]
            truths.append((image, b))
            if rng.random() < .8:
                found.append((image, float(rng.random()), [b[0] + rng.normal(0, 3), b[1] + rng.normal(0, 3), *b[2:]]))
    c = coco.COCO()
    c.dataset = {"info": {}, "images": [{"id": i} for i in range(1, 31)], "categories": [{"id": 1}], "annotations": [
        {"id": j, "image_id": i, "category_id": 1, "bbox": b, "area": b[2] * b[3], "iscrowd": 0}
        for j, (i, b) in enumerate(truths, 1)]}
    c.createIndex()
    e = COCOeval(c, c.loadRes([{"image_id": i, "category_id": 1, "score": s, "bbox": b} for i, s, b in found]), "bbox")
    e.evaluate()
    e.accumulate()
    e.summarize()
    assert m.average_precision(found, truths).mean() == pytest.approx(e.stats[0], abs=1e-12)


# ---------------------------------------------------------------- C++ core
def test_rasteriser_gives_the_exact_depth_of_a_tilted_plane():
    n, d = np.array([.2, -.1, 1.0]), .5
    corners = np.array([[x, y, (d - .2 * x + .1 * y)] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    z = ZBuffer(CAMERA).draw(corners, np.array([[0, 1, 2], [0, 2, 3]]), np.eye(3), np.zeros(3)).depth
    exact = d / (CAMERA.backproject(np.ones(z.shape)) @ n)
    assert np.abs(z - exact).max() < 1e-6


def test_no_holes_along_shared_edges():
    """The diagonal of these squares runs exactly through pixel centres; rounding must not lose any of them."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        z, s = rng.uniform(.3, 2, 2)
        corners = np.array([[-s, -s, z], [s, -s, z], [s, s, z], [-s, s, z]])
        depth = ZBuffer(CAMERA).draw(corners, np.array([[0, 1, 2], [0, 2, 3]]), np.eye(3), np.zeros(3)).depth
        half = int(200 * s / z) - 1
        assert np.isfinite(depth[max(60 - half, 0):60 + half, max(80 - half, 0):80 + half]).all()


def test_closer_object_hides_the_other_in_either_order():
    for order in ((1, 2), (2, 1)):
        z = ZBuffer(CAMERA)
        for i in order:
            z.draw(PIN.vertices, PIN.faces, np.eye(3), np.array([0, 0, .3 * i]), i)
        assert z.object_id[60, 80] == 1


def test_normals_point_outwards():
    for mesh in (PIN, BLOCK):
        assert (np.einsum("ij,ij->i", mesh.normals(), mesh.vertices[mesh.faces].mean(1)) > 0).all()


def test_nearest_equals_brute_force():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(50, 3)), rng.normal(size=(70, 3))
    d = np.linalg.norm(a[:, None] - b, axis=-1)
    distance, index = nearest(a, b)
    assert np.allclose(distance, d.min(1)) and (index == d.argmin(1)).all()
