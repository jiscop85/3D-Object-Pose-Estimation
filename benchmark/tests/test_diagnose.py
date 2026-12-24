import numpy as np
import pytest

from posebench import dataset as data
from posebench import diagnose as dg
from posebench import methods
from posebench.methods import Estimate
from posebench.objects import objects

BRACKET = objects()[0]


def bracket_scenes(count=20):
    for i in range(count):
        s = data.load("val", i)
        for g in s.instances:
            if g.object_id == 1:
                yield i, s, g


def test_scaled_camera_sees_the_same_scene_in_more_pixels():
    big = dg.scaled(data.CAMERA)
    small, large = data.make_scene([2, 0], noise=False), data.make_scene([2, 0], big, noise=False)
    assert [k.object_id for k in small.instances] == [k.object_id for k in large.instances]
    for a, b in zip(small.instances, large.instances):
        assert np.allclose(a.rotation, b.rotation) and np.allclose(a.translation, b.translation)
        area = (small.labels == a.object_id).sum(), (large.labels == a.object_id).sum()
        assert 12 < area[1] / area[0] < 20                              # about 4 x 4 as many pixels


def test_default_scene_is_unchanged_by_the_diagnosis_options():
    a, b = data.load("val", 3), data.make_scene(data.scene_seed("val", 3), data.CAMERA, noise=True)
    assert (a.rgb == b.rgb).all() and (a.depth == b.depth).all()


def test_each_cause_is_recognised():
    i, s, g = next(bracket_scenes())
    seed, big = data.scene_seed("val", i), dg.scaled(data.CAMERA)
    views = ((data.CAMERA, data.make_scene(seed, noise=False)), (big, data.make_scene(seed, big, noise=False)))
    mask = s.labels == 1

    def estimate(r, t, m=mask):
        return Estimate(1, 1.0, m, (0, 0, 1, 1), r, t)
    assert dg.cause(BRACKET, 1, None, s, views) == "segmentation"
    assert dg.cause(BRACKET, 1, estimate(g.rotation, g.translation, mask & False), s, views) == "segmentation"
    assert dg.cause(BRACKET, 1, estimate(g.rotation, g.translation + [0, 0, .03]), s, views) == "search"
    # the truth itself cannot be told apart from the truth: the gap is zero at every resolution
    assert dg.cause(BRACKET, 1, estimate(g.rotation, g.translation), s, views) == "ambiguous view"


def found_from_true_rotation(centred, monkeypatch):
    monkeypatch.setattr(methods, "CENTRED_STARTS", centred)
    hits = []
    for _, s, g in bracket_scenes():
        mask = s.labels == 1
        observed = data.CAMERA.backproject(s.depth)[mask & (s.depth > 0)]
        _, r, t = methods.search(BRACKET, observed, s.depth, mask, [g.rotation])
        hits.append(dg.pose_error(BRACKET, (r, t), (g.rotation, g.translation)) < .1)
    return np.mean(hits)


def test_search_keeps_the_true_rotation_when_it_starts_there(monkeypatch):
    """The cause found by ``diagnose``: with the origin of the bracket placed behind the observed points, ICP left even
    the true rotation in half of the cases. Starting with the visible centre on the observed centre fixes that."""
    new, old = found_from_true_rotation(True, monkeypatch), found_from_true_rotation(False, monkeypatch)
    assert new >= .9
    assert new > old + .25


def test_start_translation_is_close_to_the_truth():
    errors = []
    for _, s, g in bracket_scenes():
        observed = data.CAMERA.backproject(s.depth)[(s.labels == 1) & (s.depth > 0)]
        guess = g.translation + [.02, -.02, .03]
        t = methods.start_translation(BRACKET, g.rotation, guess, observed)
        errors.append(np.linalg.norm(t - g.translation))
    assert np.median(errors) < .01


@pytest.mark.parametrize("name", ["coordinates-depth-search", "colour-icp"])
def test_both_searching_methods_get_the_same_number_of_starts(name):
    assert methods.METHODS[name].starts == methods.CoordinatesDepthSearch.starts
