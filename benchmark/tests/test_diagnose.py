import numpy as np

from posebench import dataset as data
from posebench import diagnose as dg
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
