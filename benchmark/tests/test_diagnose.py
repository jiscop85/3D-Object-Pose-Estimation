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


def hidden_parts(count=100):
    """Every part of the first validation scenes that is less than half visible (14 of them)."""
    for i in range(count):
        s = data.load("val", i)
        for g in s.instances:
            if g.visible < dg.HIDDEN:
                yield s, g, objects()[g.object_id - 1]


def found_hidden_from_true_rotation(offsets, monkeypatch):
    monkeypatch.setattr(methods, "HIDDEN_OFFSETS", offsets)
    hits = []
    for s, g, mesh in hidden_parts():
        mask = s.labels == g.object_id
        observed = data.CAMERA.backproject(s.depth)[mask & (s.depth > 0)]
        _, r, t = methods.search(mesh, observed, s.depth, mask, [g.rotation])
        hits.append(dg.pose_error(mesh, (r, t), (g.rotation, g.translation)) < .1)
    return sum(hits), len(hits)


def test_search_keeps_the_true_rotation_of_hidden_parts(monkeypatch):
    """The cause found on the 27 hidden parts that the search missed: the observed points are only a piece of the
    visible side, so the visible centre is put 15 to 60 mm from the truth, and ICP loses even the true rotation. With
    more start translations it keeps it. Measured on the 14 hidden parts: 9 without, 14 with."""
    with_offsets, count = found_hidden_from_true_rotation(methods.HIDDEN_OFFSETS, monkeypatch)
    without, _ = found_hidden_from_true_rotation(0, monkeypatch)
    assert count == 14
    assert with_offsets >= 13
    assert with_offsets >= without + 4


def test_visible_parts_get_a_single_start_translation():
    """The extra starts cost time only where a part looks hidden: at its true rotation, no fully visible part of the
    first 20 validation scenes gets more than one."""
    counts = []
    for i in range(20):
        s = data.load("val", i)
        for g in s.instances:
            if g.visible >= .9:
                mask = s.labels == g.object_id
                observed = data.CAMERA.backproject(s.depth)[mask & (s.depth > 0)]
                mesh = objects()[g.object_id - 1]
                counts.append(len(methods.start_translations(mesh, g.rotation, np.median(observed, 0), observed, mask)))
    assert len(counts) > 30 and set(counts) == {1}


def test_spread_points_are_far_apart():
    rng = np.random.default_rng(0)
    points = rng.uniform(size=(500, 3))
    chosen = methods.spread(points, 8)
    assert len(chosen) == 8 and len({tuple(p) for p in chosen}) == 8
    gap = min(np.linalg.norm(a - b) for i, a in enumerate(chosen) for b in chosen[:i])
    random = points[rng.choice(500, 8, replace=False)]
    assert gap > min(np.linalg.norm(a - b) for i, a in enumerate(random) for b in random[:i])
    assert len(methods.spread(points[:3], 8)) == 3


@pytest.mark.parametrize("name", ["coordinates-depth-search", "colour-icp"])
def test_both_searching_methods_get_the_same_number_of_starts(name):
    assert methods.METHODS[name].starts == methods.CoordinatesDepthSearch.starts


def network_guesses(count=10, turned=False, scenes=20):
    """For each bracket in the first validation scenes: the true rotation and the start rotations from the network."""
    net = methods.CoordinatesDepthSearch()
    for _, s, g in bracket_scenes(scenes):
        cloud = data.CAMERA.backproject(s.depth)
        for e, _, points in net.segments(s.rgb):
            if e.object_id == 1:
                read = s.depth[e.mask] > 0
                yield g.rotation, methods.guesses(points[read], cloud[e.mask][read], np.random.default_rng(0), count,
                                                  turned)


def test_network_starts_are_closer_to_the_truth_than_random_ones():
    """The point of ``guesses``: the same number of starts, taken from the network, lands nearer the true rotation."""
    rng = np.random.default_rng(0)
    from_network, from_random = [], []
    for truth, starts in network_guesses():
        assert len(starts) == 10
        from_network.append(min(methods.angle(r, truth) for r in starts))
        from_random.append(min(methods.angle(data.random_rotation(rng), truth) for _ in starts))
    assert np.median(from_network) < np.median(from_random) - 10


def test_half_turns_help_where_the_network_swaps_the_ends():
    """All 72 brackets of the validation split: how many have a start within 30 degrees of the truth. This is true, but
    it did not raise the average recall (``results/start_ablation.json``), so the half turns are off by default."""
    turned = [min(methods.angle(r, t) for r in s) for t, s in network_guesses(turned=True, scenes=100)]
    plain = [min(methods.angle(r, t) for r in s) for t, s in network_guesses(scenes=100)]
    assert all(a <= b + 1e-6 for a, b in zip(turned, plain))              # the plain rotations are among the turned
    assert sum(a < 30 for a in turned) >= sum(b < 30 for b in plain) + 8   # measured: 64 against 53


def test_guesses_are_rotations_and_apart():
    rng = np.random.default_rng(3)
    points = rng.normal(size=(300, 3)) * .03
    r = data.random_rotation(rng)
    observed = points @ r.T + [0, 0, .5] + rng.normal(size=points.shape) * .01
    plain = methods.guesses(points, observed, np.random.default_rng(0), 6)
    assert 1 <= len(plain) <= 6
    assert all(methods.angle(a, b) > 30 for i, a in enumerate(plain) for b in plain[:i])
    assert methods.angle(plain[0], r) < 15                                  # the best one is first
    for q in methods.guesses(points, observed, np.random.default_rng(0), 6, turned=True):
        assert np.allclose(q @ q.T, np.eye(3)) and np.isclose(np.linalg.det(q), 1)
    assert methods.guesses(points[:5], observed[:5], np.random.default_rng(0), 6) == []


def test_network_starts_do_not_add_to_the_budget(monkeypatch):
    """Starts from the network replace random ones, so both searching methods still try the same number."""
    seen = []
    real = methods.search

    def counting(mesh, observed, depth, mask, rotations, **kw):
        seen.append(len(rotations))
        return real(mesh, observed, depth, mask, rotations[:2], **kw)
    monkeypatch.setattr(methods, "search", counting)
    net = methods.CoordinatesDepthSearch()
    for i in range(6):
        s = data.load("val", i)
        net(s.rgb, s.depth)
    assert seen and all(n == methods.CoordinatesDepthSearch.starts for n in seen)


def test_instance_rows_give_the_average_recall_of_evaluate():
    from posebench.evaluate import evaluate
    method = methods.METHODS["coordinates-depth"]()
    rows = dg.instance_rows(method, 4)
    assert np.mean([r["ar"] for r in rows]) == pytest.approx(evaluate(method, "clean", 4, split="val")["ar"], abs=1e-3)
    assert all(r["visible"] < dg.HIDDEN for r in rows if "cause" in r)


def test_paired_interval_of_the_difference():
    a = [{"scene": i // 2, "visible": .3, "ar": .5 + .1 * (i % 3)} for i in range(40)]
    same, ci = dg.paired_interval(a, a, lambda r: True)
    assert same == 0 and ci == [0, 0]
    better = [{**r, "ar": r["ar"] + .2} for r in a]
    d, ci = dg.paired_interval(better, a, lambda r: True)
    assert d == pytest.approx(.2) and ci == pytest.approx([.2, .2])
    d, ci = dg.paired_interval(better, a, lambda r: r["scene"] < 5)        # only the instances that are kept count
    assert d == pytest.approx(.2)


def test_pieces_start_with_the_largest_and_leave_out_small_ones():
    mask = np.zeros((10, 30), bool)
    mask[1:4, 1:4] = True                                              # 9 pixels
    mask[1:6, 10:15] = True                                            # 25 pixels, the largest
    mask[1:5, 20:25] = True                                            # 20 pixels
    mask[8, 28] = True                                                 # 1 pixel
    parts = methods.pieces(mask, 2, least=5)
    assert [p.sum() for p in parts] == [25, 20, 9]
    assert (parts[0] == methods.largest_part(mask)).all()
    assert [p.sum() for p in methods.pieces(mask, 2, least=10)] == [25, 20]
    assert [p.sum() for p in methods.pieces(mask, 0)] == [25]
    assert methods.pieces(np.zeros_like(mask), 2)[0].sum() == 0


def hit(name, scene, object_id):
    s = data.load("val", scene)
    g = next(g for g in s.instances if g.object_id == object_id)
    e = next((e for e in methods.METHODS[name]()(s.rgb, s.depth) if e.object_id == object_id), None)
    return e is not None and e.rotation is not None and dg.pose_error(
        objects()[object_id - 1], (e.rotation, e.translation), (g.rotation, g.translation)) < .1


@pytest.mark.parametrize("name, scene, object_id", [("coordinates-depth-search", 316, 2),
                                                    ("coordinates-depth-search", 322, 4), ("colour-icp", 282, 4)])
def test_a_part_is_found_in_a_smaller_piece_of_its_mask(name, scene, object_id, monkeypatch):
    """Parts whose largest mask piece is not the part but a distractor box of similar colour (validation scenes 316:
    the pin, 44 % visible; 322: the flange, 49 % visible; 282: the flange, fully visible, for the classical method).
    Their pose is found only when the next piece is tried too."""
    assert hit(name, scene, object_id)
    monkeypatch.setattr(methods, "OTHER_PIECES", 0)
    assert not hit(name, scene, object_id)


def test_network_masks_count_what_a_network_gives_each_part():
    """A network that knows the labels finds every pixel; one that calls everything background finds none, and every
    mostly hidden part counts as called background."""
    def perfect(rgb):
        s = next(s for s in scenes if (s.rgb == rgb).all())
        return np.eye(len(objects()) + 1)[s.labels].transpose(2, 0, 1), None

    def background(rgb):
        p = np.zeros((len(objects()) + 1, *rgb.shape[:2]))
        p[0] = 1
        return p, None
    scenes = [data.load("val", i) for i in range(12)]
    good, bad = dg.network_masks(perfect, 12), dg.network_masks(background, 12)
    assert good["hidden"] == bad["hidden"] == sum(g.visible < dg.HIDDEN for s in scenes for g in s.instances) > 0
    assert good["miou"] == 1 and good["hidden_pixels_found"] == {"strict": 1, "loose": 1}
    assert sum(good["hidden_mostly_background"].values()) == 0
    assert bad["miou"] == 0 and sum(bad["hidden_mostly_background"].values()) == bad["hidden"]


def test_each_network_is_compared_once():
    with pytest.raises(ValueError):
        dg.training_ablation(["a.npz", "a.npz"], 1)


def test_training_pairs_give_each_network_minus_the_first():
    rows = [{"scene": i, "object": "pin", "visible": v, "iou": 1.0, "ar": .5} for i, v in enumerate((.3, .6, .95, .99))]
    better = [dict(r, ar=.7) for r in rows]
    pairs = dg.training_pairs({"reference": rows, "better": better, "same": rows})
    assert set(pairs) == {"better against reference", "same against reference"}
    assert pairs["better against reference"]["difference"]["all"]["mean"] == pytest.approx(.2)
    assert pairs["same against reference"]["difference"]["all"]["mean"] == 0


def test_network_setting_reads_weight_and_seed_from_the_name():
    assert dg.network_setting("x/hidden_weight_4_seed_2.npz") == (4.0, 2)
    assert dg.network_setting("hidden_weight_1.npz") == (1.0, 0)
    assert dg.network_setting("results/coordinate_net.npz") is None


def seed_run(tmp_path, name, weights, rest=.9):
    """A fake output of a training job: each network scores the given recall on mostly hidden parts and ``rest``
    elsewhere, on 8 scenes of two parts each."""
    visible = (.3, .6, .4, .95)
    data = {"instances": {}, "masks": {}}
    for path, ar in weights.items():
        data["instances"][path] = [{"scene": i // 2, "object": "pin", "visible": v, "iou": 1.0,
                                    "ar": ar if v < dg.HIDDEN else rest} for i, v in enumerate(visible * 4)]
        data["masks"][path] = {"hidden_mostly_background": {"pin": 1}, "hidden_pixels_found": {"strict": .7}}
    (tmp_path / name).write_text(__import__("json").dumps(data))
    return tmp_path / name


def test_seed_comparison_adopts_only_a_gain_that_holds_over_seeds(tmp_path):
    first = seed_run(tmp_path, "a.json", {"hidden_weight_1.npz": .5, "published.npz": 0,
                                          "hidden_weight_4_seed_1.npz": .6, "hidden_weight_1_seed_1.npz": .5})
    gain = seed_run(tmp_path, "b.json", {"hidden_weight_4.npz": .7})
    out = dg.seed_comparison([first, gain])
    assert out["seeds"] == [0, 1] and out["other_ahead_on_hidden"] == 2 and out["adopt"]
    assert out["pooled"]["hidden"]["mean"] == pytest.approx(.15)
    assert out["per_seed"]["0"]["difference"]["all"]["mean"] == pytest.approx(.2 / 2)
    assert out["per_seed"]["1"]["ar"][4.0]["hidden"] == .6
    # one seed loses as much as the other gains: no gain over seeds
    out = dg.seed_comparison([first, seed_run(tmp_path, "c.json", {"hidden_weight_4.npz": .4})])
    assert out["other_ahead_on_hidden"] == 1 and out["pooled"]["hidden"]["mean"] == 0 and not out["adopt"]
    # a gain on hidden parts paid for with the other parts is not adopted either
    worse = seed_run(tmp_path, "d.json", {"hidden_weight_4.npz": .7, "hidden_weight_4_seed_1.npz": .6}, rest=.7)
    reference = seed_run(tmp_path, "e.json", {"hidden_weight_1.npz": .5, "hidden_weight_1_seed_1.npz": .5})
    out = dg.seed_comparison([reference, worse])
    assert out["pooled"]["hidden"]["interval"][0] > 0 and out["pooled"]["all"]["mean"] < 0 and not out["adopt"]


def test_seed_comparison_decides_on_unrounded_values(tmp_path, monkeypatch):
    real = dg.paired_interval

    def barely(a, b, keep, repeats=2000):
        d, ci = real(a, b, keep, repeats)
        return d, [min(ci[0], 4e-4), ci[1]]
    monkeypatch.setattr(dg, "paired_interval", barely)
    first = seed_run(tmp_path, "a.json", {"hidden_weight_1.npz": .5, "hidden_weight_4.npz": .6})
    out = dg.seed_comparison([first])
    assert out["pooled"]["hidden"]["interval"][0] == 0 and out["adopt"]


def test_seed_comparison_refuses_a_network_twice_and_seeds_without_a_pair(tmp_path):
    a = seed_run(tmp_path, "a.json", {"hidden_weight_1.npz": .5, "hidden_weight_4.npz": .6})
    with pytest.raises(ValueError):
        dg.seed_comparison([a, a])
    with pytest.raises(ValueError):
        dg.seed_comparison([seed_run(tmp_path, "b.json", {"hidden_weight_1.npz": .5})])
