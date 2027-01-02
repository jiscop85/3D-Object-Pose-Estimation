"""Why does a method miss an object? Each miss is put into one of five causes.

    python -m posebench.diagnose            coordinates-depth-search on the validation split -> results/diagnosis.json
    python -m posebench.diagnose ablation   start translation and number of start rotations
                                            -> results/search_ablation.json
    python -m posebench.diagnose starts     start rotations from the network instead of random ones
                                            -> results/start_ablation.json
    python -m posebench.diagnose masks      which pixels the network's masks take in -> results/mask_ablation.json
    python -m posebench.diagnose finish     point-to-plane ICP for the finalists of the search, for both methods that
                                            search -> results/finish_ablation.json
    python -m posebench.diagnose offsets    more start translations for parts that look mostly hidden, for both methods
                                            that search, on all 500 validation scenes -> results/offset_ablation.json
    python -m posebench.diagnose pieces     where the pose from the largest piece of a mask is rejected, also the next
                                            pieces, for both methods that search, on all 500 validation scenes
                                            -> results/piece_ablation.json
    python -m posebench.diagnose hidden     both methods that search on parts less than half visible, on all 500
                                            validation scenes, with the cause of each miss -> results/hidden.json
    python -m posebench.diagnose training --weights A.npz B.npz ...
                                            networks trained in other ways (``train --hidden-weight``), compared on
                                            all 500 validation scenes: their masks, and coordinates-depth-search
                                            with each -> results/training_ablation.json
    python -m posebench.diagnose plain --weights A.npz B.npz ...
                                            the methods without a search, with each network, on all 500
                                            validation scenes -> results/plain_methods.json
    python -m posebench.diagnose seeds --runs A.json B.json ...
                                            two loss weights over several training seeds, from the outputs of
                                            training jobs -> results/seed_ablation.json

A miss is an instance whose estimated pose is 10 % of the object diameter or more away from the truth (ADD, or ADD-S
for symmetric objects). The estimate and the true pose are both rendered and compared with the depth image, first with
the input of the method, then with a perfect sensor, then with a perfect sensor of four times the resolution:

- ``segmentation``   nothing was found, or the mask covers less than half of the object
- ``search``         the true pose explains the input depth clearly better: a better pose existed but was not found
- ``sensor noise``   both explain the input equally well, but a perfect sensor tells them apart
- ``resolution``     a perfect sensor at the benchmark size cannot tell them apart, one with 4 x the pixels can
- ``ambiguous view`` even then both explain what the camera sees: this view does not determine the pose

Only the validation split is used, so nothing here is tuned on the test split.
"""
import argparse
import json
import re
from collections import Counter
from dataclasses import replace
from functools import wraps
from pathlib import Path

import numpy as np

from .dataset import CAMERA, load, make_scene, scene_seed
from .geometry import depth_agreement
from .methods import METHODS
from .metrics import MISSED, add, add_s, mask_iou, pose_errors, recalls
from .objects import objects

CAUSES = ("segmentation", "search", "sensor noise", "resolution", "ambiguous view")
MARGIN = .05                   # agreement gap that counts as "clearly better"
SCALE = 4


def scaled(camera, k=SCALE):
    """The same camera with k x k pixels in place of each pixel."""
    return replace(camera, fx=camera.fx * k, fy=camera.fy * k, cx=(camera.cx + .5) * k - .5,
                   cy=(camera.cy + .5) * k - .5, width=camera.width * k, height=camera.height * k)


def pose_error(mesh, est, gt):
    """ADD for objects without symmetry, ADD-S otherwise, as a share of the diameter."""
    return (add_s if mesh.symmetric else add)(mesh.points, *est, *gt) / mesh.diameter


def gap(mesh, camera, depth, mask, est, gt):
    """How much better the true pose explains the depth than the estimate (0 to 1; negative: the estimate fits best)."""
    return depth_agreement(mesh, camera, depth, mask, *gt) - depth_agreement(mesh, camera, depth, mask, *est)


def cause(mesh, object_id, estimate, scene, views, margin=MARGIN):
    """Cause of one miss. ``views`` gives the scene seen by a perfect sensor, at the benchmark size and scaled."""
    truth = scene.labels == object_id
    if estimate is None or estimate.rotation is None or mask_iou(estimate.mask, truth) < .5:
        return "segmentation"
    g = next(k for k in scene.instances if k.object_id == object_id)
    est, gt = (estimate.rotation, estimate.translation), (g.rotation, g.translation)
    if gap(mesh, CAMERA, scene.depth, truth, est, gt) > margin:
        return "search"
    for name, (camera, view) in zip(("sensor noise", "resolution"), views):
        if gap(mesh, camera, view.depth, view.labels == object_id, est, gt) > margin:
            return name
    return "ambiguous view"


def diagnose(method, count, split="val", threshold=.1):
    rows = []
    for i in range(count):
        s = load(split, i)
        estimates = {e.object_id: e for e in method(s.rgb, s.depth)}
        views = None
        for g in s.instances:
            mesh, e = objects()[g.object_id - 1], estimates.get(g.object_id)
            error = np.inf if e is None or e.rotation is None else pose_error(
                mesh, (e.rotation, e.translation), (g.rotation, g.translation))
            row = {"scene": i, "object": mesh.name, "visible": round(g.visible, 3),
                   "pixels": int((s.labels == g.object_id).sum()), "error": round(float(min(error, 9.99)), 3)}
            if error >= threshold:
                if views is None:
                    seed, big = scene_seed(split, i), scaled(CAMERA)
                    views = ((CAMERA, make_scene(seed, noise=False)), (big, make_scene(seed, big, noise=False)))
                row["cause"] = cause(mesh, g.object_id, e, s, views)
                if e is not None and e.rotation is not None:       # what the method itself saw: its mask, the input
                    row["own_agreement"] = round(depth_agreement(mesh, CAMERA, s.depth, e.mask, e.rotation,
                                                                 e.translation), 3)
            rows.append(row)
    return rows


def summary(rows):
    out = {}
    for mesh in objects():
        mine = [r for r in rows if r["object"] == mesh.name]
        misses = [r for r in mine if "cause" in r]
        out[mesh.name] = {"instances": len(mine), "misses": len(misses),
                          "causes": {c: Counter(r["cause"] for r in misses)[c] for c in CAUSES},
                          "median_pixels": {"hit": median(r["pixels"] for r in mine if "cause" not in r),
                                            "miss": median(r["pixels"] for r in misses)}}
    return out


def median(values):
    values = list(values)
    return float(np.median(values)) if values else None


def without(*names):
    """The comparisons made before a setting existed run without it, so that their files can be reproduced."""
    def wrap(job):
        @wraps(job)
        def run(*args, **kwargs):
            from . import methods
            keep = [getattr(methods, n) for n in names]
            for n in names:
                setattr(methods, n, 0)
            try:
                return job(*args, **kwargs)
            finally:
                for n, k in zip(names, keep):
                    setattr(methods, n, k)
        return run
    return wrap


as_it_was = without("PLANE_FINISH", "HIDDEN_OFFSETS", "OTHER_PIECES")


@as_it_was
def ablation(count=100, starts=(40, 160, 320)):
    """The search of ``coordinates-depth-search`` with the old and the new start translation and several numbers of
    start rotations, on the validation split. This is where the defaults were chosen."""
    from . import methods
    from .evaluate import evaluate
    keep, out = (methods.CENTRED_STARTS, methods.CoordinatesDepthSearch.starts), []
    guided, methods.CoordinatesDepthSearch.guided = methods.CoordinatesDepthSearch.guided, 0   # random starts only
    try:
        for centred in (False, True):
            for n in starts:
                methods.CENTRED_STARTS, methods.CoordinatesDepthSearch.starts = centred, n
                r = evaluate(methods.CoordinatesDepthSearch(), "clean", count, split="val")
                out.append({"start": "visible centre" if centred else "origin behind the points", "rotations": n,
                            "ar": round(r["ar"], 3), "add_10": round(r["add_10"], 3),
                            "bracket_ar": round(r["by_object"]["bracket"]["ar"], 3),
                            "median_ms": round(r["latency_ms"]["median"])})
                print(out[-1], flush=True)
    finally:
        methods.CENTRED_STARTS, methods.CoordinatesDepthSearch.starts = keep
        methods.CoordinatesDepthSearch.guided = guided
    return out


STARTS = ((0, 160, False), (10, 160, False), (10, 160, True), (20, 160, False), (40, 160, False), (10, 40, False),
          (10, 80, False))


@as_it_was
def start_ablation(count=100, settings=STARTS):
    """Where the start rotations of the search come from, on the validation split: (rotations from the network, all
    start rotations, also turned by half a turn). The rest of the starts are random. This is where ``guided`` and
    ``turned`` were chosen."""
    from . import methods
    from .evaluate import evaluate
    cls, out = methods.CoordinatesDepthSearch, []
    keep = cls.guided, cls.starts, cls.turned
    try:
        for guided, starts, turned in settings:
            cls.guided, cls.starts, cls.turned = guided, starts, turned
            r = evaluate(cls(), "clean", count, split="val")
            out.append({"from_network": guided * (4 if turned else 1) if guided else 0, "turned": turned,
                        "rotations": starts, "ar": round(r["ar"], 3), "add_10": round(r["add_10"], 3),
                        "bracket_ar": round(r["by_object"]["bracket"]["ar"], 3),
                        "median_ms": round(r["latency_ms"]["median"])})
            print(out[-1], flush=True)
    finally:
        cls.guided, cls.starts, cls.turned = keep
    return out


FOREGROUND = ((None, False), (.4, False), (.3, False), (.2, False), (.1, False), (.3, True), (.2, True), (.1, True))


@as_it_was
def mask_ablation(count=100, settings=FOREGROUND):
    """``coordinates-depth-search`` with masks from the most likely class (None) or from pixels whose background
    probability is below 1 - foreground, either alone or grown from the mask of the most likely class, on the
    validation split. This is where ``Network.foreground`` and ``Network.grown`` were chosen."""
    from . import methods
    from .evaluate import evaluate
    keep, out = (methods.Network.foreground, methods.Network.grown), []
    try:
        for foreground, grown in settings:
            methods.Network.foreground, methods.Network.grown = foreground, grown
            r = evaluate(methods.CoordinatesDepthSearch(), "clean", count, split="val")
            out.append({"foreground": foreground, "grown": grown, "ap": round(r["ap"], 3), "miou": round(r["miou"], 3),
                        "ar": round(r["ar"], 3), "add_10": round(r["add_10"], 3),
                        "by_visibility": {k: round(v["ar"], 3) for k, v in r["by_visibility"].items()},
                        "instances": {k: v["instances"] for k, v in r["by_visibility"].items()},
                        "bracket_ar": round(r["by_object"]["bracket"]["ar"], 3),
                        "median_ms": round(r["latency_ms"]["median"])})
            print(out[-1], flush=True)
    finally:
        methods.Network.foreground, methods.Network.grown = keep
    return out


FINISH = (("coordinates-depth-search", 0), ("coordinates-depth-search", 200), ("coordinates-depth-search", 400),
          ("coordinates-depth-search", 1000), ("colour-icp", 0), ("colour-icp", 200))


@without("HIDDEN_OFFSETS", "OTHER_PIECES")
def finish_ablation(count=100, settings=FINISH):
    """Both methods that use ``search``, with and without point-to-plane ICP on up to ``PLANE_FINISH`` observed
    points for its three finalists, on the validation split. This is where ``PLANE_FINISH`` was chosen."""
    from . import methods
    from .evaluate import evaluate
    keep, out = methods.PLANE_FINISH, []
    try:
        for name, points in settings:
            methods.PLANE_FINISH = points
            r = evaluate(METHODS[name](), "clean", count, split="val")
            out.append({"method": name, "plane_points": points, "ar": round(r["ar"], 3),
                        "add_10": round(r["add_10"], 3),
                        "by_object": {k: round(v["ar"], 3) for k, v in r["by_object"].items()},
                        "by_visibility": {k: round(v["ar"], 3) for k, v in r["by_visibility"].items()},
                        "median_ms": round(r["latency_ms"]["median"])})
            print(out[-1], flush=True)
    finally:
        methods.PLANE_FINISH = keep
    return out


OFFSETS = (("coordinates-depth-search", 0, 2.0), ("coordinates-depth-search", 4, 2.0),
           ("coordinates-depth-search", 8, 2.0), ("coordinates-depth-search", 16, 2.0),
           ("coordinates-depth-search", 8, 1.5), ("colour-icp", 0, 2.0), ("colour-icp", 8, 2.0))


@without("OTHER_PIECES")
def offset_ablation(count=500, settings=OFFSETS):
    """Both methods that use ``search``, with and without more start translations for parts that look mostly hidden
    (``HIDDEN_OFFSETS`` of them where the part would cover ``HIDDEN_RATIO`` times its mask), on all of the validation
    split, because only 78 of its parts are less than half visible. This is where both settings were chosen."""
    from . import methods
    from .evaluate import evaluate
    keep, out = (methods.HIDDEN_OFFSETS, methods.HIDDEN_RATIO), []
    try:
        for name, offsets, ratio in settings:
            methods.HIDDEN_OFFSETS, methods.HIDDEN_RATIO = offsets, ratio
            r = evaluate(METHODS[name](), "clean", count, split="val")
            out.append({"method": name, "offsets": offsets, "ratio": ratio, "ar": round(r["ar"], 3),
                        "add_10": round(r["add_10"], 3), "ap": round(r["ap"], 3),
                        "by_object": {k: round(v["ar"], 3) for k, v in r["by_object"].items()},
                        "by_visibility": {k: round(v["ar"], 3) for k, v in r["by_visibility"].items()},
                        "instances": {k: v["instances"] for k, v in r["by_visibility"].items()},
                        "median_ms": round(r["latency_ms"]["median"]), "p95_ms": round(r["latency_ms"]["p95"])})
            print(out[-1], flush=True)
    finally:
        methods.HIDDEN_OFFSETS, methods.HIDDEN_RATIO = keep
    return out


HIDDEN = .5                    # parts with a smaller visible share count as mostly hidden


def instance_rows(method, count, split="val", hidden=HIDDEN):
    """One row per true instance with its average recall, as in ``evaluate``; the misses of mostly hidden parts
    (ADD(-S) of 10 % or more) also get their cause."""
    rows = []
    for i in range(count):
        s = load(split, i)
        estimates, views = {e.object_id: e for e in method(s.rgb, s.depth)}, None
        for g in s.instances:
            mesh, e = objects()[g.object_id - 1], estimates.get(g.object_id)
            found = e is not None and e.rotation is not None
            est, gt = (e.rotation, e.translation) if found else None, (g.rotation, g.translation)
            row = {"scene": i, "object": mesh.name, "visible": round(g.visible, 3),
                   "iou": round(mask_iou(e.mask, s.labels == g.object_id), 3) if e else 0.0,
                   "ar": round(recalls(pose_errors(mesh, CAMERA, s.depth, est, gt) if found else MISSED)["ar"], 4)}
            if g.visible < hidden and (not found or pose_error(mesh, est, gt) >= .1):
                if views is None:
                    seed, big = scene_seed(split, i), scaled(CAMERA)
                    views = ((CAMERA, make_scene(seed, noise=False)), (big, make_scene(seed, big, noise=False)))
                row["cause"] = cause(mesh, g.object_id, e, s, views)
            rows.append(row)
    return rows


def paired_interval(a, b, keep, repeats=2000):
    """Mean difference of the average recall of two methods on the same instances, and its 95 % interval from
    resampling whole scenes."""
    pairs = [(x["scene"], x["ar"] - y["ar"]) for x, y in zip(a, b) if keep(x)]
    scenes = sorted({s for s, _ in pairs})
    total = np.array([sum(d for s, d in pairs if s == k) for k in scenes])
    count = np.array([sum(s == k for s, _ in pairs) for k in scenes])
    i = np.random.default_rng(0).integers(len(scenes), size=(repeats, len(scenes)))
    return float(total.sum() / count.sum()), np.percentile(total[i].sum(1) / count[i].sum(1), [2.5, 97.5]).tolist()


def mean_ar(rows):
    return round(float(np.mean([r["ar"] for r in rows])), 3) if rows else None


def hidden_summary(runs, hidden=HIDDEN):
    """Average recall by visibility and, for the mostly hidden parts, by object and by cause of the misses."""
    bands = {"10%-50%": lambda r: r["visible"] < hidden, "50%-90%": lambda r: hidden <= r["visible"] < .9,
             "90%-100%": lambda r: r["visible"] >= .9, "all": lambda r: True}
    out = {}
    for name, rows in runs.items():
        mine = [r for r in rows if r["visible"] < hidden]
        out[name] = {"ar": {k: mean_ar([r for r in rows if f(r)]) for k, f in bands.items()},
                     "instances": {k: sum(map(f, rows)) for k, f in bands.items()},
                     "hidden_by_object": {m.name: mean_ar([r for r in mine if r["object"] == m.name])
                                          for m in objects()},
                     "hidden_causes": {c: sum(r.get("cause") == c for r in mine) for c in CAUSES},
                     "hidden_mask_below_half": sum(r["iou"] < .5 for r in mine)}
    a, b = runs.values()
    for k, f in bands.items():
        d, ci = paired_interval(a, b, f)
        out.setdefault("difference", {})[k] = {"mean": round(d, 3), "interval": [round(x, 3) for x in ci]}
    return out


def piece_ablation(count=500, others=(2, 0), names=("coordinates-depth-search", "colour-icp")):
    """Both methods that search, trying only the largest piece of a mask or also up to ``others`` more where the first
    pose is rejected (``OTHER_PIECES``), on all of the validation split. This is where the setting was chosen. The
    difference (with minus without) is paired: the same instances, resampled by scene."""
    from . import methods
    keep, out = methods.OTHER_PIECES, {}
    try:
        for name in names:
            runs = {}
            for n in others:
                methods.OTHER_PIECES = n
                runs[f"{name}, {n} other pieces"] = instance_rows(METHODS[name](), count)
                print(name, n, mean_ar(runs[f"{name}, {n} other pieces"]), flush=True)
            out[name] = {"summary": hidden_summary(runs), "instances": runs}
    finally:
        methods.OTHER_PIECES = keep
    return out


def hidden_parts(count, split="val", names=("coordinates-depth-search", "colour-icp")):
    runs = {}
    for name in names:
        runs[name] = instance_rows(METHODS[name](), count, split)
        print(name, sum(r["visible"] < HIDDEN for r in runs[name]), "mostly hidden parts", flush=True)
    return {"split": split, "scenes": count, "summary": hidden_summary(runs), "instances": runs}


def network_masks(net, count, split="val", hidden=HIDDEN):
    """What a network alone makes of each part: the share of its pixels given to it, by the strict labels (most
    likely class) and by the looser ones the methods grow into (``Network.foreground``), and the IoU of the strict
    labels with the true labels over the pixels of the whole split, averaged over the objects."""
    from .methods import Network, object_labels
    rows, inter_union = [], np.zeros((len(objects()), 2))
    for i in range(count):
        s = load(split, i)
        p, _ = net(s.rgb)
        strict, loose = p.argmax(0), object_labels(p, Network.foreground)
        for k in range(1, len(objects()) + 1):
            inter_union[k - 1] += ((strict == k) & (s.labels == k)).sum(), ((strict == k) | (s.labels == k)).sum()
        for g in s.instances:
            truth = s.labels == g.object_id
            rows.append({"scene": i, "object": objects()[g.object_id - 1].name, "visible": round(g.visible, 3),
                         "strict": round(float((strict[truth] == g.object_id).mean()), 3),
                         "loose": round(float((loose[truth] == g.object_id).mean()), 3)})
    mine = [r for r in rows if r["visible"] < hidden]
    return {"miou": round(float(np.mean(inter_union[:, 0] / inter_union[:, 1])), 4),
            "hidden": len(mine),
            "hidden_mostly_background": {m.name: sum(r["loose"] < .5 for r in mine if r["object"] == m.name)
                                         for m in objects()},
            "hidden_pixels_found": {f: round(float(np.mean([r[f] for r in mine])), 3) for f in ("strict", "loose")},
            "instances": rows}


def training_ablation(weights, count=500, name="coordinates-depth-search"):
    """Networks trained differently, each in the method that checks its own pose, on all of the validation split.
    The first network is the reference of the paired differences (``training_pairs``)."""
    from .runtime import Torch
    if len(set(map(str, weights))) < len(weights):
        raise ValueError("each network once")
    masks, runs = {}, {}
    for path in weights:
        net = Torch(path)
        masks[str(path)] = network_masks(net, count)
        method = METHODS[name]()
        method.net = net
        runs[str(path)] = instance_rows(method, count)
        print(path, masks[str(path)]["hidden_mostly_background"], mean_ar(runs[str(path)]), flush=True)
    return {"split": "val", "scenes": count, "method": name, "masks": masks, "pairs": training_pairs(runs),
            "instances": runs}


def training_pairs(runs):
    """Each network against the first one; ``difference`` is that network minus the first, on the same instances."""
    (first, reference), *others = runs.items()
    return {f"{name} against {first}": hidden_summary({name: rows, first: reference}) for name, rows in others}


PLAIN = ("coordinates-pnp", "coordinates-depth", "coordinates-depth-icp")


def plain_methods(weights, count=500, names=PLAIN):
    """The methods that use the network without a search, with each network, on clean validation scenes: detection,
    mask IoU and pose scores as in ``evaluate``. The search checks its own poses; these show the network itself."""
    from functools import lru_cache

    from .evaluate import evaluate
    from .runtime import Torch
    if len(set(map(str, weights))) < len(weights):
        raise ValueError("each network once")
    scenes, out = lru_cache(maxsize=None)(load), {}
    for path in weights:
        net = Torch(path)
        for name in names:
            method = METHODS[name]()
            method.net = net
            r = evaluate(method, "clean", count, split="val", scenes=scenes)
            out.setdefault(Path(path).name, {})[name] = {k: round(r[k], 4) for k in ("ap", "miou", "ar", "add_10")}
            print(Path(path).name, name, round(r["ar"], 3), flush=True)
    return {"split": "val", "scenes": count, "networks": out}


def network_setting(path):
    """(hidden weight, training seed) from a network's file name: ``hidden_weight_4_seed_2.npz`` -> (4.0, 2). A name
    without a seed is seed 0, as the networks of the first training comparison were trained; other names -> None."""
    m = re.fullmatch(r"hidden_weight_([0-9.]+)(?:_seed_(\d+))?\.npz", Path(path).name)
    return (float(m[1]), int(m[2] or 0)) if m else None


def seed_comparison(files, reference=1.0, other=4.0, hidden=HIDDEN):
    """Two loss weights, each trained with several seeds, from the outputs of ``training`` jobs. For every seed the
    paired difference (other weight minus reference weight, same seed, same instances), and over all seeds together
    the mean of these differences with its interval from resampling whole scenes (the same scenes for every seed).
    ``adopt`` applies the rule written down before the runs (README): the pooled difference on mostly hidden parts is
    above zero with its whole interval, the other weight is ahead on them for most seeds, and the pooled difference
    on all parts is not negative."""
    rows, masks = {}, {}
    for f in files:
        data = json.loads(Path(f).read_text())
        for path, r in data["instances"].items():
            setting = network_setting(path)
            if setting is None:
                continue
            if setting in rows:
                raise ValueError(f"network {setting} is in more than one file")
            rows[setting], masks[setting] = r, data["masks"][path]
    seeds = sorted({s for w, s in rows if (reference, s) in rows and (other, s) in rows})
    if not seeds:
        raise ValueError("no seed with both weights")
    bands = {"hidden": lambda r: r["visible"] < hidden, "all": lambda r: True}
    per_seed, pooled = {}, {}
    for s in seeds:
        a, b = rows[other, s], rows[reference, s]
        if [(x["scene"], x["object"]) for x in a] != [(x["scene"], x["object"]) for x in b]:
            raise ValueError(f"seed {s}: the two networks were not run on the same instances")
        per_seed[s] = {"ar": {w: {k: mean_ar([r for r in rows[w, s] if f(r)]) for k, f in bands.items()}
                              for w in (reference, other)},
                       "mostly_background": {w: sum(masks[w, s]["hidden_mostly_background"].values())
                                             for w in (reference, other)},
                       "hidden_pixels_found": {w: masks[w, s]["hidden_pixels_found"]["strict"]
                                               for w in (reference, other)}}
        for k, f in bands.items():
            d, ci = paired_interval(a, b, f)
            per_seed[s].setdefault("difference", {})[k] = {"mean": round(d, 3), "interval": [round(x, 3) for x in ci]}
    everything, exact = ([rows[other, s] for s in seeds], [rows[reference, s] for s in seeds]), {}
    for k, f in bands.items():
        exact[k] = paired_interval(sum(everything[0], []), sum(everything[1], []), f)
        pooled[k] = {"mean": round(exact[k][0], 3), "interval": [round(x, 3) for x in exact[k][1]]}
    ahead = sum(paired_interval(rows[other, s], rows[reference, s], bands["hidden"])[0] > 0 for s in seeds)
    # the rule is applied to the unrounded values: a lower end of 0.0004 is above zero, though it is shown as 0.0
    adopt = exact["hidden"][1][0] > 0 and 2 * ahead > len(seeds) and exact["all"][0] >= 0
    return {"weights": [reference, other], "seeds": seeds, "per_seed": {str(s): v for s, v in per_seed.items()},
            "pooled": pooled, "other_ahead_on_hidden": ahead, "adopt": adopt,
            "instances": {f"weight {w:g}, seed {s}": rows[w, s] for s in seeds for w in (reference, other)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", nargs="?", default="causes",
                    choices=["causes", "ablation", "starts", "masks", "finish", "offsets", "pieces", "hidden",
                             "training", "seeds", "plain"])
    ap.add_argument("--method", default="coordinates-depth-search", choices=list(METHODS))
    ap.add_argument("--scenes", type=int, help="default: 100; for offsets and hidden, the whole split")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="hidden only; test is for reporting a choice already made, never for making one")
    ap.add_argument("--weights", nargs="+", help="training and plain: the networks to compare, the reference first")
    ap.add_argument("--runs", nargs="+", help="seeds only: outputs of training jobs")
    ap.add_argument("--out")
    a = ap.parse_args()
    from .dataset import SPLITS
    from .evaluate import RESULTS
    if a.job == "hidden":
        out = a.out or RESULTS / ("hidden.json" if a.split == "val" else f"hidden_{a.split}.json")
        data = hidden_parts(a.scenes or SPLITS[a.split][0], a.split)
        print(json.dumps(data["summary"], indent=1))
        with open(out, "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        return
    if a.job == "plain":
        with open(a.out or RESULTS / "plain_methods.json", "w") as f:
            json.dump(plain_methods(a.weights, a.scenes or SPLITS["val"][0]), f, indent=1)
            f.write("\n")
        return
    if a.job == "seeds":
        data = seed_comparison(a.runs)
        print(json.dumps({k: data[k] for k in ("pooled", "other_ahead_on_hidden", "adopt")}, indent=1))
        with open(a.out or RESULTS / "seed_ablation.json", "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        return
    if a.job == "training":
        data = training_ablation(a.weights, a.scenes or SPLITS["val"][0])
        with open(a.out or RESULTS / "training_ablation.json", "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
        return
    if a.job == "pieces":
        count = a.scenes or SPLITS["val"][0]
        with open(a.out or RESULTS / "piece_ablation.json", "w") as f:
            json.dump({"split": "val", "scenes": count, "runs": piece_ablation(count)}, f, indent=1)
            f.write("\n")
        return
    if a.job == "offsets":
        count = a.scenes or SPLITS["val"][0]
        with open(a.out or RESULTS / "offset_ablation.json", "w") as f:
            json.dump({"split": "val", "scenes": count, "runs": offset_ablation(count)}, f, indent=1)
            f.write("\n")
        return
    a.scenes = a.scenes or 100

    def write(name, data):
        with open(a.out or RESULTS / name, "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
    if a.job == "ablation":
        write("search_ablation.json", {"split": "val", "scenes": a.scenes, "runs": ablation(a.scenes)})
        return
    if a.job == "masks":
        write("mask_ablation.json", {"split": "val", "scenes": a.scenes, "runs": mask_ablation(a.scenes)})
        return
    if a.job == "finish":
        write("finish_ablation.json", {"split": "val", "scenes": a.scenes, "runs": finish_ablation(a.scenes)})
        return
    if a.job == "starts":
        write("start_ablation.json", {"split": "val", "scenes": a.scenes, "runs": start_ablation(a.scenes)})
        return
    from . import methods
    result = {"method": a.method, "split": "val", "scenes": a.scenes}
    cls, net = methods.CoordinatesDepthSearch, methods.Network
    keep = (methods.CENTRED_STARTS, cls.starts, cls.guided, net.foreground, net.grown, methods.PLANE_FINISH,
            methods.HIDDEN_OFFSETS, methods.OTHER_PIECES)
    # the search as it was first, with the visible centre as start translation, with network starts, with the grown
    # masks, with point-to-plane ICP for the finalists, and now also with more start translations for hidden parts
    for label, setting in (("before", (False, 40, 0, None, False, 0, 0)),
                           ("centred", (True, 160, 0, None, False, 0, 0)),
                           ("starts", (True, 160, cls.guided, None, False, 0, 0)), ("masks", (*keep[:5], 0, 0)),
                           ("finish", (*keep[:6], 0)), ("after", keep)):
        (methods.CENTRED_STARTS, cls.starts, cls.guided, net.foreground, net.grown, methods.PLANE_FINISH,
         methods.HIDDEN_OFFSETS) = setting
        rows = diagnose(METHODS[a.method](), a.scenes)
        result[label] = {"summary": summary(rows), "instances": rows}
        for name, s in result[label]["summary"].items():
            print(f"{label:7} {name:8} {s['misses']:3}/{s['instances']:3} missed  " +
                  "  ".join(f"{c} {n}" for c, n in s["causes"].items()), flush=True)
    (methods.CENTRED_STARTS, cls.starts, cls.guided, net.foreground, net.grown, methods.PLANE_FINISH,
     methods.HIDDEN_OFFSETS, methods.OTHER_PIECES) = keep
    write("diagnosis.json", result)


if __name__ == "__main__":
    main()
