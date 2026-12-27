"""Why does a method miss an object? Each miss is put into one of five causes.

    python -m posebench.diagnose            coordinates-depth-search on the validation split -> results/diagnosis.json
    python -m posebench.diagnose ablation   start translation and number of start rotations
                                            -> results/search_ablation.json
    python -m posebench.diagnose starts     start rotations from the network instead of random ones
                                            -> results/start_ablation.json
    python -m posebench.diagnose masks      which pixels the network's masks take in -> results/mask_ablation.json
    python -m posebench.diagnose finish     point-to-plane ICP for the finalists of the search, for both methods that
                                            search -> results/finish_ablation.json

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
from collections import Counter
from dataclasses import replace
from functools import wraps

import numpy as np

from .dataset import CAMERA, load, make_scene, scene_seed
from .geometry import depth_agreement
from .methods import METHODS
from .metrics import add, add_s, mask_iou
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


def as_it_was(job):
    """The comparisons made before ``PLANE_FINISH`` existed run without it, so that their files can be reproduced."""
    @wraps(job)
    def run(*args, **kwargs):
        from . import methods
        keep, methods.PLANE_FINISH = methods.PLANE_FINISH, 0
        try:
            return job(*args, **kwargs)
        finally:
            methods.PLANE_FINISH = keep
    return run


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", nargs="?", choices=["causes", "ablation", "starts", "masks", "finish"], default="causes")
    ap.add_argument("--method", default="coordinates-depth-search", choices=list(METHODS))
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--out")
    a = ap.parse_args()
    from .evaluate import RESULTS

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
    keep = methods.CENTRED_STARTS, cls.starts, cls.guided, net.foreground, net.grown, methods.PLANE_FINISH
    # the search as it was first, with the visible centre as start translation, with network starts, with the grown
    # masks, and now also with point-to-plane ICP for the finalists
    for label, setting in (("before", (False, 40, 0, None, False, 0)), ("centred", (True, 160, 0, None, False, 0)),
                           ("starts", (True, 160, cls.guided, None, False, 0)), ("masks", (*keep[:5], 0)),
                           ("after", keep)):
        methods.CENTRED_STARTS, cls.starts, cls.guided, net.foreground, net.grown, methods.PLANE_FINISH = setting
        rows = diagnose(METHODS[a.method](), a.scenes)
        result[label] = {"summary": summary(rows), "instances": rows}
        for name, s in result[label]["summary"].items():
            print(f"{label:7} {name:8} {s['misses']:3}/{s['instances']:3} missed  " +
                  "  ".join(f"{c} {n}" for c, n in s["causes"].items()), flush=True)
    methods.CENTRED_STARTS, cls.starts, cls.guided, net.foreground, net.grown, methods.PLANE_FINISH = keep
    write("diagnosis.json", result)


if __name__ == "__main__":
    main()
