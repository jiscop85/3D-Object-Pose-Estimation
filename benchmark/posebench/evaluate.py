"""Command line of the benchmark.

    python -m posebench.evaluate run            all methods, all conditions -> results/benchmark.json
    python -m posebench.evaluate check          a quick re-run, compared with the published numbers (used in CI)
    python -m posebench.evaluate manifest       checksums of the data splits -> results/manifest.json; refused when they
                                                do not match the latest entry of results/data_versions.json
"""
import argparse
import json
import platform
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .dataset import CAMERA, CONDITIONS, DATA_VERSION, SPLITS, checksum, degrade, degrade_depth, load
from .methods import METHODS, Network
from .metrics import MISSED, average_precision, mask_iou, pose_errors, recalls
from .objects import objects

RESULTS = Path(__file__).resolve().parents[1] / "results"
POSE = ("ar", "ar_vsd", "ar_mssd", "ar_mspd", "add_10")
CHECK_SCENES = 60
TOLERANCE = 0.02                          # accepted loss of any score in ``check``


def evaluate(method, condition, count, split="test", scenes=load):
    """Every true instance counts once; one that is not found scores zero."""
    detections, truths = ({k: [] for k in range(1, len(objects()) + 1)} for _ in range(2))
    rows, inter_union, seconds = [], {k: [0, 0] for k in detections}, []
    for i in range(count):
        s = scenes(split, i)
        rgb, depth = degrade(s.rgb, condition, seed=i), degrade_depth(s.depth, condition, seed=i)
        start = time.perf_counter()
        estimates = {e.object_id: e for e in method(rgb, depth)}
        seconds.append(time.perf_counter() - start)
        for k, e in estimates.items():
            detections[k].append((i, e.score, e.box))
        for k in detections:                                              # IoU over the pixels of the whole split
            truth = s.labels == k
            predicted = estimates[k].mask if k in estimates else np.zeros_like(truth)
            inter_union[k][0] += int((truth & predicted).sum())
            inter_union[k][1] += int((truth | predicted).sum())
        for g in s.instances:
            truths[g.object_id].append((i, g.box))
            e, mesh = estimates.get(g.object_id), objects()[g.object_id - 1]
            errors = MISSED if e is None or e.rotation is None else pose_errors(
                mesh, CAMERA, s.depth, (e.rotation, e.translation), (g.rotation, g.translation))
            rows.append({"scene": i, "object": mesh.name, "visible": g.visible,
                         "iou": mask_iou(e.mask, s.labels == g.object_id) if e else 0.0, **recalls(errors)})
    ap = np.array([average_precision(detections[k], truths[k]) for k in detections])
    out = {"instances": len(rows), "ap": float(np.nanmean(ap)), "ap50": float(np.nanmean(ap[:, 0])),
           "miou": float(np.mean([a / b for a, b in inter_union.values() if b])),
           **{m: float(np.mean([r[m] for r in rows])) for m in POSE},
           "latency_ms": {q: float(np.percentile(seconds, p) * 1e3) for q, p in (("median", 50), ("p95", 95))}}
    out["ar_interval"] = bootstrap(rows)
    out["by_object"] = {m.name: mean_of(rows, lambda r, n=m.name: r["object"] == n) for m in objects()}
    out["by_visibility"] = {f"{a:.0%}-{b:.0%}": mean_of(rows, lambda r, a=a, b=b: a <= r["visible"] < b + (b == 1))
                            for a, b in ((.1, .5), (.5, .9), (.9, 1.0))}
    return out


def mean_of(rows, keep):
    x = [r["ar"] for r in rows if keep(r)]
    return {"ar": float(np.mean(x)) if x else None, "instances": len(x)}


def bootstrap(rows, repeats=1000):
    """95 % interval of the average recall. Whole scenes are resampled, because objects in one scene are related."""
    scenes = sorted({r["scene"] for r in rows})
    total = np.array([sum(r["ar"] for r in rows if r["scene"] == s) for s in scenes])
    count = np.array([sum(r["scene"] == s for r in rows) for s in scenes])
    i = np.random.default_rng(0).integers(len(scenes), size=(repeats, len(scenes)))
    return np.percentile(total[i].sum(1) / count[i].sum(1), [2.5, 97.5]).tolist()


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 4) if isinstance(x, float) else x


def run(count, names, conditions):
    scenes = lru_cache(maxsize=None)(load)
    out = {"label": f"{processor()}, {Network.runtime}", "split": "test", "scenes": count, "processor": processor(),
           "python": platform.python_version(), "data_version": DATA_VERSION, "methods": {}}
    for name in names:
        method = METHODS[name]()
        method(scenes("test", 0).rgb, scenes("test", 0).depth)             # warm up, not timed
        out["methods"][name] = {"inputs": method.inputs, "conditions": {}}
        for c in conditions:
            r = evaluate(method, c, count, scenes=scenes)
            out["methods"][name]["conditions"][c] = r
            print(f"{name:22} {c:6} AP {r['ap']:.3f}  mIoU {r['miou']:.3f}  AR {r['ar']:.3f}  "
                  f"ADD {r['add_10']:.3f}  {r['latency_ms']['median']:.0f} ms", flush=True)
    return rounded(out)


def processor():
    try:
        return next(x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def version_problems(manifest, versions, version=DATA_VERSION):
    """Why the changelog of the data does not fit the checksums; empty if it does. Each version must change at least
    one split, and the latest one must be the version in the code and have the checksums of the manifest."""
    problems, entries = [], versions["versions"]
    if [v["version"] for v in entries] != list(range(1, len(entries) + 1)):
        problems.append("versions must count up from 1")
    problems += [f"version {v['version']} says nothing about what changed" for v in entries if not v.get("change")]
    problems += [f"version {b['version']} changes no split" for a, b in zip(entries, entries[1:])
                 if all(a["splits"].get(k, {}).get("sha256") == c["sha256"] for k, c in b["splits"].items())]
    if not entries or entries[-1]["version"] != version:
        return problems + [f"the code is at data version {version}, the changelog is not"]
    problems += [f"{k} differs from data version {version}: add a version to data_versions.json"
                 for k, c in manifest.items() if entries[-1]["splits"].get(k, {}).get("sha256") != c["sha256"]]
    return problems


def same_scenes(a, b, versions, split="test"):
    """Whether data versions a and b have the same scenes in ``split``: scores measured on either can be compared."""
    sha = {v["version"]: v["splits"].get(split, {}).get("sha256") for v in versions["versions"]}
    return a == b or (a in sha and b in sha and sha[a] is not None and sha[a] == sha[b])


def versions():
    return json.loads((RESULTS / "data_versions.json").read_text())


def compare(new, reference, tolerance=TOLERANCE, changelog=None):
    """Scores that fell by more than the tolerance. Latency is shown but never fails: it depends on the machine.
    Scores from another data version are compared only if the scenes of their split did not change in between."""
    a, b = reference.get("data_version"), new.get("data_version")
    if not same_scenes(a, b, changelog or versions(), reference.get("split", "test")):
        return [f"the published scores are from data version {a}, this run is on version {b}, and the "
                f"{reference.get('split', 'test')} scenes differ between them"]
    return [f"{name}/{condition}/{m}: {old[m]:.3f} -> {r[m]:.3f}"
            for name, method in new["methods"].items() for condition, r in method["conditions"].items()
            for old in [reference["methods"][name]["conditions"][condition]]
            for m in ("ap", "miou", *POSE) if r[m] < old[m] - tolerance]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["run", "check", "manifest"])
    ap.add_argument("--scenes", type=int, default=SPLITS["test"][0])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--runtime", choices=["torch", "onnx"], default="torch", help="what executes the network")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    Network.runtime = a.runtime

    def write(name, data):
        (a.out or RESULTS / name).write_text(json.dumps(data, indent=1) + "\n")
    if a.job == "manifest":
        manifest = {"test": checksum("test"), "val": checksum("val"), "train": checksum("train", 500)}
        problems = version_problems(manifest, versions())
        if problems:
            sys.exit("\n".join(["Manifest not written:", *problems]))
        write("manifest.json", manifest)
    elif a.job == "run":
        full = run(a.scenes, a.methods, a.conditions)
        write("benchmark.json", full)
        if a.out is None:
            write("reference.json", run(CHECK_SCENES, list(METHODS), ["clean"]))
    else:
        reference = json.loads((RESULTS / "reference.json").read_text())
        problems = compare(run(CHECK_SCENES, a.methods, ["clean"]), reference)
        print("\n".join(["Scores fell:", *problems]) if problems else "No score fell by more than 0.02.")
        sys.exit(bool(problems))


if __name__ == "__main__":
    main()
