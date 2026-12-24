"""Turns result files into the README tables, the figures and the dashboard: ``python -m posebench.report``."""
import json
import re
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from .dataset import CAMERA, CONDITIONS, degrade, load
from .methods import METHODS
from .metrics import pose_errors, recalls
from .objects import objects

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
INK, SOFT, GRID = "#1f2328", "#59636e", "#d8dee4"
COLOURS = dict(zip(("colour-icp", "coordinates-pnp", "coordinates-depth", "coordinates-depth-icp",
                    "coordinates-depth-search"),
                   ("#eb6834", "#1baf7a", "#4a3aa7", "#2a78d6", "#b3261e")))
OUTLINES = ((255, 160, 60), (240, 240, 240), (90, 170, 255), (110, 230, 130))


def table(result, condition="clean"):
    rows = ["| Method | Input | Detection AP | Mask IoU | Pose AR (95 % interval) | ADD(-S) < 10 % | Median time |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    ranked = sorted(result["methods"].items(), key=lambda z: -z[1]["conditions"][condition]["ar"])
    for name, m in ranked:
        r = m["conditions"][condition]
        low, high = r["ar_interval"]
        rows.append(f"| `{name}` | {m['inputs']} | {r['ap']:.3f} | {r['miou']:.3f} "
                    f"| {r['ar']:.3f} ({low:.3f}–{high:.3f}) | {r['add_10']:.1%} "
                    f"| {r['latency_ms']['median']:.0f} ms |")
    return "\n".join(rows)


def breakdown(result, key, condition="clean"):
    methods = result["methods"]
    first = next(iter(methods.values()))["conditions"][condition][key]
    rows = ["| | " + " | ".join(f"`{n}`" for n in methods) + " | Instances |",
            "| --- |" + " --- |" * (len(methods) + 1)]
    for group, g in first.items():
        values = [m["conditions"][condition][key][group]["ar"] for m in methods.values()]
        rows.append(f"| {group} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in values)
                    + f" | {g['instances']} |")
    return "\n".join(rows)


def insert(text, marker, block):
    pattern = rf"(<!-- {marker} -->\n).*?(<!-- /{marker} -->)"
    new, n = re.subn(pattern, lambda k: k[1] + block + "\n" + k[2], text, flags=re.S)
    if n != 1:
        raise ValueError(f"marker {marker} not found once")
    return new


def conditions_figure(result):
    """Average recall of every method under every condition, with bootstrap intervals."""
    fig, ax = plt.subplots(figsize=(9, 3.9), dpi=200)
    names = list(result["methods"])
    for j, name in enumerate(names):
        r = [result["methods"][name]["conditions"][c] for c in CONDITIONS]
        x, y = np.arange(len(CONDITIONS)) + (j - (len(names) - 1) / 2) * .15, np.array([q["ar"] for q in r])
        interval = np.array([q["ar_interval"] for q in r]).T
        ax.errorbar(x, y, np.abs(interval - y), fmt="o", ms=6, lw=3, capsize=5, color=COLOURS[name], label=name)
    ax.set_xticks(range(len(CONDITIONS)), CONDITIONS, color=INK, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_ylabel("pose average recall", color=SOFT, fontsize=11)
    ax.tick_params(length=0, colors=SOFT)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.24), fontsize=10, labelcolor=INK,
              handletextpad=.2, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "conditions.png", facecolor="white")
    plt.close(fig)


def outline(picture, mesh, r, t, colour, scale):
    """Draws the silhouette and the visible sharp edges of an object in the given pose."""
    from .core import ZBuffer
    from .objects import Camera
    c = CAMERA
    big = Camera(c.fx * scale, c.fy * scale, (c.cx + .5) * scale - .5, (c.cy + .5) * scale - .5, c.width * scale,
                 c.height * scale)
    z = ZBuffer(big).draw(mesh.vertices, mesh.faces, r, t)
    n = np.zeros((*z.face_id.shape, 3), np.float32)
    seen = z.face_id >= 0
    n[seen] = mesh.normals()[z.face_id[seen]]
    edges = sum(np.abs(np.diff(n, axis=a, append=0)).max(-1) > .45 for a in (0, 1)) > 0
    picture[cv2.dilate(edges.astype(np.uint8), np.ones((2, 2))) > 0] = colour


def examples_figure(method_name, scenes=(0, 6, 10, 16), scale=4):
    """Two rows: the input, and the estimated poses drawn on it. The scenes are fixed, not picked by result."""
    method, rows, scores = METHODS[method_name](), [[], []], []
    for i in scenes:
        s = load("test", i)
        picture = np.repeat(np.repeat(degrade(s.rgb, "clean"), scale, 0), scale, 1)
        drawn = (picture * .55).astype(np.uint8)
        truth = {k.object_id: k for k in s.instances}
        for e in method(s.rgb, s.depth):
            if e.rotation is None:
                continue
            mesh = objects()[e.object_id - 1]
            outline(drawn, mesh, e.rotation, e.translation, OUTLINES[e.object_id - 1], scale)
            if g := truth.get(e.object_id):
                scores.append(recalls(pose_errors(mesh, CAMERA, s.depth, (e.rotation, e.translation),
                                                  (g.rotation, g.translation)))["ar"])
        rows[0].append(picture)
        rows[1].append(drawn)
    gap = 8
    strips = [np.concatenate([cv2.copyMakeBorder(p, 0, gap, 0, gap, cv2.BORDER_CONSTANT, value=(255,) * 3) for p in r],
                             1) for r in rows]
    image = np.concatenate(strips)[:-gap, :-gap]
    cv2.imwrite(str(FIGURES / "examples.jpg"), cv2.resize(image, None, fx=.7, fy=.7, interpolation=cv2.INTER_AREA)
                [..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"examples: mean AR {np.mean(scores):.3f} over {len(scores)} objects")


def dashboard(results):
    page = (ROOT / "posebench" / "dashboard.html").read_text()
    data = json.dumps(results, separators=(",", ":")).replace("</", "<\\/")
    (RESULTS / "dashboard.html").write_text(page.replace("/*DATA*/null", data).replace("/*COLOURS*/null",
                                                                                      json.dumps(COLOURS)))


def main():
    result = json.loads((RESULTS / "benchmark.json").read_text())
    FIGURES.mkdir(exist_ok=True)
    conditions_figure(result)
    examples_figure(max(result["methods"], key=lambda n: result["methods"][n]["conditions"]["clean"]["ar"]))
    others = [json.loads(p.read_text()) for p in sorted((RESULTS / "machines").glob("*.json"))]
    dashboard([result, *others])
    readme = ROOT / "README.md"
    text = readme.read_text()
    for marker, block in (("leaderboard", table(result)), ("objects", breakdown(result, "by_object")),
                          ("visibility", breakdown(result, "by_visibility"))):
        text = insert(text, marker, block)
    readme.write_text(text)


if __name__ == "__main__":
    main()
