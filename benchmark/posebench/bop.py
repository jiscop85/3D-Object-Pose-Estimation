"""Exchange with the BOP challenge: writes a split as a BOP dataset and estimates as a BOP result file.

    python -m posebench.bop export --split val --out bop/posebench
    python -m posebench.bop results --split val --method coordinates-depth-search --out results.csv

BOP uses millimetres; depth images are stored in tenths of a millimetre.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .dataset import CAMERA, SPLITS, load
from .methods import METHODS
from .objects import objects

SCENE, DEPTH_SCALE = 1, 0.1


def write_models(folder):
    folder.mkdir(parents=True, exist_ok=True)
    info = {}
    for k, m in enumerate(objects(), 1):
        v, low, size = m.vertices * 1e3, m.vertices.min(0) * 1e3, np.ptp(m.vertices, 0) * 1e3
        header = ["ply", "format ascii 1.0", f"element vertex {len(v)}", *(f"property float {a}" for a in "xyz"),
                  f"element face {len(m.faces)}", "property list uchar int vertex_indices", "end_header"]
        rows = [" ".join(f"{x:.6f}" for x in p) for p in v] + ["3 " + " ".join(map(str, f)) for f in m.faces]
        (folder / f"obj_{k:06d}.ply").write_text("\n".join(header + rows) + "\n")
        info[k] = {"diameter": m.diameter * 1e3, **{f"min_{a}": x for a, x in zip("xyz", low)},
                   **{f"size_{a}": x for a, x in zip("xyz", size)}}
        if m.symmetric:                       # every equivalent rotation, except the identity, as a 4 x 4 matrix
            info[k]["symmetries_discrete"] = [np.block([[s, np.zeros((3, 1))], [np.zeros((1, 3)), 1]]).ravel().tolist()
                                              for s in m.symmetries if not np.allclose(s, np.eye(3))]
    (folder / "models_info.json").write_text(json.dumps(info, indent=1))


def write_dataset(split, folder, count=None):
    write_models(folder / "models")
    scene = folder / split / f"{SCENE:06d}"
    for d in ("rgb", "depth", "mask_visib"):
        (scene / d).mkdir(parents=True, exist_ok=True)
    camera, truth, info = {}, {}, {}
    for i in range(count or SPLITS[split][0]):
        s = load(split, i)
        cv2.imwrite(str(scene / "rgb" / f"{i:06d}.png"), s.rgb[..., ::-1])
        cv2.imwrite(str(scene / "depth" / f"{i:06d}.png"), np.round(s.depth * 1e3 / DEPTH_SCALE).astype(np.uint16))
        camera[i] = {"cam_K": CAMERA.matrix.ravel().tolist(), "depth_scale": DEPTH_SCALE}
        truth[i], info[i] = [], []
        for j, k in enumerate(s.instances):
            mask = s.labels == k.object_id
            cv2.imwrite(str(scene / "mask_visib" / f"{i:06d}_{j:06d}.png"), mask.astype(np.uint8) * 255)
            truth[i].append({"cam_R_m2c": k.rotation.ravel().tolist(), "cam_t_m2c": (k.translation * 1e3).tolist(),
                             "obj_id": k.object_id})
            info[i].append({"bbox_visib": list(k.box), "px_count_visib": int(mask.sum()), "visib_fract": k.visible})
    for name, data in (("scene_camera", camera), ("scene_gt", truth), ("scene_gt_info", info)):
        (scene / f"{name}.json").write_text(json.dumps(data))


def write_results(method, split, path, count=None):
    lines = ["scene_id,im_id,obj_id,score,R,t,time"]
    for i in range(count or SPLITS[split][0]):
        s = load(split, i)
        start = time.perf_counter()
        found = method(s.rgb, s.depth)
        seconds = time.perf_counter() - start                 # BOP wants the time of the whole image in every row
        for e in found:
            if e.rotation is not None:
                r, t = (" ".join(f"{x:.9g}" for x in a) for a in (e.rotation.ravel(), e.translation * 1e3))
                lines.append(f"{SCENE},{i},{e.object_id},{e.score:.6f},{r},{t},{seconds:.6f}")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["export", "results"])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--method", choices=list(METHODS), default="coordinates-depth-search")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.job == "export":
        write_dataset(a.split, a.out)
    else:
        write_results(METHODS[a.method](), a.split, a.out)
