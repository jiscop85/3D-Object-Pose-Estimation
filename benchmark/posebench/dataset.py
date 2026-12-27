"""Synthetic RGB-D scenes with exact ground truth.

A split is defined by its name, size and seed only. Images are generated, not stored; ``results/manifest.json`` holds a
checksum of every split, so a changed renderer or a different platform cannot silently change the benchmark. A change
that is meant to alter the scenes gets a new ``DATA_VERSION`` and an entry in ``results/data_versions.json``. Scene i
of a split depends only on its seed and i, so a split that grows keeps its first scenes.
"""
import hashlib
from dataclasses import dataclass

import cv2
import numpy as np

from .core import ZBuffer, render_depth
from .objects import Camera, box, objects

SPLITS = {"train": (12000, 1), "val": (500, 2), "test": (300, 3)}      # val had 100 scenes up to data version 1
DATA_VERSION = 2                         # the latest entry of results/data_versions.json
MIN_VISIBLE = 0.1                        # instances seen less than this are not evaluated, as in the BOP challenge
CONDITIONS = ("clean", "noise", "blur", "dark", "depth-noise", "depth-holes")
CAMERA = Camera()


@dataclass
class Instance:
    object_id: int                       # 1-based index into objects()
    rotation: np.ndarray
    translation: np.ndarray
    visible: float
    box: tuple                           # visible part: x, y, width, height


@dataclass
class Scene:
    rgb: np.ndarray                      # uint8, H x W x 3
    depth: np.ndarray                    # metres, with sensor noise, 0 = no reading
    labels: np.ndarray                   # uint8, 0 = background
    coordinates: np.ndarray              # float32, position on the object in its own frame
    instances: list


def random_rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_of(mask):
    y, x = np.nonzero(mask)
    return (int(x.min()), int(y.min()), int(np.ptp(x)) + 1, int(np.ptp(y)) + 1)


def make_scene(seed, camera=CAMERA, noise=True):
    """``camera`` and ``noise`` only serve diagnosis: the same objects in the same poses, seen by another camera or by
    a perfect sensor. Placement always uses the benchmark camera, and the defaults give the benchmark scene."""
    rng, cam, meshes = np.random.default_rng(seed), camera, objects()
    shape = (cam.height, cam.width)

    def place(z_range=(.35, .75)):
        z, c = rng.uniform(*z_range), CAMERA
        x, y = rng.uniform(.12, .88) * (c.width - 1), rng.uniform(.12, .88) * (c.height - 1)
        return np.array([(x - c.cx) / c.fx * z, (y - c.cy) / c.fy * z, z])

    drawn, placed = [], []
    for object_id in rng.permutation(len(meshes))[:rng.integers(2, 5)] + 1:
        for _ in range(20):
            t = place()
            if all(np.linalg.norm(t - p) > .09 for p in placed):
                break
        placed.append(t)
        mesh = meshes[object_id - 1]
        drawn.append((int(object_id), mesh.vertices, mesh.faces, random_rotation(rng), t, np.array(mesh.colour)))
    for i in range(rng.integers(0, 3)):                                    # distractors of any colour
        v, f = box(rng.uniform(.02, .10, 3))
        drawn.append((100 + i, v, f, random_rotation(rng), place((.40, .85)), rng.uniform(.1, .9, 3)))

    buffer = ZBuffer(cam)
    for object_id, v, f, r, t, _ in drawn:
        buffer.draw(v, f, r, t, object_id)

    # background: a tilted plane with a smooth random pattern
    ray = cam.backproject(np.ones(shape))
    normal = np.array([rng.uniform(-.35, .35), rng.uniform(-.35, .35), 1.0])
    depth = rng.uniform(.95, 1.2) / (ray @ normal)
    pattern = cv2.resize(rng.uniform(-1, 1, (rng.integers(3, 9), rng.integers(3, 9), 3)), shape[::-1],
                         interpolation=cv2.INTER_CUBIC)
    colour = rng.uniform(.15, .85, 3) + .15 * pattern
    light = rng.normal(size=3) * [1, 1, .5] - [0, 0, 1.2]
    light /= np.linalg.norm(light)
    ambient = rng.uniform(.35, .6)

    labels, coordinates = np.zeros(shape, np.uint8), np.zeros((*shape, 3), np.float32)
    instances = []
    for object_id, v, f, r, t, c in drawn:
        mask = buffer.object_id == object_id
        a, b, d = (v[f[:, i]] for i in range(3))
        n = np.cross(b - a, d - a)
        shade = ambient + (1 - ambient) * np.clip(n / np.linalg.norm(n, axis=1, keepdims=True) @ r.T @ light, 0, None)
        c = np.clip(c * rng.uniform(.85, 1.15) + rng.uniform(-.05, .05, 3), 0, 1)
        colour[mask] = shade[buffer.face_id[mask]][:, None] * c
        depth[mask] = buffer.depth[mask]
        if object_id >= 100:
            continue
        alone = render_depth(meshes[object_id - 1], r, t, cam) > 0
        visible = mask.sum() / max(alone.sum(), 1)
        labels[mask] = object_id
        coordinates[mask] = ((ray[mask] * buffer.depth[mask][:, None]) - t) @ r
        if visible >= MIN_VISIBLE and mask.sum() >= 20:
            instances.append(Instance(object_id, r, t, float(visible), box_of(mask)))

    if not noise:
        return Scene((np.clip(colour, 0, 1) * 255 + .5).astype(np.uint8), depth.astype(np.float32), labels, coordinates,
                     instances)
    rgb = np.clip(colour * rng.uniform(.8, 1.15) + rng.normal(0, .015, (*shape, 3)), 0, 1)
    noisy = depth + rng.normal(size=shape) * (.0012 + .0019 * (depth - .4) ** 2)      # structured-light sensor model
    noisy[rng.random(shape) < .02] = 0
    return Scene((rgb * 255 + .5).astype(np.uint8), noisy.astype(np.float32), labels, coordinates, instances)


def scene_seed(split, index):
    n, seed = SPLITS[split]
    if not 0 <= index < n:
        raise IndexError(index)
    return [seed, index]


def load(split, index):
    return make_scene(scene_seed(split, index))


def degrade(rgb, condition, seed=0):
    """The same picture taken under worse conditions."""
    x = rgb.astype(np.float32)
    if condition == "noise":
        x = x + np.random.default_rng(seed).normal(0, 20, x.shape)
    elif condition == "blur":
        x = cv2.GaussianBlur(x, (0, 0), 1.5)
    elif condition == "dark":
        x = x * .4 + np.random.default_rng(seed).normal(0, 4, x.shape)
    elif condition not in CONDITIONS:
        raise ValueError(condition)
    return np.clip(x + .5, 0, 255).astype(np.uint8)


def degrade_depth(depth, condition, seed=0):
    """Depth sensor problems: five times the normal noise, or patches without any reading, as on shiny metal."""
    rng = np.random.default_rng([seed, 1])
    if condition == "depth-noise":
        return np.where(depth > 0, depth + rng.normal(0, .006, depth.shape), 0).astype(np.float32)
    if condition == "depth-holes":
        coarse = rng.random((depth.shape[0] // 8, depth.shape[1] // 8)) < .4
        return np.where(np.repeat(np.repeat(coarse, 8, 0), 8, 1), 0, depth).astype(np.float32)
    return depth


def checksum(split, count=None):
    """Checksum of labels and poses (rounded to 1e-6), and mean colour, of the first ``count`` scenes."""
    digest, mean = hashlib.sha256(), []
    for i in range(count or SPLITS[split][0]):
        s = load(split, i)
        digest.update(s.labels.tobytes())
        for k in s.instances:
            pose = np.round(np.concatenate([k.rotation.ravel(), k.translation]), 6) + 0.0
            digest.update(np.int64(k.object_id).tobytes() + pose.astype("<f8").tobytes())
        mean.append(s.rgb.mean())
    return {"scenes": len(mean), "sha256": digest.hexdigest(), "mean_rgb": round(float(np.mean(mean)), 3)}
