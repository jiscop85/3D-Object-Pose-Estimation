"""Methods under test. A method takes a colour image and a depth image and returns a list of ``Estimate``.

To add one, write a class with ``__call__(rgb, depth)`` and register it:

    @register("my-method", inputs="RGB")
    class MyMethod: ...
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .core import render_depth
from .dataset import CAMERA, box_of, random_rotation
from .geometry import depth_agreement, icp, pnp, ransac_rigid
from .objects import objects

METHODS = {}
MIN_PIXELS = 20


@dataclass
class Estimate:
    object_id: int
    score: float
    mask: np.ndarray
    box: tuple
    rotation: np.ndarray = None              # None: detected, but no pose found
    translation: np.ndarray = None


def register(name, inputs):
    def add(cls):
        cls.name, cls.inputs = name, inputs
        METHODS[name] = cls
        return cls
    return add


def largest_part(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) if n > 1 else mask


class Network:
    """Shared by the learned methods: segmentation, detection and object coordinates from one forward pass."""
    runtime = "torch"                        # or "onnx"

    def __init__(self):
        from .runtime import RUNTIMES
        self.net = RUNTIMES[self.runtime]()

    def segments(self, rgb):
        p, coordinates = self.net(rgb)
        labels = p.argmax(0)
        for k, mesh in enumerate(objects(), 1):
            mask = largest_part(labels == k)
            if mask.sum() >= MIN_PIXELS:
                yield Estimate(k, float(p[k][mask].mean()), mask, box_of(mask)), mesh, coordinates[mask] * mesh.extent


@register("coordinates-pnp", inputs="RGB")
class CoordinatesPnP(Network):
    """The network's 2D-3D matches, solved with RANSAC PnP."""

    def __call__(self, rgb, depth):
        out = []
        for e, _, points in self.segments(rgb):
            y, x = np.nonzero(e.mask)
            pose = pnp(points, np.stack([x, y], 1), CAMERA)
            if pose:
                e.rotation, e.translation = pose[:2]
            out.append(e)
        return out


@register("coordinates-depth", inputs="RGB-D")
class CoordinatesDepth(Network):
    """The network's 3D-3D matches, solved with a rigid RANSAC fit."""
    refine = False

    def __call__(self, rgb, depth):
        out, cloud = [], CAMERA.backproject(depth)
        for e, mesh, points in self.segments(rgb):
            read = depth[e.mask] > 0
            observed = cloud[e.mask][read]
            pose = ransac_rigid(points[read], observed, np.random.default_rng(0))
            if pose:
                e.rotation, e.translation = pose[:2]
                if self.refine:
                    e.rotation, e.translation = refine(mesh, observed, e.rotation, e.translation)
            out.append(e)
        return out


@register("coordinates-depth-icp", inputs="RGB-D")
class CoordinatesDepthICP(CoordinatesDepth):
    """As above, then ICP against the object model."""
    refine = True


@register("coordinates-depth-search", inputs="RGB-D")
class CoordinatesDepthSearch(Network):
    """Checks its own result. The pose from the network is rendered and compared with the depth image; if they do not
    agree well enough, ICP is repeated from other rotations and the pose that explains the depth best is kept."""
    accept, starts = .75, 160

    def __init__(self):
        super().__init__()
        rng = np.random.default_rng(0)
        self.rotations = [random_rotation(rng) for _ in range(self.starts)]

    def __call__(self, rgb, depth):
        out, cloud = [], CAMERA.backproject(depth)
        for e, mesh, points in self.segments(rgb):
            read = depth[e.mask] > 0
            observed = cloud[e.mask][read]
            poses, first = [], ransac_rigid(points[read], observed, np.random.default_rng(0))
            if first:
                poses.append(refine(mesh, observed, *first[:2]))
            scores = [depth_agreement(mesh, CAMERA, depth, e.mask, *p) for p in poses]
            if read.sum() >= MIN_PIXELS and max(scores, default=0) < self.accept:
                near = np.linalg.norm(observed - np.median(observed, 0), axis=1) < mesh.diameter
                more = search(mesh, observed[near], depth, e.mask, self.rotations)
                poses.append(more[1:])
                scores.append(more[0])
            if poses:
                e.rotation, e.translation = poses[int(np.argmax(scores))]
            out.append(e)
        return out


def search(mesh, observed, depth, mask, rotations, finalists=3):
    """ICP from many start rotations on few points, then again for the best ones. Returns agreement, rotation,
    translation."""
    points = observed[::max(1, len(observed) // 120)]
    centre = np.median(points, 0)
    centre = centre * (1 + .2 * mesh.diameter / np.linalg.norm(centre))                    # the surface is in front
    tried = [icp(mesh, points, r, start_translation(mesh, r, centre, points) if CENTRED_STARTS else centre,
                 iterations=12) for r in rotations]
    tried.sort(key=lambda p: -depth_agreement(mesh, CAMERA, depth, mask, *p))
    finished = [icp(mesh, points, *p) for p in tried[:finalists]]
    return max(((depth_agreement(mesh, CAMERA, depth, mask, *p), *p) for p in finished), key=lambda z: z[0])


CENTRED_STARTS = True                      # False: the old start, kept for the comparison in ``diagnose ablation``


def start_translation(mesh, r, guess, observed):
    """Where to put the object for an ICP start with rotation r: so that the part of it the camera would see has its
    centre on the centre of the observed points. The origin of a part is not on its surface, and for a bent part like
    the bracket it is not even inside it, so placing the origin near the points starts ICP far from the truth."""
    d = render_depth(mesh, r, guess, CAMERA)
    if not (d > 0).any():
        return guess
    seen = (CAMERA.backproject(d)[d > 0] - guess) @ r                   # the visible surface, in the object frame
    return observed.mean(0) - r @ seen.mean(0)


def refine(mesh, observed, r, t, limit=400):
    """ICP on the points that can belong to the object at all."""
    near = np.linalg.norm(observed - np.median(observed, 0), axis=1) < mesh.diameter
    points = observed[near]
    return icp(mesh, points[::max(1, len(points) // limit)], r, t) if near.sum() >= 6 else (r, t)


@register("colour-icp", inputs="RGB-D")
class ColourICP:
    """No learning: segment by the known colour, then ICP from many start rotations; the best rendered depth wins."""
    starts = 160                           # the same search as above, so that both get the same budget

    def __init__(self):
        rng = np.random.default_rng(0)
        self.rotations = [random_rotation(rng) for _ in range(self.starts)]
        c = np.array([m.colour for m in objects()])
        self.chromaticity = c / c.sum(1, keepdims=True)

    def __call__(self, rgb, depth):
        x = cv2.GaussianBlur(rgb, (0, 0), 1.0).astype(float) + 1
        distance = np.linalg.norm((x / x.sum(-1, keepdims=True))[:, :, None] - self.chromaticity, axis=-1)
        labels = np.where((distance.min(-1) < .06) & (depth < .9), distance.argmin(-1) + 1, 0)
        out, cloud = [], CAMERA.backproject(depth)
        for k, mesh in enumerate(objects(), 1):
            mask = largest_part(cv2.morphologyEx((labels == k).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0)
            read = mask & (depth > 0)
            if read.sum() < MIN_PIXELS:
                continue
            score, r, t = search(mesh, cloud[read], depth, mask, self.rotations)
            out.append(Estimate(k, score, mask, box_of(mask), r, t))
        return out
