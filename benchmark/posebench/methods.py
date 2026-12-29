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
from .geometry import depth_agreement, icp, plane_icp, pnp, ransac_rigid, rigid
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
    foreground = .2                          # None: the most likely class of each pixel; see ``object_labels``
    grown = True                             # the looser pixels only where they touch the strict mask

    def __init__(self):
        from .runtime import RUNTIMES
        self.net = RUNTIMES[self.runtime]()

    def segments(self, rgb):
        p, coordinates = self.net(rgb)
        strict = p.argmax(0)
        labels = object_labels(p, self.foreground)
        for k, mesh in enumerate(objects(), 1):
            mask = grow(largest_part(strict == k), labels == k) if self.grown else largest_part(labels == k)
            if mask.sum() >= MIN_PIXELS:
                yield Estimate(k, float(p[k][mask].mean()), mask, box_of(mask)), mesh, coordinates[mask] * mesh.extent


def object_labels(p, foreground=None):
    """Class of each pixel from the class probabilities (background first). With ``foreground`` a pixel belongs to its
    most likely object as soon as the background has a probability below 1 - foreground. The network is least sure
    on parts that are mostly hidden, and with the most likely class it calls much of them background."""
    if foreground is None:
        return p.argmax(0)
    return np.where(p[0] < 1 - foreground, 1 + p[1:].argmax(0), 0)


def grow(seed, loose):
    """The seed together with every connected part of ``loose`` that touches it, as in hysteresis thresholding: the
    looser pixels can extend a mask but cannot start one somewhere else."""
    n, parts = cv2.connectedComponents(loose.astype(np.uint8), connectivity=8)
    touching = np.unique(parts[seed & loose])
    return seed | np.isin(parts, touching[touching > 0])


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
    guided = 10                            # rotations taken from the network (see ``guesses``); the rest are random
    turned = False                         # also each of them turned by half a turn: nearer starts, but no better AR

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
                starts = guesses(points[read], observed, np.random.default_rng(0), self.guided, self.turned)
                more = search(mesh, observed[near], depth, e.mask, starts + self.rotations[:self.starts - len(starts)])
                poses.append(more[1:])
                scores.append(more[0])
            if poses:
                e.rotation, e.translation = poses[int(np.argmax(scores))]
            out.append(e)
        return out


HALF_TURNS = [np.diag(v) for v in ([1.0, 1, 1], [1.0, -1, -1], [-1.0, 1, -1], [-1.0, -1, 1])]


def angle(a, b):
    """Angle between two rotations, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def guesses(points, observed, rng, count, turned=False, samples=200, tolerance=.02, apart=30):
    """Start rotations from the network's own matches, for when its single best pose was rejected. Each RANSAC sample
    of four matches gives a rotation; those that explain most matches within 2 cm (about the median error of the
    network's coordinates on a missed bracket) are kept, at least ``apart`` degrees from each other. With ``turned``
    each is also tried turned by half a turn about the three object axes, for where the network swaps the ends of a
    part; that brings starts nearer the truth but did not raise the score on the validation split. Returns up to count
    (4 * count if turned) rotations, the best first."""
    if count == 0 or len(points) < 6:
        return []
    tried = []
    for _ in range(samples):
        i = rng.choice(len(points), 4, replace=False)
        r, t = rigid(points[i], observed[i])
        tried.append(((np.linalg.norm(points @ r.T + t - observed, axis=1) < tolerance).sum(), r))
    kept = []
    for _, r in sorted(tried, key=lambda z: -z[0]):
        if all(angle(r, q) > apart for q in kept):
            kept.append(r)
        if len(kept) == count:
            break
    return [r @ h for r in kept for h in (HALF_TURNS if turned else HALF_TURNS[:1])]


def search(mesh, observed, depth, mask, rotations, finalists=3):
    """ICP from many start rotations on few points, then again for the best ones. Returns agreement, rotation,
    translation."""
    points = observed[::max(1, len(observed) // 120)]
    centre = np.median(points, 0)
    centre = centre * (1 + .2 * mesh.diameter / np.linalg.norm(centre))                    # the surface is in front
    tried = [icp(mesh, points, r, t, iterations=12) for r in rotations
             for t in (start_translations(mesh, r, centre, points, mask) if CENTRED_STARTS else [centre])]
    tried.sort(key=lambda p: -depth_agreement(mesh, CAMERA, depth, mask, *p))
    finished = [icp(mesh, points, *p) for p in tried[:finalists]]
    if PLANE_FINISH:
        dense = observed[::max(1, len(observed) // PLANE_FINISH)]
        finished = [plane_icp(mesh, dense, *p) for p in finished]
    return max(((depth_agreement(mesh, CAMERA, depth, mask, *p), *p) for p in finished), key=lambda z: z[0])


CENTRED_STARTS = True                      # False: the old start, kept for the comparison in ``diagnose ablation``
PLANE_FINISH = 200                         # observed points for the point-to-plane ICP of the finalists; 0: none
HIDDEN_OFFSETS = 8                         # more start translations where the part looks mostly hidden; 0: none
HIDDEN_RATIO = 1.5                         # ... that is, where it would cover this many times the pixels of its mask


def start_translation(mesh, r, guess, observed):
    """Where to put the object for an ICP start with rotation r: so that the part of it the camera would see has its
    centre on the centre of the observed points. The origin of a part is not on its surface, and for a bent part like
    the bracket it is not even inside it, so placing the origin near the points starts ICP far from the truth."""
    return start_translations(mesh, r, guess, observed)[0]


def start_translations(mesh, r, guess, observed, mask=None, offsets=None, ratio=None):
    """``start_translation`` first. Where the whole visible side of the part would cover ``ratio`` times the pixels of
    its mask or more, the observed points are only a piece of it, and which piece the image does not say: the centre
    of the piece is then also put on ``offsets`` points of the visible side, spread as far apart as possible."""
    offsets = HIDDEN_OFFSETS if offsets is None else offsets
    ratio = HIDDEN_RATIO if ratio is None else ratio
    d = render_depth(mesh, r, guess, CAMERA)
    if not (d > 0).any():
        return [guess]
    seen = (CAMERA.backproject(d)[d > 0] - guess) @ r                   # the visible surface, in the object frame
    out = [observed.mean(0) - r @ seen.mean(0)]
    if offsets and mask is not None and (d > 0).sum() >= ratio * max(mask.sum(), 1):
        out += [observed.mean(0) - r @ q for q in spread(seen, offsets)]
    return out


def spread(points, count):
    """``count`` of the points, each as far as possible from those chosen before (farthest point sampling)."""
    chosen, distance = [0], np.linalg.norm(points - points[0], axis=1)
    for _ in range(min(count, len(points)) - 1):
        chosen.append(int(distance.argmax()))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return points[chosen]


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
