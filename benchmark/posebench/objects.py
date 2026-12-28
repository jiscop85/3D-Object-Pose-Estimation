"""Test objects: simple machine parts with exactly known geometry and symmetry. Units: metres."""
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

import numpy as np

CONTINUOUS_STEPS = 32          # a rotational symmetry is represented by this many rotations


@dataclass(frozen=True)
class Camera:
    fx: float = 200.0
    fy: float = 200.0
    cx: float = 79.5
    cy: float = 59.5
    width: int = 160
    height: int = 120

    @property
    def matrix(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def project(self, points):
        return points[..., :2] / points[..., 2:] * [self.fx, self.fy] + [self.cx, self.cy]

    def backproject(self, depth):
        y, x = np.mgrid[:self.height, :self.width]
        return np.stack([(x - self.cx) / self.fx * depth, (y - self.cy) / self.fy * depth, depth], -1)


@dataclass
class Mesh:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    colour: tuple
    symmetries: np.ndarray                       # rotations about the origin that leave the object unchanged
    points: np.ndarray = field(init=False)       # evenly spread surface samples, for ADD / ADD-S and ICP
    diameter: float = field(init=False)

    def __post_init__(self):
        self.points = sample_surface(self.vertices, self.faces, 1000)
        d = self.vertices[:, None] - self.vertices[None]
        self.diameter = float(np.sqrt((d ** 2).sum(-1)).max())

    @property
    def symmetric(self):
        return len(self.symmetries) > 1

    @property
    def extent(self):
        return np.abs(self.vertices).max(0)

    def normals(self):
        a, b, c = (self.vertices[self.faces[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        return n / np.linalg.norm(n, axis=1, keepdims=True)

    @cached_property
    def surface(self):
        """4000 surface samples and the normal of the face each lies on, for point-to-plane ICP. Kept apart from
        ``points``, which the metrics use."""
        points, face = sample_surface(self.vertices, self.faces, 4000, seed=1, with_faces=True)
        return points, self.normals()[face]


def sample_surface(vertices, faces, n, seed=0, with_faces=False):
    rng = np.random.default_rng(seed)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = rng.choice(len(faces), n, p=area / area.sum())
    u, v = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    points = (1 - u) * a[i] + u * (1 - v) * b[i] + u * v * c[i]
    return (points, i) if with_faces else points


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


FLIP_X = np.diag([1.0, -1.0, -1.0])


def box(size, centre=(0, 0, 0)):
    s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.asarray(size) / 2 + centre
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return s, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def lathe(profile, n=CONTINUOUS_STEPS):
    """Solid of revolution about z from (radius, z) points going up the outside, closed with flat ends."""
    a = 2 * np.pi * np.arange(n) / n
    rings = [np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1) for r, z in profile]
    v = np.concatenate(rings + [[[0, 0, profile[0][1]]], [[0, 0, profile[-1][1]]]])
    f, bottom, top = [], len(profile) * n, len(profile) * n + 1
    for i in range(n):
        j = (i + 1) % n
        for k in range(len(profile) - 1):
            p, q = k * n, (k + 1) * n
            f += [(p + i, p + j, q + j), (p + i, q + j, q + i)]
        last = (len(profile) - 1) * n
        f += [(bottom, j, i), (top, last + i, last + j)]
    return v, np.array(f)


def join(*parts):
    v, f, n = [], [], 0
    for pv, pf in parts:
        v.append(pv)
        f.append(pf + n)
        n += len(pv)
    return np.concatenate(v), np.concatenate(f)


def centred(v):
    return v - (v.max(0) + v.min(0)) / 2


@lru_cache(maxsize=1)
def objects():
    turn = np.array([rot_z(2 * np.pi * i / CONTINUOUS_STEPS) for i in range(CONTINUOUS_STEPS)])
    v, f = join(box((.10, .04, .015)), box((.015, .04, .06), (-.0425, 0, .0375)),
                box((.02, .012, .02), (.03, .01, .0175)))
    bracket = Mesh("bracket", centred(v), f, (.85, .45, .15), np.eye(3)[None])
    v, f = lathe([(.028, -.045), (.028, .045)])
    pin = Mesh("pin", v, f, (.70, .72, .75), np.concatenate([turn, turn @ FLIP_X]))
    v, f = box((.09, .06, .035))
    block = Mesh("block", v, f, (.20, .50, .80), np.array([np.eye(3), np.diag([-1.0, -1, 1]), np.diag([-1.0, 1, -1]),
                                                           np.diag([1.0, -1, -1])]))
    v, f = lathe([(.045, 0), (.045, .015), (.020, .015), (.020, .055)])
    flange = Mesh("flange", centred(v), f, (.30, .65, .35), turn)
    return (bracket, pin, block, flange)
