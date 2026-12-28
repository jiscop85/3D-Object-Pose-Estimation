"""Pose from correspondences: PnP for colour images, rigid alignment and ICP for depth."""
import cv2
import numpy as np

from .core import nearest, render_depth


def rigid(a, b):
    """Rotation and translation that best map points a onto b (Kabsch)."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return r, cb - r @ ca


def pnp(points, pixels, camera, seed=0):
    """RANSAC PnP with a final least-squares refinement. Returns rotation, translation, inlier fraction or None."""
    if len(points) < 6:
        return None
    p, q, k = points.astype(np.float64), pixels.astype(np.float64), camera.matrix
    cv2.setRNGSeed(seed)
    try:
        ok, rvec, t, inliers = cv2.solvePnPRansac(p, q, k, None, iterationsCount=150, reprojectionError=2.0,
                                                  flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < 6:
            return None
        i = inliers[:, 0]
        rvec, t = cv2.solvePnPRefineLM(p[i], q[i], k, None, rvec, t)
    except cv2.error:                                           # degenerate point sets
        return None
    if not np.isfinite(rvec).all() or t[2, 0] <= 0:
        return None
    return cv2.Rodrigues(rvec)[0], t[:, 0], len(i) / len(points)


def ransac_rigid(points, observed, rng, iterations=100, tolerance=.01):
    """Rigid alignment of matched 3D points that ignores wrong matches."""
    if len(points) < 6:
        return None
    best = None
    for _ in range(iterations):
        i = rng.choice(len(points), 4, replace=False)
        r, t = rigid(points[i], observed[i])
        good = np.linalg.norm(points @ r.T + t - observed, axis=1) < tolerance
        if best is None or good.sum() > best.sum():
            best = good
    if best.sum() < 6:
        return None
    return *rigid(points[best], observed[best]), float(best.mean())


def icp(mesh, observed, r, t, iterations=20, keep=.9):
    """Aligns the model surface to observed points; the worst matches are left out in every round."""
    for _ in range(iterations):
        d, i = nearest((observed - t) @ r, mesh.points)
        good = d <= np.quantile(d, keep)
        r, t = rigid(mesh.points[i[good]], observed[good])
    return r, t


def plane_icp(mesh, observed, r, t, iterations=20, keep=.9):
    """ICP that minimises the distance of each observed point to the tangent plane of its nearest model point (Chen
    and Medioni, 1991), on the denser samples of ``mesh.surface``. Point-to-point ICP slides slowly along flat faces
    and can stop several millimetres from the truth; this one converges in a few rounds once it is near."""
    points, normals = mesh.surface
    for _ in range(iterations):
        local = (observed - t) @ r                                  # observed points in the object frame
        d, i = nearest(local, points)
        good = d <= np.quantile(d, keep)
        p, q, n = local[good], points[i[good]], normals[i[good]]
        # small rotation w and shift u of the points so that (p + w x p + u - q) . n = 0, in the least-squares sense
        x = np.linalg.lstsq(np.hstack([np.cross(p, n), n]), -((p - q) * n).sum(1), rcond=None)[0]
        moved = cv2.Rodrigues(x[:3])[0]                             # local -> moved @ local + u
        r, t = r @ moved.T, t - r @ moved.T @ x[3:]
        if np.linalg.norm(x) < 1e-6:
            break
    return r, t


def depth_agreement(mesh, camera, depth, mask, r, t, tolerance=.006):
    """Share of pixels, in the mask or in the rendered object, where the depths agree. Hidden parts do not count."""
    d = render_depth(mesh, r, t, camera)
    seen = (d > 0) & (depth > 0) & (d < depth + tolerance)
    either = seen | (mask & (depth > 0))
    return float((seen & mask & (np.abs(d - depth) < tolerance)).sum() / max(either.sum(), 1))
