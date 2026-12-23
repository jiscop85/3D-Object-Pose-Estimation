"""Evaluation metrics.

Pose: ADD, ADD-S, and the three errors of the BOP challenge (VSD, MSSD, MSPD) with their recall thresholds.
Detection: COCO average precision. Segmentation: intersection over union.
Rotations are 3 x 3, translations in metres, ``sym`` is an array of rotations that leave the object unchanged.
"""
import numpy as np

from .core import nearest, render_depth

STEPS = np.arange(1, 11)
MSSD_THRESHOLDS = STEPS * 0.05                  # fraction of the object diameter
MSPD_THRESHOLDS = STEPS * 5.0                   # pixels, for an image 640 pixels wide
VSD_THRESHOLDS = STEPS * 0.05
VSD_TAUS = STEPS * 0.05                         # misalignment tolerance, fraction of the diameter
VSD_DELTA = 0.015                               # tolerance of the visibility test, metres


def transform(points, rotation, translation):
    return points @ np.asarray(rotation).T + translation


def add(points, r_est, t_est, r_gt, t_gt):
    """Average distance between corresponding model points."""
    return float(np.linalg.norm(transform(points, r_est, t_est) - transform(points, r_gt, t_gt), axis=1).mean())


def add_s(points, r_est, t_est, r_gt, t_gt):
    """Average distance from each true point to the closest estimated point, for symmetric objects."""
    return float(nearest(transform(points, r_gt, t_gt), transform(points, r_est, t_est))[0].mean())


def mssd(points, sym, r_est, t_est, r_gt, t_gt):
    """Largest surface distance, minimised over the symmetries."""
    gt = np.einsum("sij,nj->sni", np.asarray(r_gt) @ sym, points) + t_gt
    return float(np.linalg.norm(gt - transform(points, r_est, t_est), axis=-1).max(1).min())


def mspd(points, sym, camera, r_est, t_est, r_gt, t_gt):
    """Largest projected distance in pixels, minimised over the symmetries."""
    est = transform(points, r_est, t_est)
    if est[:, 2].min() <= 0:
        return float("inf")
    gt = np.einsum("sij,nj->sni", np.asarray(r_gt) @ sym, points) + t_gt
    return float(np.linalg.norm(camera.project(gt) - camera.project(est), axis=-1).max(1).min())


def vsd(mesh, camera, depth_scene, r_est, t_est, r_gt, t_gt, taus=VSD_TAUS, delta=VSD_DELTA):
    """Visible surface discrepancy, one value for each tolerance. Compares distances along the viewing rays."""
    ray = np.linalg.norm(camera.backproject(np.ones((camera.height, camera.width))), axis=-1)
    scene = depth_scene * ray
    est, gt = (render_depth(mesh, r, t, camera) * ray for r, t in ((r_est, t_est), (r_gt, t_gt)))
    # a surface counts as visible where it is not behind the scene, or where the sensor returned nothing
    vis_gt = (gt > 0) & ((scene == 0) | (gt - scene <= delta))
    vis_est = (est > 0) & ((scene == 0) | (est - scene <= delta) | (vis_gt & (est > 0)))
    both, either = vis_gt & vis_est, vis_gt | vis_est
    n = either.sum()
    if n == 0:
        return np.ones(len(taus))
    d = np.abs(gt[both] - est[both]) / mesh.diameter
    return np.array([((d >= tau).sum() + n - both.sum()) / n for tau in taus])


def pose_errors(mesh, camera, depth_scene, est, gt):
    """All pose errors of one estimate. ``est`` and ``gt`` are (rotation, translation)."""
    distance = add_s if mesh.symmetric else add
    return {"add": distance(mesh.points, *est, *gt) / mesh.diameter,
            "mssd": mssd(mesh.vertices, mesh.symmetries, *est, *gt) / mesh.diameter,
            "mspd": mspd(mesh.vertices, mesh.symmetries, camera, *est, *gt) * 640 / camera.width,
            "vsd": vsd(mesh, camera, depth_scene, *est, *gt)}


MISSED = {"add": np.inf, "mssd": np.inf, "mspd": np.inf, "vsd": np.ones(len(VSD_TAUS))}


def recalls(e):
    """Contribution of one object instance to the average recalls. ADD(-S) uses the usual 10 % of the diameter."""
    r = {"add_10": float(e["add"] < 0.1), "ar_mssd": float((e["mssd"] < MSSD_THRESHOLDS).mean()),
         "ar_mspd": float((e["mspd"] < MSPD_THRESHOLDS).mean()),
         "ar_vsd": float((np.asarray(e["vsd"])[:, None] < VSD_THRESHOLDS).mean())}
    return {**r, "ar": (r["ar_mssd"] + r["ar_mspd"] + r["ar_vsd"]) / 3}


def box_iou(a, b):
    """IoU of two boxes given as x, y, width, height."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def average_precision(detections, truths, thresholds=np.arange(0.5, 0.951, 0.05)):
    """COCO average precision of one class.

    detections: list of (image, score, box); truths: list of (image, box). Greedy matching in order of score, precision
    read off at 101 recall levels. Returns one value for each IoU threshold.
    """
    if not truths:
        return np.full(len(thresholds), np.nan)
    order = sorted(range(len(detections)), key=lambda i: -detections[i][1])
    by_image = {}
    for j, (image, b) in enumerate(truths):
        by_image.setdefault(image, []).append((j, b))
    out = []
    for threshold in thresholds:
        used, hit = set(), np.zeros(len(order))
        for k, i in enumerate(order):
            image, _, b = detections[i]
            best, best_j = threshold - 1e-10, None
            for j, g in by_image.get(image, []):
                iou = box_iou(b, g)
                if j not in used and iou >= best:
                    best, best_j = iou, j
            if best_j is not None:
                used.add(best_j)
                hit[k] = 1
        tp = np.cumsum(hit)
        recall, precision = tp / len(truths), tp / np.arange(1, len(order) + 1)
        precision = np.maximum.accumulate(precision[::-1])[::-1] if len(order) else precision
        i = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
        out.append(np.where(i < len(precision), np.append(precision, 0)[np.minimum(i, len(precision))], 0).mean())
    return np.array(out)


def mask_iou(prediction, truth):
    union = (prediction | truth).sum()
    return float((prediction & truth).sum() / union) if union else float("nan")
