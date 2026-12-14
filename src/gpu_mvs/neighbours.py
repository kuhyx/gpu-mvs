"""Neighbour views, depth ranges and depth seeds from the sparse model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from gpu_mvs.colmap_types import Model
from gpu_mvs.views import View, observed_points


@dataclass(frozen=True)
class Selection:
    min_shared: int = 12
    min_angle_deg: float = 2.0
    max_angle_deg: float = 60.0
    count: int = 5


def pair_scores(views: list[View], model: Model, sel: Selection) -> np.ndarray:
    """Symmetric (n, n) matrix: number of sparse points two views share at a usable angle."""
    n = len(views)
    scores = np.zeros((n, n))
    seen_in = defaultdict(list)
    for view in views:
        image = model.images[view.image_id]
        for pid in set(int(p) for p in image.point3d_ids if p >= 0 and int(p) in model.points):
            seen_in[pid].append(view.index)
    cos_lo = np.cos(np.radians(sel.max_angle_deg))
    cos_hi = np.cos(np.radians(sel.min_angle_deg))
    for pid, idx in seen_in.items():
        if len(idx) < 2:
            continue
        idx_arr = np.asarray(idx)
        xyz = model.points[pid].xyz
        dirs = np.array([views[i].centre for i in idx_arr]) - xyz
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        cos = dirs @ dirs.T
        ok = (cos >= cos_lo) & (cos <= cos_hi)
        a, b = np.triu_indices(len(idx_arr), 1)
        keep = ok[a, b]
        np.add.at(scores, (idx_arr[a[keep]], idx_arr[b[keep]]), 1)
    return scores + scores.T


def select_neighbours(views: list[View], model: Model, sel: Selection) -> list[list[int]]:
    """For each view, the best-scoring other views (up to sel.count), most shared points first."""
    scores = pair_scores(views, model, sel)
    result: list[list[int]] = []
    for i in range(len(views)):
        order = [j for j in np.argsort(-scores[i], kind="stable") if j != i and scores[i, j] > 0]
        strong = [j for j in order if scores[i, j] >= sel.min_shared]
        chosen = strong if strong else order
        result.append([int(j) for j in chosen[: sel.count]])
    return result


def depth_range(z: np.ndarray) -> tuple[float, float] | None:
    """Plausible depths from sparse depths (robust percentiles with margin). None if no points."""
    z = z[z > 0]
    if z.size == 0:
        return None
    if z.size < 4:
        return 0.8 * float(z.min()), 1.2 * float(z.max())
    return 0.8 * float(np.percentile(z, 1)), 1.2 * float(np.percentile(z, 99))


def seed_map(view: View, model: Model) -> np.ndarray:
    """Flat (H*W,) float32 depths at pixels that hold a sparse point (0 elsewhere)."""
    xy, cam_xyz = observed_points(view, model)
    seeds = np.zeros(view.width * view.height, np.float32)
    if len(xy) == 0:
        return seeds
    px = np.floor(xy).astype(int)  # continuous coordinate -> pixel index
    ok = (px[:, 0] >= 0) & (px[:, 0] < view.width) & (px[:, 1] >= 0) & (px[:, 1] < view.height)
    ok &= cam_xyz[:, 2] > 0
    flat = px[ok, 1] * view.width + px[ok, 0]
    seeds[flat] = cam_xyz[ok, 2]
    return seeds
