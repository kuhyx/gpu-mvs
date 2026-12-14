"""Fusion of per-view depth maps into one coloured point cloud on a voxel grid.

Views are added one at a time. Each voxel keeps running sums (position, normal, colour), a
point count and the number of views that contributed. Memory is bounded by the number of
occupied voxels, not by the number of pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gpu_mvs.views import View

OFFSET = 1 << 20  # keeps the packed voxel indices non-negative (21 bits per axis)


@dataclass(frozen=True)
class FusionOptions:
    voxel_scale: float = 2.0  # voxel edge = voxel_scale x one pixel's footprint at the median depth
    min_views: int = 2


def view_points(view: View, depth: np.ndarray, normal: np.ndarray, rgb: np.ndarray):
    """World-frame (xyz, normal, colour) of the valid pixels of one view."""
    ys, xs = np.nonzero(depth > 0)
    z = depth[ys, xs].astype(np.float64)
    fx, fy = view.k[0, 0], view.k[1, 1]
    cx, cy = view.k[0, 2], view.k[1, 2]
    cam = np.stack([(xs + 0.5 - cx) / fx * z, (ys + 0.5 - cy) / fy * z, z], axis=1)
    world = (cam - view.t) @ view.rot  # R^T (X_cam - t) for each row
    nrm = normal[ys, xs].astype(np.float64) @ view.rot
    return world, nrm, rgb[ys, xs].astype(np.float64)


def pixel_footprint(view: View, depth: np.ndarray) -> float:
    """World size of one pixel at the median valid depth (0 if the view has no depth)."""
    valid = depth[depth > 0]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid)) / float(0.5 * (view.k[0, 0] + view.k[1, 1]))


def pack_voxels(xyz: np.ndarray, voxel: float) -> np.ndarray:
    ijk = np.floor(xyz / voxel).astype(np.int64) + OFFSET
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


class VoxelAccumulator:
    """Sorted voxel keys with per-voxel sums; merged view by view."""

    def __init__(self, voxel: float) -> None:
        self.voxel = voxel
        self.keys = np.zeros(0, np.int64)
        self.sums = np.zeros((0, 9))  # x y z, nx ny nz, r g b
        self.points = np.zeros(0, np.int64)
        self.views = np.zeros(0, np.int64)
        self._seen: list[tuple[np.ndarray, np.ndarray]] = []  # (voxel keys, view index) per add

    def add(self, xyz: np.ndarray, normals: np.ndarray, colour: np.ndarray, view: int = 0) -> None:
        """Add the points of view number `view` (already in the world frame)."""
        if len(xyz) == 0:
            return
        keys = pack_voxels(xyz, self.voxel)
        uniq, inverse = np.unique(keys, return_inverse=True)
        self._seen.append((uniq, np.full(len(uniq), view, np.int64)))
        feats = np.hstack([xyz, normals, colour])
        sums = np.stack(
            [np.bincount(inverse, weights=feats[:, c], minlength=len(uniq)) for c in range(9)],
            axis=1,
        )
        self._merge(uniq, sums, np.bincount(inverse, minlength=len(uniq)))

    def _merge(self, keys: np.ndarray, sums: np.ndarray, counts: np.ndarray) -> None:
        if len(self.keys) == 0:
            self.keys, self.sums, self.points = keys, sums, counts
            self.views = np.ones(len(keys), np.int64)
            return
        pos = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        found = self.keys[pos] == keys
        self.sums[pos[found]] += sums[found]
        self.points[pos[found]] += counts[found]
        self.views[pos[found]] += 1
        new = ~found
        if not new.any():
            return
        all_keys = np.concatenate([self.keys, keys[new]])
        order = np.argsort(all_keys, kind="stable")
        self.keys = all_keys[order]
        self.sums = np.concatenate([self.sums, sums[new]])[order]
        self.points = np.concatenate([self.points, counts[new]])[order]
        self.views = np.concatenate([self.views, np.ones(int(new.sum()), np.int64)])[order]

    def result(self, min_views: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean position, unit normal and colour of every voxel seen by >= min_views views."""
        return self._fused(self.views >= min_views)

    def visibility(self, min_views: int) -> tuple[np.ndarray, np.ndarray]:
        """Views of each kept voxel (same order as result): (start offsets (N+1,), view indices)."""
        keep = self.views >= min_views
        if not self._seen:
            return np.zeros(1, np.int64), np.zeros(0, np.int64)
        keys = np.concatenate([k for k, _ in self._seen])
        views = np.concatenate([v for _, v in self._seen])
        order = np.lexsort((views, keys))  # by voxel, then by view
        keys, views = keys[order], views[order]
        voxel_of = np.searchsorted(self.keys, keys)  # every key is in self.keys
        mine = keep[voxel_of]
        counts = self.views[keep]
        return np.concatenate([[0], np.cumsum(counts)]), views[mine]

    def _fused(self, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sums = self.sums[keep]
        count = self.points[keep][:, None].astype(np.float64)
        xyz = sums[:, 0:3] / count
        normals = sums[:, 3:6] / np.maximum(
            np.linalg.norm(sums[:, 3:6], axis=1, keepdims=True), 1e-12
        )
        rgb = np.clip(np.round(sums[:, 6:9] / count), 0, 255).astype(np.uint8)
        return xyz.astype(np.float32), normals.astype(np.float32), rgb


def voxel_size(footprints: list[float], scale: float) -> float:
    """Voxel edge: scale x the median pixel footprint over views that have depth."""
    usable = [f for f in footprints if f > 0]
    if not usable:
        raise ValueError("no view has depth to fuse")
    return scale * float(np.median(usable))
