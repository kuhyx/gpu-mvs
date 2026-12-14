"""Fusion of per-view depth maps into one coloured point cloud on a voxel grid.

Each view sums its points per voxel (position, normal, colour, point count). The grid merges
those per-view voxels once at the end; a voxel's number of rows is the number of views that saw
it. Memory is bounded by the per-view voxels (a few per pixel footprint), not by the pixels.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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


def _run_starts(sorted_keys: np.ndarray) -> np.ndarray:
    """First index of each run of equal keys."""
    if len(sorted_keys) == 0:
        return np.zeros(0, np.int64)
    return np.flatnonzero(np.concatenate([[True], sorted_keys[1:] != sorted_keys[:-1]]))


def voxel_sums(
    xyz: np.ndarray, normals: np.ndarray, colour: np.ndarray, voxel: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One view's points summed per voxel: (sorted keys, sums (x y z nx ny nz r g b), counts).

    One sort, then one reduceat over the sorted rows; this is the per-view work, and it releases
    the GIL, so views can run on several threads (pipeline.py does that).
    """
    keys = pack_voxels(xyz, voxel)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    starts = _run_starts(keys)
    if len(keys) == 0:
        return keys, np.zeros((0, 9), np.float32), np.zeros(0, np.int32)
    feats = np.hstack([xyz, normals, colour])[order]
    sums = np.add.reduceat(feats, starts, axis=0).astype(np.float32)
    counts = np.diff(np.append(starts, len(keys))).astype(np.int32)
    return keys[starts], sums, counts


MERGE_PARTS = 4  # key ranges merged side by side (threads)


def _merge_part(chunks: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Merge (view, keys, sums, counts) rows, ordered by view: (rows per voxel, sums, counts,
    view of each row sorted by voxel then view)."""
    keys = np.concatenate([np.zeros(0, np.int64), *(c[1] for c in chunks)])
    views = np.concatenate(
        [np.zeros(0, np.int64)] + [np.full(len(c[1]), c[0], np.int64) for c in chunks]
    )
    if len(keys) == 0:
        return np.zeros(0, np.int64), np.zeros((0, 9)), np.zeros(0, np.int64), views
    order = np.argsort(keys, kind="stable")  # by voxel, then by view
    starts = _run_starts(keys[order])
    sums = np.concatenate([c[2] for c in chunks])[order]
    counts = np.concatenate([c[3] for c in chunks]).astype(np.int64)[order]
    return (
        np.diff(np.append(starts, len(keys))),
        np.add.reduceat(sums, starts, axis=0, dtype=np.float64),
        np.add.reduceat(counts, starts),
        views[order],
    )


class VoxelAccumulator:
    """Per-view voxel sums, merged into one grid when the result is asked for.

    Each view adds its voxels (keys, sums, point counts). The merge sorts all of them once, so
    a voxel's rows lie together, ordered by view; one reduceat then sums each voxel, and the
    number of rows of a voxel is the number of views that saw it. Merging the grid again for
    each view, or in batches of views, re-sorted the growing grid and took over a minute.
    """

    def __init__(self, voxel: float) -> None:
        self.voxel = voxel
        self._chunks: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self._merged: tuple | None = None

    def add(self, xyz: np.ndarray, normals: np.ndarray, colour: np.ndarray, view: int = 0) -> None:
        """Add the points of view number `view` (already in the world frame)."""
        self.add_sums(view, *voxel_sums(xyz, normals, colour, self.voxel))

    def add_sums(self, view: int, keys: np.ndarray, sums: np.ndarray, counts: np.ndarray) -> None:
        """Add one view's voxel_sums."""
        self._chunks.append((view, keys, sums, counts))
        self._merged = None

    def _merge(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(voxel start rows (N+1,), sums (N, 9), point counts (N,), view of each row).

        The keys are cut into `MERGE_PARTS` ranges, each merged on its own thread; every view's
        keys are sorted, so a range is one slice of each view. Ranges in order keep keys sorted.
        """
        if self._merged is None:
            chunks = sorted(self._chunks, key=lambda c: c[0])  # stable: equal views keep order
            sample = np.concatenate([np.zeros(0, np.int64), *(c[1][::64] for c in chunks)])
            cuts = np.zeros(0, np.int64)
            if len(sample):
                inner = np.linspace(0, 1, MERGE_PARTS + 1)[1:-1]
                cuts = np.unique(np.quantile(sample, inner, method="lower"))
            slices = [
                np.concatenate([[0], np.searchsorted(c[1], cuts), [len(c[1])]]) for c in chunks
            ]
            parts = [
                [
                    (c[0], *(a[s[p] : s[p + 1]] for a in c[1:]))
                    for c, s in zip(chunks, slices, strict=True)
                ]
                for p in range(len(cuts) + 1)
            ]
            with ThreadPoolExecutor(MERGE_PARTS) as pool:
                merged = list(pool.map(_merge_part, parts))
            seen = np.concatenate([m[0] for m in merged])
            self._merged = (
                np.concatenate([[0], np.cumsum(seen)]),
                np.concatenate([m[1] for m in merged]),
                np.concatenate([m[2] for m in merged]),
                np.concatenate([m[3] for m in merged]),
            )
        return self._merged

    def result(self, min_views: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean position, unit normal and colour of every voxel seen by >= min_views views."""
        bounds, sums, counts, _ = self._merge()
        keep = np.diff(bounds) >= min_views
        return self._fused(sums[keep], counts[keep])

    def visibility(self, min_views: int) -> tuple[np.ndarray, np.ndarray]:
        """Views of each kept voxel (same order as result): (start offsets (N+1,), view indices)."""
        bounds, _, _, views = self._merge()
        seen = np.diff(bounds)
        keep = seen >= min_views
        rows = np.repeat(keep, seen)
        return np.concatenate([[0], np.cumsum(seen[keep])]), views[rows]

    @staticmethod
    def _fused(sums: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        count = counts[:, None].astype(np.float64)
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
