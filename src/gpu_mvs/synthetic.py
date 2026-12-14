"""Synthetic scenes with exact geometry: a room of planar rectangles with random textures,
ray-cast renders with ground-truth depth, sparse points and a COLMAP model.

Used by the tests and by `gpu-mvs synth`. Nothing here is committed as data: it is generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from gpu_mvs.colmap_types import Camera, Image, Model, Point
from gpu_mvs.colmap_write import write_binary
from gpu_mvs.geometry import camera_centre, look_at, pinhole_matrix, rot_to_quat

TEX = 128  # texels per rectangle side


@dataclass
class Rect:
    """Rectangle origin + s*u + r*v, s and r in [0, 1]."""

    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    texture: np.ndarray  # (TEX, TEX, 3) uint8

    def point(self, s: np.ndarray, r: np.ndarray) -> np.ndarray:
        return self.origin + np.outer(s, self.u) + np.outer(r, self.v)

    def local(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = pts - self.origin
        return (rel @ self.u) / (self.u @ self.u), (rel @ self.v) / (self.v @ self.v)

    def colour(self, s: np.ndarray, r: np.ndarray) -> np.ndarray:
        rows, cols = self.texture.shape[:2]
        ix = np.floor(s * cols).astype(int) % cols
        iy = np.floor(r * rows).astype(int) % rows
        return self.texture[iy, ix]

    @property
    def area(self) -> float:
        return float(np.linalg.norm(np.cross(self.u, self.v)))

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.u, self.v)
        return n / np.linalg.norm(n)


@dataclass
class Room:
    rects: list[Rect]


def make_room(
    rng: np.random.Generator, size_x: float = 4.0, size_y: float = 3.0, height: float = 2.5
) -> Room:
    """Floor and four walls of a box room, z up, floor at z = 0."""
    x0, y0 = -size_x / 2, -size_y / 2
    spans = [
        (np.array([x0, y0, 0.0]), np.array([size_x, 0, 0.0]), np.array([0, size_y, 0.0])),
        (np.array([x0, y0, 0.0]), np.array([size_x, 0, 0.0]), np.array([0, 0, height])),
        (np.array([x0, -y0, 0.0]), np.array([size_x, 0, 0.0]), np.array([0, 0, height])),
        (np.array([x0, y0, 0.0]), np.array([0, size_y, 0.0]), np.array([0, 0, height])),
        (np.array([-x0, y0, 0.0]), np.array([0, size_y, 0.0]), np.array([0, 0, height])),
    ]
    rects = []
    for origin, u, v in spans:
        tex = rng.integers(0, 256, size=(TEX, TEX, 3), dtype=np.uint8)
        rects.append(Rect(origin, u, v, tex))
    return Room(rects)


def render(room: Room, k: np.ndarray, rot: np.ndarray, t: np.ndarray, w: int, h: int):
    """(rgb uint8 (h, w, 3), depth float32 (h, w)) by ray casting; depth 0 where nothing is hit."""
    ys, xs = np.mgrid[0:h, 0:w]
    ray = np.stack(
        [(xs + 0.5 - k[0, 2]) / k[0, 0], (ys + 0.5 - k[1, 2]) / k[1, 1], np.ones((h, w))], -1
    )
    dirs = ray.reshape(-1, 3) @ rot  # rot^T applied to each ray
    centre = camera_centre(rot, t)
    best = np.full(len(dirs), np.inf)
    colour = np.zeros((len(dirs), 3), np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        for rect in room.rects:
            n = rect.normal
            denom = dirs @ n
            tt = ((rect.origin - centre) @ n) / denom
            s, r = rect.local(centre + tt[:, None] * dirs)
            ok = (tt > 1e-6) & (tt < best) & (s >= 0) & (s <= 1) & (r >= 0) & (r <= 1)
            best[ok] = tt[ok]
            colour[ok] = rect.colour(s[ok], r[ok])
    depth = np.where(np.isfinite(best), best, 0.0).astype(np.float32)
    return colour.reshape(h, w, 3), depth.reshape(h, w)


def _sample_cameras(room, rng, n, w, h, k):
    """Camera poses inside the room looking at random wall points, with mostly wall in view."""
    poses = []
    walls = room.rects[1:]
    for _ in range(50 * n):
        if len(poses) == n:
            break
        centre = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-0.6, 0.6), rng.uniform(1.0, 1.6)])
        wall = walls[rng.integers(len(walls))]
        target = wall.point(rng.uniform(0.2, 0.8, 1), rng.uniform(0.2, 0.8, 1))[0]
        rot, t = look_at(centre, target, np.array([0.0, 0.0, 1.0]))
        _, depth = render(room, k, rot, t, w, h)
        if (depth > 0).mean() >= 0.6:
            poses.append((rot, t))
    if len(poses) < n:
        raise RuntimeError("could not place enough cameras in the synthetic room")
    return poses


@dataclass
class Dataset:
    room: Room
    model: Model
    rgb: dict[int, np.ndarray]  # image_id -> (h, w, 3) uint8
    depth: dict[int, np.ndarray]  # image_id -> ground-truth depth (h, w)


def make_dataset(
    n_views: int = 8, width: int = 320, height: int = 240, n_points: int = 1500, seed: int = 0
) -> Dataset:
    """A room seen from n_views cameras, with sparse points visible in at least two views."""
    rng = np.random.default_rng(seed)
    room = make_room(rng)
    fx = 0.866 * width
    k = pinhole_matrix(fx, fx, width / 2, height / 2)
    poses = _sample_cameras(room, rng, n_views, width, height, k)
    rgb, depth = {}, {}
    for i, (rot, t) in enumerate(poses, start=1):
        rgb[i], depth[i] = render(room, k, rot, t, width, height)
    ids = {i: (rot, t) for i, (rot, t) in enumerate(poses, start=1)}
    points, obs = _sparse_points(room, rng, n_points, ids, k, depth, width, height)
    model = _model(ids, k, width, height, points, obs, rng)
    return Dataset(room, model, rgb, depth)


def _sparse_points(room, rng, n_points, poses, k, depth, width, height):
    """Points on the room surfaces and their observations (visible = matches the GT depth)."""
    areas = np.array([rect.area for rect in room.rects])
    which = rng.choice(len(room.rects), size=n_points, p=areas / areas.sum())
    xyz = np.zeros((n_points, 3))
    for j, rect in enumerate(room.rects):
        sel = which == j
        xyz[sel] = rect.point(rng.uniform(0, 1, sel.sum()), rng.uniform(0, 1, sel.sum()))
    colours = np.zeros((n_points, 3), np.uint8)
    for j, rect in enumerate(room.rects):
        sel = which == j
        s, r = rect.local(xyz[sel])
        colours[sel] = rect.colour(s, r)
    seen: list[list[tuple[int, float, float]]] = [[] for _ in range(n_points)]
    for image_id, (rot, t) in poses.items():
        cam = xyz @ rot.T + t
        z = cam[:, 2]
        proj = cam @ k.T
        u, v = proj[:, 0] / np.where(z > 0, z, 1), proj[:, 1] / np.where(z > 0, z, 1)
        ix, iy = np.floor(u).astype(int), np.floor(v).astype(int)
        inside = (z > 0) & (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        for p in np.nonzero(inside)[0]:
            if abs(depth[image_id][iy[p], ix[p]] - z[p]) <= 0.02 * z[p]:
                seen[p].append((image_id, float(u[p]), float(v[p])))
    keep = [p for p in range(n_points) if len(seen[p]) >= 2]
    points = {new_id: Point(new_id, xyz[p], colours[p]) for new_id, p in enumerate(keep, start=1)}
    obs: dict[int, list[tuple[float, float, int]]] = {}
    for new_id, p in enumerate(keep, start=1):
        for image_id, u, v in seen[p]:
            obs.setdefault(image_id, []).append((u, v, new_id))
    return points, obs


def _model(poses, k, width, height, points, obs, rng) -> Model:
    model = Model(
        cameras={
            1: Camera(1, "PINHOLE", width, height, np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]]))
        }
    )
    for image_id, (rot, t) in poses.items():
        rows = obs.get(image_id, [])
        n_extra = 20  # keypoints without a 3D point, as in real COLMAP output
        extra = [(rng.uniform(0, width), rng.uniform(0, height), -1) for _ in range(n_extra)]
        rows = rows + extra
        xys = np.array([(u, v) for u, v, _ in rows], float).reshape(-1, 2)
        pids = np.array([pid for _, _, pid in rows], np.int64)
        model.images[image_id] = Image(
            image_id=image_id,
            qvec=rot_to_quat(rot),
            tvec=np.asarray(t, float),
            camera_id=1,
            name=f"view{image_id:03d}.png",
            xys=xys,
            point3d_ids=pids,
        )
    model.points = points
    return model


def write_dataset(ds: Dataset, folder: Path) -> None:
    """Write sparse/ (COLMAP binary), images/ (PNG) and gt/ (ground-truth depth .npy)."""
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "gt").mkdir(parents=True, exist_ok=True)
    write_binary(ds.model, folder / "sparse")
    for image_id, image in ds.model.images.items():
        PILImage.fromarray(ds.rgb[image_id]).save(folder / "images" / image.name)
        np.save(folder / "gt" / f"depth_{image_id:03d}.npy", ds.depth[image_id])
