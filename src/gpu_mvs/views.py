"""Views: registered images with intrinsics scaled to the working resolution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gpu_mvs.colmap_types import Model
from gpu_mvs.geometry import camera_centre, pinhole_matrix


@dataclass
class View:
    index: int
    image_id: int
    name: str
    source_width: int
    source_height: int
    width: int
    height: int
    k: np.ndarray  # 3x3 intrinsics at the working resolution
    rot: np.ndarray  # world -> camera
    t: np.ndarray
    centre: np.ndarray  # camera position in world coordinates

    @property
    def scale_xy(self) -> tuple[float, float]:
        return self.width / self.source_width, self.height / self.source_height


def working_size(width: int, height: int, max_size: int | None) -> tuple[int, int]:
    """Largest side becomes max_size (never upscaled)."""
    if max_size is None or max(width, height) <= max_size:
        return width, height
    s = max_size / max(width, height)
    return max(1, round(width * s)), max(1, round(height * s))


def make_views(model: Model, max_size: int | None = None) -> list[View]:
    """One View per registered image, sorted by image id."""
    views: list[View] = []
    for image_id in sorted(model.images):
        image = model.images[image_id]
        cam = model.cameras[image.camera_id]
        fx, fy, cx, cy = cam.intrinsics()
        width, height = working_size(cam.width, cam.height, max_size)
        sx, sy = width / cam.width, height / cam.height
        rot = image.rotation()
        t = np.asarray(image.tvec, float)
        views.append(
            View(
                index=len(views),
                image_id=image_id,
                name=image.name,
                source_width=cam.width,
                source_height=cam.height,
                width=width,
                height=height,
                k=pinhole_matrix(fx * sx, fy * sy, cx * sx, cy * sy),
                rot=rot,
                t=t,
                centre=camera_centre(rot, t),
            )
        )
    return views


def observed_points(view: View, model: Model) -> tuple[np.ndarray, np.ndarray]:
    """Sparse points seen by a view: (pixel xy at working resolution (N,2), xyz in camera (N,3))."""
    image = model.images[view.image_id]
    keep = [k for k, pid in enumerate(image.point3d_ids) if pid >= 0 and int(pid) in model.points]
    if not keep:
        return np.zeros((0, 2)), np.zeros((0, 3))
    keep_arr = np.array(keep)
    pids = image.point3d_ids[keep_arr]
    xyz = np.array([model.points[int(p)].xyz for p in pids]).reshape(-1, 3)
    cam_xyz = xyz @ view.rot.T + view.t
    sx, sy = view.scale_xy
    xy = image.xys[keep_arr] * np.array([sx, sy])
    return xy, cam_xyz
