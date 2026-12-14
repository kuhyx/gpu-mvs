"""COLMAP sparse model data types (no file access, so readers can import them)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gpu_mvs.geometry import quat_to_rot


@dataclass
class Camera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def intrinsics(self) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy). Only undistorted pinhole cameras are supported."""
        if self.model == "PINHOLE":
            fx, fy, cx, cy = self.params[:4]
        elif self.model == "SIMPLE_PINHOLE":
            fx = fy = self.params[0]
            cx, cy = self.params[1:3]
        else:
            raise ValueError(
                f"camera {self.camera_id} is {self.model}: undistort the images first "
                "(COLMAP image_undistorter), gpu-mvs takes PINHOLE images"
            )
        return float(fx), float(fy), float(cx), float(cy)


@dataclass
class Image:
    image_id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray  # (N, 2) keypoints, continuous pixel coordinates
    point3d_ids: np.ndarray  # (N,) int64, -1 when the keypoint has no 3D point

    def rotation(self) -> np.ndarray:
        return quat_to_rot(self.qvec)


@dataclass
class Point:
    point3d_id: int
    xyz: np.ndarray
    rgb: np.ndarray


@dataclass
class Model:
    cameras: dict[int, Camera] = field(default_factory=dict)
    images: dict[int, Image] = field(default_factory=dict)
    points: dict[int, Point] = field(default_factory=dict)
