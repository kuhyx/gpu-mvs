"""Readers for COLMAP binary model files (cameras.bin, images.bin, points3D.bin)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from gpu_mvs.colmap_types import Camera, Image, Point

# COLMAP camera model id -> (name, number of parameters)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def read_cameras(path: Path) -> dict[int, Camera]:
    data = Path(path).read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    pos = 8
    cameras = {}
    for _ in range(count):
        cam_id, model_id, width, height = struct.unpack_from("<iiQQ", data, pos)
        pos += 24
        name, n_params = CAMERA_MODELS[model_id]
        params = np.frombuffer(data, dtype="<f8", count=n_params, offset=pos).copy()
        pos += 8 * n_params
        cameras[cam_id] = Camera(cam_id, name, int(width), int(height), params)
    return cameras


def read_images(path: Path) -> dict[int, Image]:
    data = Path(path).read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    pos = 8
    images = {}
    for _ in range(count):
        (image_id,) = struct.unpack_from("<i", data, pos)
        qvec = np.frombuffer(data, dtype="<f8", count=4, offset=pos + 4).copy()
        tvec = np.frombuffer(data, dtype="<f8", count=3, offset=pos + 36).copy()
        (camera_id,) = struct.unpack_from("<i", data, pos + 60)
        pos += 64
        end = data.index(b"\x00", pos)
        name = data[pos:end].decode()
        pos = end + 1
        (n_points,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        block = np.frombuffer(
            data, dtype=np.dtype([("xy", "<f8", 2), ("pid", "<i8")]), count=n_points, offset=pos
        )
        pos += 24 * n_points
        images[image_id] = Image(
            image_id=image_id,
            qvec=qvec,
            tvec=tvec,
            camera_id=camera_id,
            name=name,
            xys=block["xy"].copy(),
            point3d_ids=block["pid"].copy(),
        )
    return images


def read_points(path: Path) -> dict[int, Point]:
    data = Path(path).read_bytes()
    (count,) = struct.unpack_from("<Q", data, 0)
    pos = 8
    points = {}
    for _ in range(count):
        (point_id,) = struct.unpack_from("<Q", data, pos)
        xyz = np.frombuffer(data, dtype="<f8", count=3, offset=pos + 8).copy()
        rgb = np.frombuffer(data, dtype=np.uint8, count=3, offset=pos + 32).copy()
        (track_len,) = struct.unpack_from("<Q", data, pos + 43)
        pos += 51 + 8 * track_len
        points[int(point_id)] = Point(int(point_id), xyz, rgb)
    return points
