"""Readers for COLMAP text model files (cameras.txt, images.txt, points3D.txt)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gpu_mvs.colmap_types import Camera, Image, Point


def _data_lines(path: Path) -> list[str]:
    """Lines without comments; blank lines are kept (an image may have no points)."""
    return [line for line in Path(path).read_text().splitlines() if not line.startswith("#")]


def read_cameras(path: Path) -> dict[int, Camera]:
    cameras = {}
    for line in _data_lines(path):
        if not line.strip():
            continue
        parts = line.split()
        cam_id = int(parts[0])
        cameras[cam_id] = Camera(
            camera_id=cam_id,
            model=parts[1],
            width=int(parts[2]),
            height=int(parts[3]),
            params=np.array([float(v) for v in parts[4:]]),
        )
    return cameras


def read_images(path: Path) -> dict[int, Image]:
    lines = _data_lines(path)
    images = {}
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        head = lines[i].split(maxsplit=9)
        values = [float(v) for v in head[1:8]]
        image_id = int(head[0])
        points = lines[i + 1].split() if i + 1 < len(lines) else []
        triples = np.array(points, dtype=float).reshape(-1, 3) if points else np.zeros((0, 3))
        images[image_id] = Image(
            image_id=image_id,
            qvec=np.array(values[:4]),
            tvec=np.array(values[4:7]),
            camera_id=int(head[8]),
            name=head[9].strip(),
            xys=triples[:, :2].reshape(-1, 2),
            point3d_ids=triples[:, 2].astype(np.int64),
        )
        i += 2
    return images


def read_points(path: Path) -> dict[int, Point]:
    points = {}
    for line in _data_lines(path):
        if not line.strip():
            continue
        parts = line.split()
        point_id = int(parts[0])
        points[point_id] = Point(
            point3d_id=point_id,
            xyz=np.array([float(v) for v in parts[1:4]]),
            rgb=np.array([int(v) for v in parts[4:7]], dtype=np.uint8),
        )
    return points
