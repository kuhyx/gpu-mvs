"""Camera geometry in COLMAP conventions.

World-to-camera: X_cam = R @ X_world + t. Camera axes: x right, y down, z forward.
Pixel (x, y) has its centre at continuous coordinates (x + 0.5, y + 0.5).
"""

from __future__ import annotations

import numpy as np


def quat_to_rot(qvec: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in qvec)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rot_to_quat(rot: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix to a COLMAP quaternion (w, x, y, z) with w >= 0."""
    m = np.asarray(rot, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        )
    return q if q[0] >= 0 else -q


def pinhole_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Intrinsic matrix K (continuous pixel coordinates, COLMAP convention)."""
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def camera_centre(rot: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Position of the camera in world coordinates."""
    return -rot.T @ t


def look_at(
    centre: np.ndarray, target: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera (R, t) for a camera at `centre` looking at `target`.

    `up` is the world direction that should point down in the image's y axis
    reversed, i.e. the image top is towards `up`.
    """
    z = np.asarray(target, float) - np.asarray(centre, float)
    z /= np.linalg.norm(z)
    up_perp = up - np.dot(up, z) * z
    y = -up_perp / np.linalg.norm(up_perp)
    x = np.cross(y, z)
    rot = np.stack([x, y, z])
    return rot, -rot @ np.asarray(centre, float)
