"""Binary little-endian PLY point clouds with positions, normals and colours."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

FIELDS = [
    ("x", "float", "<f4"),
    ("y", "float", "<f4"),
    ("z", "float", "<f4"),
    ("nx", "float", "<f4"),
    ("ny", "float", "<f4"),
    ("nz", "float", "<f4"),
    ("red", "uchar", "u1"),
    ("green", "uchar", "u1"),
    ("blue", "uchar", "u1"),
]
DTYPE = np.dtype([(name, dt) for name, _, dt in FIELDS])


def write_ply(path: Path, xyz: np.ndarray, normals: np.ndarray, rgb: np.ndarray) -> int:
    """Write points as binary PLY. Returns the number of vertices."""
    n = len(xyz)
    data = np.zeros(n, DTYPE)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["nx"], data["ny"], data["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property {kind} {name}" for name, kind, _ in FIELDS]
    header.append("end_header")
    with Path(path).open("wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(data.tobytes())
    return n


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xyz float32 (N, 3), normals float32 (N, 3), rgb uint8 (N, 3)) from a write_ply file."""
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    end = raw.index(marker) + len(marker)
    header = raw[:end].decode("ascii")
    if "binary_little_endian" not in header:
        raise ValueError("only binary little-endian PLY is supported")
    n = int(re.search(r"element vertex (\d+)", header).group(1))
    data = np.frombuffer(raw, DTYPE, count=n, offset=end)
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
    normals = np.stack([data["nx"], data["ny"], data["nz"]], axis=1).astype(np.float32)
    rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1)
    return xyz, normals, rgb
