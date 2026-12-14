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


MAX_LIST = 255  # a uchar list length


def _views_dtype(count: int) -> np.dtype:
    """One vertex with `count` views: the fixed fields, then OpenMVS's two list properties."""
    return np.dtype(
        [(name, dt) for name, _, dt in FIELDS]
        + [("n_idx", "u1"), ("idx", "<u4", (count,)), ("n_w", "u1"), ("w", "<f4", (count,))]
    )


def write_ply(
    path: Path,
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    views: tuple[np.ndarray, np.ndarray] | None = None,
) -> int:
    """Write points as binary PLY. Returns the number of vertices.

    `views` = (offsets (N+1,), view indices): the views that saw each point. They go into the
    `view_indices` / `view_weights` lists that OpenMVS ReconstructMesh reads. With views the
    points are written grouped by view count (PLY order carries no meaning).
    """
    n = len(xyz)
    data = np.zeros(n, DTYPE)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["nx"], data["ny"], data["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property {kind} {name}" for name, kind, _ in FIELDS]
    if views is not None:
        header += [
            "property list uchar uint view_indices",
            "property list uchar float view_weights",
        ]
    header.append("end_header")
    with Path(path).open("wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        if views is None:
            f.write(data.tobytes())
            return n
        offsets, indices = views
        counts = np.minimum(np.diff(offsets), MAX_LIST)
        for count in np.unique(counts):
            rows = np.nonzero(counts == count)[0]
            block = np.zeros(len(rows), _views_dtype(int(count)))
            for name, _, _ in FIELDS:
                block[name] = data[name][rows]
            block["n_idx"] = block["n_w"] = count
            take = offsets[rows][:, None] + np.arange(count)
            block["idx"] = indices[take].reshape(len(rows), int(count))
            block["w"] = 1.0
            f.write(block.tobytes())
    return n


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xyz float32 (N, 3), normals float32 (N, 3), rgb uint8 (N, 3)) from a write_ply file."""
    data, _ = _read(path)
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
    normals = np.stack([data["nx"], data["ny"], data["nz"]], axis=1).astype(np.float32)
    rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1)
    return xyz, normals, rgb


def read_ply_views(path: Path) -> list[list[int]]:
    """The view indices of each point of a write_ply file (empty lists if it has none)."""
    data, views = _read(path)
    return views if views is not None else [[] for _ in range(len(data))]


def _read(path: Path) -> tuple[np.ndarray, list[list[int]] | None]:
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    end = raw.index(marker) + len(marker)
    header = raw[:end].decode("ascii")
    if "binary_little_endian" not in header:
        raise ValueError("only binary little-endian PLY is supported")
    n = int(re.search(r"element vertex (\d+)", header).group(1))
    if "view_indices" not in header:
        return np.frombuffer(raw, DTYPE, count=n, offset=end), None
    data, views, pos = np.zeros(n, DTYPE), [], end
    for i in range(n):  # records differ in length; fine for test-sized files
        data[i] = np.frombuffer(raw, DTYPE, count=1, offset=pos)[0]
        count = raw[pos + DTYPE.itemsize]
        pos += _views_dtype(count).itemsize
        views.append(np.frombuffer(raw, "<u4", count, pos - 4 * count - 1 - 4 * count).tolist())
    return data, views
