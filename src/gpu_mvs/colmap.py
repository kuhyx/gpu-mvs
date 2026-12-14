"""COLMAP sparse model loading (text or binary files)."""

from __future__ import annotations

from pathlib import Path

from gpu_mvs import colmap_binary, colmap_text
from gpu_mvs.colmap_types import Model


def load_model(folder: Path) -> Model:
    """Load a sparse model folder holding either the .bin or the .txt files."""
    folder = Path(folder)
    if (folder / "cameras.bin").exists():
        reader = colmap_binary
        suffix = ".bin"
    elif (folder / "cameras.txt").exists():
        reader = colmap_text
        suffix = ".txt"
    else:
        raise FileNotFoundError(f"no cameras.bin or cameras.txt in {folder}")
    return Model(
        cameras=reader.read_cameras(folder / f"cameras{suffix}"),
        images=reader.read_images(folder / f"images{suffix}"),
        points=reader.read_points(folder / f"points3D{suffix}"),
    )
