"""Image cache: each photo decoded once, resized to the working resolution (uint8 RGB .npy)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image as PILImage

from gpu_mvs.views import View


def cache_path(cache_dir: Path, view: View) -> Path:
    return Path(cache_dir) / f"{view.image_id:06d}.npy"


def cache_image(view: View, image_dir: Path, cache_dir: Path) -> Path:
    """Decode, resize (box filter, i.e. area average) and store one view. Returns the cache file."""
    out = cache_path(cache_dir, view)
    if out.exists():
        return out
    with PILImage.open(Path(image_dir) / view.name) as src:
        rgb = src.convert("RGB")
        if rgb.size != (view.source_width, view.source_height):
            raise ValueError(
                f"{view.name} is {rgb.size}, the camera says "
                f"{(view.source_width, view.source_height)}"
            )
        if rgb.size != (view.width, view.height):
            rgb = rgb.resize((view.width, view.height), PILImage.Resampling.BOX)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, np.asarray(rgb, dtype=np.uint8))
    return out


def load_rgb(path: Path) -> np.ndarray:
    return np.load(path)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Flat float32 luminance in [0, 1]."""
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return (lum / 255.0).astype(np.float32).ravel()
