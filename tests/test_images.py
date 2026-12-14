import dataclasses

import numpy as np
import pytest

from gpu_mvs.images import cache_image, cache_path, load_rgb, to_gray
from gpu_mvs.views import make_views


def test_cache_image_resizes_and_is_reused(dataset, dataset_folder, tmp_path):
    view = make_views(dataset.model, max_size=160)[0]
    path = cache_image(view, dataset_folder / "images", tmp_path / "cache")
    assert path == cache_path(tmp_path / "cache", view)
    rgb = load_rgb(path)
    assert rgb.shape == (120, 160, 3) and rgb.dtype == np.uint8
    assert cache_image(view, dataset_folder / "images", tmp_path / "cache") == path


def test_cache_image_keeps_full_size_without_resizing(dataset, dataset_folder, tmp_path):
    view = make_views(dataset.model, None)[1]
    rgb = load_rgb(cache_image(view, dataset_folder / "images", tmp_path))
    assert rgb.shape == (240, 320, 3)


def test_cache_image_rejects_a_size_mismatch(dataset, dataset_folder, tmp_path):
    view = dataclasses.replace(make_views(dataset.model, None)[0], source_width=999)
    with pytest.raises(ValueError, match="camera says"):
        cache_image(view, dataset_folder / "images", tmp_path)


def test_to_gray_is_flat_luminance():
    white = np.full((2, 3, 3), 255, np.uint8)
    gray = to_gray(white)
    assert gray.shape == (6,) and gray.dtype == np.float32
    assert np.allclose(gray, 1.0)
    assert np.allclose(to_gray(np.zeros((1, 1, 3), np.uint8)), 0.0)
