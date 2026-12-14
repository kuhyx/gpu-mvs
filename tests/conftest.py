"""Shared fixtures: one GPU device and one small synthetic room (generated, never committed)."""

from __future__ import annotations

import pytest

from gpu_mvs.gpu import Gpu
from gpu_mvs.synthetic import make_dataset, write_dataset


@pytest.fixture(scope="session")
def gpu() -> Gpu:
    return Gpu()


@pytest.fixture(scope="session")
def dataset():
    return make_dataset(n_views=6, width=320, height=240, n_points=6000, seed=0)


@pytest.fixture(scope="session")
def dataset_folder(tmp_path_factory, dataset):
    folder = tmp_path_factory.mktemp("synthetic")
    write_dataset(dataset, folder)
    return folder
