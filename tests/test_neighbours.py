import numpy as np
import pytest

from gpu_mvs.colmap_types import Camera, Image, Model, Point
from gpu_mvs.neighbours import Selection, depth_range, pair_scores, seed_map, select_neighbours
from gpu_mvs.views import make_views, observed_points


def test_pair_scores_are_symmetric_and_select_neighbours(dataset):
    views = make_views(dataset.model)
    sel = Selection(min_shared=1)
    scores = pair_scores(views, dataset.model, sel)
    assert np.allclose(scores, scores.T)
    assert scores.max() > 0
    chosen = select_neighbours(views, dataset.model, Selection(min_shared=1, count=2))
    assert len(chosen) == len(views)
    for i, nbs in enumerate(chosen):
        assert i not in nbs and len(nbs) <= 2


def test_select_falls_back_when_no_pair_is_strong(dataset):
    views = make_views(dataset.model)
    chosen = select_neighbours(views, dataset.model, Selection(min_shared=10**6, count=3))
    assert any(chosen)  # the fallback keeps every pair that shares points


def test_point_seen_by_one_view_scores_nothing():
    model = Model()
    model.cameras[1] = Camera(1, "PINHOLE", 40, 30, np.array([20.0, 20.0, 20.0, 15.0]))
    xy = np.array([[10.0, 10.0]])
    for image_id, pids in [(1, [1]), (2, [])]:
        model.images[image_id] = Image(
            image_id,
            np.array([1.0, 0, 0, 0]),
            np.array([0.0, 0, 0.0]),
            1,
            f"{image_id}.png",
            xy if pids else np.zeros((0, 2)),
            np.array(pids, np.int64),
        )
    model.points[1] = Point(1, np.array([0.0, 0.0, 5.0]), np.zeros(3, np.uint8))
    views = make_views(model)
    assert pair_scores(views, model, Selection()).sum() == 0


@pytest.mark.parametrize(
    ("z", "expected"),
    [
        (np.array([0.0, -1.0]), None),
        (np.array([2.0]), (1.6, 2.4)),
    ],
)
def test_depth_range_small_and_empty(z, expected):
    assert depth_range(z) == expected


def test_depth_range_uses_percentiles():
    z = np.linspace(1.0, 3.0, 101)
    low, high = depth_range(z)
    assert np.isclose(low, 0.8 * 1.02) and np.isclose(high, 1.2 * 2.98)


def test_seed_map_holds_sparse_depths(dataset):
    view = make_views(dataset.model, max_size=160)[0]
    seeds = seed_map(view, dataset.model)
    assert seeds.shape == (view.width * view.height,)
    assert 0 < np.count_nonzero(seeds) <= len(observed_points(view, dataset.model)[0])
    assert np.all(seeds[seeds > 0] > 0)


def test_seed_map_is_empty_without_tracked_points():
    model = Model()
    model.cameras[1] = Camera(1, "PINHOLE", 40, 30, np.array([20.0, 20.0, 20.0, 15.0]))
    model.images[1] = Image(
        1,
        np.array([1.0, 0, 0, 0]),
        np.zeros(3),
        1,
        "a.png",
        np.zeros((0, 2)),
        np.zeros(0, np.int64),
    )
    view = make_views(model)[0]
    assert not seed_map(view, model).any()
