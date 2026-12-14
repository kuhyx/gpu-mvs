import numpy as np
import pytest

from gpu_mvs.geometry import pinhole_matrix
from gpu_mvs.synthetic import Rect, _sample_cameras, make_dataset, make_room, render


def test_dataset_is_deterministic_and_has_ground_truth(dataset):
    again = make_dataset(n_views=6, width=320, height=240, n_points=6000, seed=0)
    first = dataset.model.images[1].name
    assert first == again.model.images[1].name
    assert np.array_equal(dataset.rgb[1], again.rgb[1])
    for depth in dataset.depth.values():
        assert depth.shape == (240, 320)
        assert (depth > 0).mean() >= 0.6
    assert len(dataset.model.points) > 100


def test_rect_geometry():
    rect = Rect(
        np.zeros(3), np.array([2.0, 0, 0]), np.array([0, 3.0, 0]), np.zeros((4, 4, 3), np.uint8)
    )
    s, r = rect.local(np.array([[1.0, 1.5, 0]]))
    assert np.allclose([s[0], r[0]], [0.5, 0.5])
    assert np.isclose(rect.area, 6.0)
    assert np.allclose(rect.normal, [0, 0, 1])
    assert rect.point(np.array([0.5]), np.array([0.5])).tolist() == [[1.0, 1.5, 0.0]]
    assert rect.colour(np.array([0.99]), np.array([0.0])).shape == (1, 3)


def test_render_reports_depth_zero_where_nothing_is_hit():
    room = make_room(np.random.default_rng(3))
    k = pinhole_matrix(50.0, 50.0, 20.0, 15.0)
    rot, t = np.eye(3), np.zeros(3)  # looking along +z from the origin: the room is behind
    _, depth = render(room, k, rot, t, 40, 30)
    assert depth.shape == (30, 40)
    assert not depth.any()


def test_camera_sampling_gives_up_when_no_view_has_walls():
    room = make_room(np.random.default_rng(1))
    k = pinhole_matrix(1.0, 1.0, 32.0, 1e4)  # every ray points up, out of the open-topped room
    with pytest.raises(RuntimeError, match="could not place"):
        _sample_cameras(room, np.random.default_rng(2), 1, 64, 48, k)
