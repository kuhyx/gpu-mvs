import numpy as np

from gpu_mvs.colmap_types import Camera, Image, Model, Point
from gpu_mvs.views import make_views, observed_points, working_size


def test_working_size_scales_down_and_never_up():
    assert working_size(4032, 3024, 2000) == (2000, 1500)
    assert working_size(640, 480, 2000) == (640, 480)
    assert working_size(640, 480, None) == (640, 480)
    assert working_size(10, 1, 5) == (5, 1)


def test_make_views_scales_intrinsics(dataset):
    full = make_views(dataset.model, None)
    half = make_views(dataset.model, max_size=160)
    assert [v.index for v in full] == list(range(len(full)))
    assert half[0].width == 160 and half[0].height == 120
    assert half[0].scale_xy == (0.5, 0.5)
    assert np.isclose(half[0].k[0, 0], 0.5 * full[0].k[0, 0])
    assert np.allclose(half[0].centre, full[0].centre)


def test_observed_points_in_camera_frame(dataset):
    view = make_views(dataset.model, max_size=160)[0]
    xy, cam_xyz = observed_points(view, dataset.model)
    assert xy.shape[1] == 2 and cam_xyz.shape == (len(xy), 3)
    assert np.all(cam_xyz[:, 2] > 0)
    assert len(xy) > 0
    assert np.all(xy[:, 0] <= view.width + 1) and np.all(xy[:, 1] <= view.height + 1)


def test_observed_points_empty_when_nothing_is_tracked():
    model = Model()
    model.cameras[1] = Camera(1, "PINHOLE", 40, 30, np.array([20.0, 20.0, 20.0, 15.0]))
    model.images[1] = Image(
        1,
        np.array([1.0, 0, 0, 0]),
        np.zeros(3),
        1,
        "a.png",
        np.array([[1.0, 1.0], [2.0, 2.0]]),
        np.array([-1, 99]),  # 99 is not a point of the model
    )
    model.points[5] = Point(5, np.zeros(3), np.zeros(3, np.uint8))
    view = make_views(model)[0]
    xy, cam_xyz = observed_points(view, model)
    assert xy.shape == (0, 2) and cam_xyz.shape == (0, 3)
