import numpy as np
import pytest

from gpu_mvs.colmap import load_model
from gpu_mvs.colmap_text import read_images
from gpu_mvs.colmap_types import Camera, Image, Model, Point
from gpu_mvs.colmap_write import write_binary, write_text
from gpu_mvs.geometry import quat_to_rot


def _model() -> Model:
    model = Model()
    model.cameras[1] = Camera(1, "PINHOLE", 40, 30, np.array([20.0, 21.0, 19.5, 14.5]))
    model.cameras[2] = Camera(2, "SIMPLE_PINHOLE", 40, 30, np.array([18.0, 19.5, 14.0]))
    model.cameras[3] = Camera(3, "OPENCV", 40, 30, np.arange(8, dtype=float) + 0.5)
    model.images[1] = Image(
        1,
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.1, 0.2, 0.3]),
        1,
        "a.png",
        np.array([[1.5, 2.5], [3.0, 4.0]]),
        np.array([7, -1]),
    )
    model.images[2] = Image(
        2,
        np.array([0.7, 0.1, 0.2, 0.3]),
        np.array([0.0, 0.0, 1.0]),
        2,
        "b.png",
        np.zeros((0, 2)),
        np.zeros(0, np.int64),
    )
    model.points[7] = Point(7, np.array([1.0, 2.0, 3.0]), np.array([10, 20, 30], np.uint8))
    return model


@pytest.mark.parametrize("writer", [write_text, write_binary])
def test_round_trip_text_and_binary(tmp_path, writer):
    model = _model()
    writer(model, tmp_path)
    back = load_model(tmp_path)
    assert back.cameras[2].model == "SIMPLE_PINHOLE"
    assert np.allclose(back.cameras[3].params, model.cameras[3].params)
    assert np.allclose(back.images[1].xys, model.images[1].xys)
    assert back.images[1].point3d_ids.tolist() == [7, -1]
    assert back.images[1].name == "a.png"
    assert back.images[2].xys.shape == (0, 2)
    assert np.allclose(back.images[1].tvec, [0.1, 0.2, 0.3])
    assert np.allclose(back.images[1].rotation(), quat_to_rot(np.array([1.0, 0, 0, 0])))
    assert np.allclose(back.points[7].xyz, [1.0, 2.0, 3.0])
    assert back.points[7].rgb.tolist() == [10, 20, 30]


def test_camera_intrinsics():
    assert Camera(1, "PINHOLE", 4, 3, np.array([1.0, 2, 3, 4])).intrinsics() == (1.0, 2.0, 3.0, 4.0)
    assert Camera(2, "SIMPLE_PINHOLE", 4, 3, np.array([5.0, 6, 7])).intrinsics() == (
        5.0,
        5.0,
        6.0,
        7.0,
    )
    with pytest.raises(ValueError, match="undistort"):
        Camera(3, "OPENCV", 4, 3, np.zeros(8)).intrinsics()


def test_load_model_needs_a_sparse_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path)


def test_text_reader_skips_comments_blanks_and_missing_points(tmp_path):
    (tmp_path / "cameras.txt").write_text("# comment\n\n1 PINHOLE 4 3 1 1 2 1.5\n")
    (tmp_path / "images.txt").write_text(
        "# comment\n"
        "1 1 0 0 0 0 0 0 1 x.png\n"
        "\n"
        "\n"
        "2 1 0 0 0 0 0 0 1 y.png\n"
        "5.0 6.0 3\n"
        "3 1 0 0 0 0 0 0 1 z.png\n"
    )
    (tmp_path / "points3D.txt").write_text("# comment\n\n3 1 2 3 4 5 6 0.1\n")
    model = load_model(tmp_path)
    assert model.cameras[1].intrinsics() == (1.0, 1.0, 2.0, 1.5)
    assert model.images[1].xys.shape == (0, 2)
    assert model.images[2].xys.tolist() == [[5.0, 6.0]]
    assert model.images[2].point3d_ids.tolist() == [3]
    assert model.images[3].point3d_ids.shape == (0,)
    assert model.points[3].rgb.tolist() == [4, 5, 6]
    assert read_images(tmp_path / "images.txt")[2].name == "y.png"
