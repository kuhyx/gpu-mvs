import numpy as np
import pytest

from gpu_mvs.geometry import camera_centre, look_at, pinhole_matrix, quat_to_rot, rot_to_quat


@pytest.mark.parametrize(
    "q",
    [
        (1.0, 0.0, 0.0, 0.0),  # trace branch
        (0.0, 1.0, 0.0, 0.0),  # x dominant
        (0.0, 0.0, 1.0, 0.0),  # y dominant
        (0.0, 0.0, 0.0, 1.0),  # z dominant
        (0.3, -0.4, 0.5, 0.7),
        (-0.2, 0.1, -0.9, 0.3),  # negative w: sign is flipped back to w >= 0
    ],
)
def test_quaternion_round_trip(q):
    q = np.array(q, float) / np.linalg.norm(q)
    rot = quat_to_rot(q)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9)
    expected = q if q[0] >= 0 else -q
    assert np.allclose(rot_to_quat(rot), expected, atol=1e-9)


def test_pinhole_matrix_and_camera_centre():
    k = pinhole_matrix(10.0, 11.0, 5.0, 6.0)
    assert k.tolist() == [[10.0, 0.0, 5.0], [0.0, 11.0, 6.0], [0.0, 0.0, 1.0]]
    centre = camera_centre(np.eye(3), np.array([1.0, 2.0, 3.0]))
    assert np.allclose(centre, [-1.0, -2.0, -3.0])


def test_look_at_points_the_camera_at_the_target():
    centre = np.array([1.0, 2.0, 1.5])
    target = np.array([1.0, 5.0, 1.5])
    rot, t = look_at(centre, target, np.array([0.0, 0.0, 1.0]))
    assert np.allclose(rot @ rot.T, np.eye(3))
    cam = rot @ target + t
    assert np.allclose(cam[:2], 0.0) and cam[2] > 0
    assert np.allclose(camera_centre(rot, t), centre)
    assert rot[1] @ np.array([0.0, 0.0, 1.0]) < 0  # image y points down, world up is up
