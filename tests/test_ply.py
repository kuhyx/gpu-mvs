import numpy as np
import pytest

from gpu_mvs.ply import read_ply, write_ply


def test_ply_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(5, 3)).astype(np.float32)
    normals = rng.normal(size=(5, 3)).astype(np.float32)
    rgb = np.arange(15, dtype=np.uint8).reshape(5, 3)
    path = tmp_path / "a.ply"
    assert write_ply(path, xyz, normals, rgb) == 5
    assert path.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\nelement vertex 5\n")
    back_xyz, back_normals, back_rgb = read_ply(path)
    assert np.array_equal(back_xyz, xyz)
    assert np.array_equal(back_normals, normals)
    assert np.array_equal(back_rgb, rgb)


def test_empty_cloud_round_trip(tmp_path):
    path = tmp_path / "empty.ply"
    write_ply(path, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), np.uint8))
    xyz, _, _ = read_ply(path)
    assert xyz.shape == (0, 3)


def test_ascii_ply_is_rejected(tmp_path):
    path = tmp_path / "ascii.ply"
    path.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
    with pytest.raises(ValueError, match="little-endian"):
        read_ply(path)
