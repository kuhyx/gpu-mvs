import numpy as np
import pytest

from gpu_mvs.ply import read_ply, read_ply_views, write_ply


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


def test_view_lists_round_trip_for_openmvs(tmp_path):
    xyz = np.arange(9, dtype=np.float32).reshape(3, 3)
    rgb = np.full((3, 3), 9, np.uint8)
    offsets = np.array([0, 2, 5, 7])
    indices = np.array([1, 3, 0, 4, 9, 2, 5])
    path = tmp_path / "views.ply"
    assert write_ply(path, xyz, xyz, rgb, (offsets, indices)) == 3
    assert b"property list uchar uint view_indices\n" in path.read_bytes()
    back_xyz, _, back_rgb = read_ply(path)
    lists = read_ply_views(path)
    # Grouped by view count: the 3-view point comes last.
    assert back_xyz.tolist() == [xyz[0].tolist(), xyz[2].tolist(), xyz[1].tolist()]
    assert lists == [[1, 3], [2, 5], [0, 4, 9]] and back_rgb.tolist() == rgb.tolist()


def test_a_cloud_without_views_has_empty_view_lists(tmp_path):
    path = tmp_path / "plain.ply"
    write_ply(path, np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3), np.uint8))
    assert read_ply_views(path) == [[], []]
