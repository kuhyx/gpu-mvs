import numpy as np
import pytest

from gpu_mvs.fusion import VoxelAccumulator, pack_voxels, pixel_footprint, view_points, voxel_size
from gpu_mvs.views import View, make_views


def _view(k_focal: float = 100.0, width: int = 4, height: int = 3) -> View:
    return View(
        index=0,
        image_id=1,
        name="a.png",
        source_width=width,
        source_height=height,
        width=width,
        height=height,
        k=np.array([[k_focal, 0, width / 2], [0, k_focal, height / 2], [0, 0, 1.0]]),
        rot=np.eye(3),
        t=np.zeros(3),
        centre=np.zeros(3),
    )


def test_pack_voxels_separates_neighbouring_cells():
    pts = np.array([[0.0, 0, 0], [0.1, 0, 0], [-0.1, 0, 0], [0, 0, 0.1]])
    assert len(set(pack_voxels(pts, 0.05).tolist())) == 4


def test_accumulator_merges_views_and_applies_min_views():
    acc = VoxelAccumulator(0.1)
    acc.add(
        np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02]]),
        np.array([[0, 0, 1.0], [0, 0, 1.0]]),
        np.array([[10, 10, 10], [30, 30, 30]], float),
    )
    acc.add(np.array([[0.03, 0.03, 0.03]]), np.array([[0, 0, 1.0]]), np.array([[50.0, 50, 50]]))
    acc.add(np.array([[5.0, 5, 5]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 0, 0]]))
    acc.add(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
    xyz, normals, rgb = acc.result(min_views=2)
    assert len(xyz) == 1
    assert np.allclose(xyz[0], [0.02, 0.02, 0.02], atol=1e-6)
    assert np.allclose(normals[0], [0, 0, 1])
    assert rgb[0].tolist() == [30, 30, 30]
    assert len(acc.result(min_views=1)[0]) == 2


def test_footprint_and_voxel_size():
    depth = np.full((3, 4), 2.0)
    assert np.isclose(pixel_footprint(_view(), depth), 0.02)
    assert pixel_footprint(_view(), np.zeros((3, 4))) == 0.0
    assert np.isclose(voxel_size([0.0, 0.01, 0.03], 2.0), 0.04)
    with pytest.raises(ValueError, match="no view"):
        voxel_size([0.0], 2.0)


def test_view_points_lie_on_the_room(dataset):
    view = make_views(dataset.model)[0]
    gt = dataset.depth[view.image_id]
    normal = np.zeros((*gt.shape, 3))
    normal[..., 2] = -1.0
    world, normals, colour = view_points(view, gt, normal, dataset.rgb[view.image_id])
    assert len(world) == int((gt > 0).sum())
    assert colour.shape == (len(world), 3)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    dist = np.min(np.stack([np.abs((world - r.origin) @ r.normal) for r in dataset.room.rects]), 0)
    assert np.all(dist < 1e-3)


def test_visibility_lists_the_views_of_each_kept_voxel():
    acc = VoxelAccumulator(0.1)
    assert [a.tolist() for a in acc.visibility(1)] == [[0], []]
    up, colour = np.array([[0, 0, 1.0]]), np.array([[1.0, 1, 1]])
    acc.add(np.array([[5.0, 5, 5]]), up, colour, view=4)  # a voxel only view 4 sees
    acc.add(np.array([[0.01, 0.01, 0.01]]), up, colour, view=7)
    acc.add(np.array([[0.02, 0.02, 0.02]]), up, colour, view=2)
    offsets, views = acc.visibility(min_views=2)
    assert offsets.tolist() == [0, 2] and views.tolist() == [2, 7]
    offsets, views = acc.visibility(min_views=1)
    assert offsets.tolist() == [0, 2, 3] and views.tolist() == [2, 7, 4]
