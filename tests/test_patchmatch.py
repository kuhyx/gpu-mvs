import numpy as np
import pytest

from gpu_mvs.gpu import Gpu
from gpu_mvs.images import to_gray
from gpu_mvs.neighbours import Selection, seed_map, select_neighbours
from gpu_mvs.pace import Pacer
from gpu_mvs.patchmatch import (
    MAX_NEIGHBOURS,
    PatchOptions,
    pack_neighbours,
    plane_homography_terms,
    relative_pose,
    run_view,
)
from gpu_mvs.pipeline import depth_range_for
from gpu_mvs.views import make_views


def test_relative_pose_maps_reference_to_neighbour_coordinates(dataset):
    views = make_views(dataset.model)
    ref, nb = views[0], views[1]
    rot, t = relative_pose(ref, nb)
    x_cam = np.array([0.3, -0.2, 2.0])
    x_world = ref.rot.T @ (x_cam - ref.t)
    assert np.allclose(rot @ x_cam + t, nb.rot @ x_world + nb.t)


def test_plane_homography_maps_pixels_onto_the_plane(dataset):
    views = make_views(dataset.model)
    ref, nb = views[0], views[1]
    terms = plane_homography_terms(ref, nb).astype(np.float64)
    assert terms.shape == (12,)
    a, b = terms[:9].reshape(3, 3), terms[9:]
    n = np.array([0.2, -0.3, -0.93])
    n /= np.linalg.norm(n)
    k_inv = np.linalg.inv(ref.k)
    m = k_inv.T @ n
    r_p = k_inv @ np.array([100.5, 80.5, 1.0])
    c = 2.0 * (n @ r_p)  # the plane passes through pixel p at depth 2
    q = np.array([200.5, 60.5, 1.0])
    h_q = (a + np.outer(b, m) / c) @ q
    rot, t = relative_pose(ref, nb)
    r_q = k_inv @ q
    x_q = (c / (n @ r_q)) * r_q
    proj = nb.k @ (rot @ x_q + t)
    assert np.allclose(h_q[:2] / h_q[2], proj[:2] / proj[2], atol=1e-6)


def test_pack_neighbours_layout(dataset):
    views = make_views(dataset.model)
    nbs = [views[1], views[2]]
    grays = [to_gray(dataset.rgb[v.image_id]).reshape(v.height, v.width) for v in nbs]
    meta, mat, images = pack_neighbours(nbs, grays, views[0])
    assert meta.tolist() == [0, 320, 240, 0, 320 * 240, 320, 240, 0]
    assert mat.shape == (24,) and images.size == 2 * 320 * 240


def test_run_view_recovers_depth_on_the_synthetic_room(gpu, dataset):
    views = make_views(dataset.model)
    nbs = select_neighbours(views, dataset.model, Selection(count=5))
    ref = views[0]
    nb_views = [views[j] for j in nbs[0]]
    gray = {v.index: to_gray(dataset.rgb[v.image_id]) for v in views}
    gt = dataset.depth[ref.image_id]
    res = run_view(
        gpu,
        ref,
        nb_views,
        gray[ref.index],
        [gray[v.index] for v in nb_views],
        depth_range_for(ref, nb_views, dataset.model),
        seed_map(ref, dataset.model),
        PatchOptions(iterations=8, samples=5),
    )
    assert res.depth.shape == (ref.height, ref.width)
    assert res.normal.shape == (ref.height, ref.width, 3)
    kept = (res.cost <= 0.5) & (gt > 0)
    assert kept.sum() > 500
    rel = np.abs(res.depth - gt)[kept] / gt[kept]
    assert np.mean(rel < 0.02) > 0.5


def test_run_view_checks_the_neighbour_count(gpu, dataset):
    views = make_views(dataset.model, max_size=160)
    gray = to_gray(dataset.rgb[views[0].image_id])
    seeds = np.zeros(views[0].width * views[0].height, np.float32)
    with pytest.raises(ValueError, match="no neighbour"):
        run_view(gpu, views[0], [], gray, [], (1.0, 2.0), seeds)
    with pytest.raises(ValueError, match="at most"):
        run_view(
            gpu,
            views[0],
            [views[1]] * (MAX_NEIGHBOURS + 1),
            gray,
            [gray] * (MAX_NEIGHBOURS + 1),
            (1.0, 2.0),
            seeds,
        )


def _view0_args(gpu, dataset):
    views = make_views(dataset.model)
    ref, nb_views = views[0], [views[1], views[2]]
    gray = {v.index: to_gray(dataset.rgb[v.image_id]) for v in views[:3]}
    args = (
        gpu,
        ref,
        nb_views,
        gray[ref.index],
        [gray[v.index] for v in nb_views],
        depth_range_for(ref, nb_views, dataset.model),
        seed_map(ref, dataset.model),
    )
    return args


def _same(a, b):
    assert np.array_equal(a.depth, b.depth)
    assert np.array_equal(a.normal, b.normal)
    assert np.array_equal(a.cost, b.cost)


def test_row_bands_give_the_same_maps_as_one_job(gpu, dataset):
    args = _view0_args(gpu, dataset)
    whole = run_view(*args, PatchOptions(iterations=2, samples=2))
    _same(whole, run_view(*args, PatchOptions(iterations=2, samples=2, band_rows=37)))


def test_paced_jobs_give_the_same_maps_as_one_job(gpu, dataset):
    whole = run_view(*_view0_args(gpu, dataset), PatchOptions(iterations=2, samples=2))
    # Jobs too long: they halve every pass. A busy probe (llvmpipe shares the CPU) would stop that.
    pacer = Pacer(target=1e-9, batch=1e-9, busy_margin=float("inf"))
    paced_gpu = Gpu(pacer=pacer)
    paced = run_view(*_view0_args(paced_gpu, dataset), PatchOptions(iterations=2, samples=2))
    _same(whole, paced)
    assert pacer.tiles("sweep") == 2 and pacer.waits > 100 and pacer.probes > 0
