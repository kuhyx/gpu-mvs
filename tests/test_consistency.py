import struct

import numpy as np

from gpu_mvs.consistency import PAIR_FMT, ConsistencyOptions, fuse_depths, pair_params
from gpu_mvs.gpu import Gpu
from gpu_mvs.neighbours import Selection, select_neighbours
from gpu_mvs.pace import Pacer
from gpu_mvs.views import make_views


def test_pair_params_match_the_shader_struct(dataset):
    views = make_views(dataset.model)
    values = pair_params(views[0], views[1])
    assert len(values) == len(PAIR_FMT) - 2  # 4 ints + 22 floats; the job adds col0, row0
    assert struct.calcsize("<" + PAIR_FMT) == 112  # 28 four-byte fields


def test_consistent_depths_are_kept_and_agree_with_ground_truth(gpu, dataset):
    views = make_views(dataset.model)
    ref = views[0]
    nb_ids = select_neighbours(views, dataset.model, Selection(count=2))[0]
    pairs = [(views[j], dataset.depth[views[j].image_id]) for j in nb_ids]
    gt = dataset.depth[ref.image_id]
    out = fuse_depths(gpu, ref, gt, pairs, ConsistencyOptions())
    assert out.shape == gt.shape and out.dtype == np.float32
    kept = out > 0
    assert kept.mean() > 0.1  # both neighbours see ~12% of view 0 (checked on the CPU)
    assert np.all(np.abs(out[kept] - gt[kept]) / gt[kept] < 0.03)
    assert not kept[gt == 0].any()


def test_min_support_drops_pixels_with_too_few_agreeing_views(gpu, dataset):
    views = make_views(dataset.model)
    ref = views[0]
    gt = dataset.depth[ref.image_id]
    pairs = [(views[1], dataset.depth[views[1].image_id])]
    out = fuse_depths(gpu, ref, gt, pairs, ConsistencyOptions(min_support=2))
    assert not out.any()


def test_paced_jobs_give_the_same_result_as_one_job(gpu, dataset):
    views = make_views(dataset.model)
    pairs = [(views[j], dataset.depth[views[j].image_id]) for j in (1, 2)]
    gt = dataset.depth[views[0].image_id]
    whole = fuse_depths(gpu, views[0], gt, pairs, ConsistencyOptions())
    paced = fuse_depths(Gpu(pacer=Pacer(target=1e-9)), views[0], gt, pairs, ConsistencyOptions())
    assert np.array_equal(whole, paced)
