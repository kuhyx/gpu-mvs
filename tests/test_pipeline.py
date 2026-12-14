import dataclasses
import json

import numpy as np
import pytest

from gpu_mvs import __version__
from gpu_mvs.colmap_types import Model
from gpu_mvs.colmap_write import write_binary
from gpu_mvs.images import to_gray
from gpu_mvs.neighbours import Selection, select_neighbours
from gpu_mvs.patchmatch import PatchOptions
from gpu_mvs.pipeline import (
    DenseOptions,
    _silent,
    _stage1,
    _stage1_paths,
    _stage2,
    depth_range_for,
    run_dense,
)
from gpu_mvs.ply import read_ply
from gpu_mvs.views import make_views

FAST = DenseOptions(max_size=None, patch=PatchOptions(iterations=4, samples=3))


def _gray_of(views, dataset):
    def gray(index):
        return to_gray(dataset.rgb[views[index].image_id])

    return gray


def test_run_dense_writes_every_output(dataset_folder, dataset, tmp_path):
    messages = []
    out = tmp_path / "out"
    summary = run_dense(
        dataset_folder / "sparse", dataset_folder / "images", out, FAST, messages.append
    )
    xyz, normals, _ = read_ply(out / "fused.ply")
    saved = json.loads((out / "summary.json").read_text())
    assert saved["points"] == summary["points"] == len(xyz) > 100
    assert saved["version"] == __version__
    assert summary["views"] == 6 and 1 <= summary["fused_views"] <= 6
    assert set(summary["seconds"]) == {"stage1", "stage2", "fusion", "total"}
    assert saved["options"]["patch"]["iterations"] == 4
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-3)
    dist = np.min(np.stack([np.abs((xyz - r.origin) @ r.normal) for r in dataset.room.rects]), 0)
    assert np.median(dist) < 0.01  # fused points lie on the room's walls
    assert any(m.startswith("gpu:") for m in messages)
    assert any("no neighbours, skipped" in m for m in messages)  # the last view shares no points
    assert any(m.startswith("stage 1") for m in messages)
    assert any(m.startswith("stage 2") for m in messages)
    assert any(m.startswith("fusion:") for m in messages)


def test_run_dense_needs_registered_images(tmp_path):
    write_binary(Model(), tmp_path / "sparse")
    with pytest.raises(ValueError, match="no registered images"):
        run_dense(tmp_path / "sparse", tmp_path, tmp_path / "out", FAST)


def test_silent_log_says_nothing():
    assert _silent("anything") is None


def test_depth_range_for_uses_reference_and_neighbours(dataset):
    views = make_views(dataset.model)
    zmin, zmax = depth_range_for(views[0], [views[1]], dataset.model)
    assert 0 < zmin < zmax
    empty = dataclasses.replace(dataset.model, points={})
    assert depth_range_for(views[0], [views[1]], empty) is None


def test_stage1_skips_views_without_sparse_points(gpu, dataset, tmp_path):
    views = make_views(dataset.model)
    nbs = select_neighbours(views, dataset.model, Selection(count=5))
    no_points = dataclasses.replace(dataset.model, points={})
    messages = []
    gray = _gray_of(views, dataset)
    done = _stage1(gpu, views, nbs, no_points, gray, tmp_path, FAST, messages.append)
    assert done == []
    assert any("no sparse points, skipped" in m for m in messages)


def test_stage2_without_finished_neighbours_keeps_nothing(gpu, dataset, tmp_path):
    views = make_views(dataset.model)
    nbs = select_neighbours(views, dataset.model, Selection(count=5))
    stage1 = tmp_path / "stage1"
    stage1.mkdir()
    np.save(_stage1_paths(stage1, 0)[0], dataset.depth[views[0].image_id])
    messages = []
    _stage2(gpu, views, nbs, [0], stage1, tmp_path / "depth", FAST, messages.append)
    assert not np.load(tmp_path / "depth" / "000000.npy").any()
    assert messages == ["stage 2 view 0: 0% consistent, 0 pairs"]


def test_greedy_run_matches_the_paced_one(dataset_folder, tmp_path):
    folders = (dataset_folder / "sparse", dataset_folder / "images")
    paced_log, greedy_log = [], []
    paced = run_dense(
        *folders, tmp_path / "paced", dataclasses.replace(FAST, job_ms=2.0), paced_log.append
    )
    greedy = run_dense(*folders, tmp_path / "greedy", FAST, greedy_log.append)
    assert paced["pacing"]["waits"] > 0 and greedy["pacing"] is None
    assert greedy["points"] == paced["points"]
    assert any(m.startswith("gpu shared") for m in paced_log)
    assert not any(m.startswith("gpu shared") for m in greedy_log)
