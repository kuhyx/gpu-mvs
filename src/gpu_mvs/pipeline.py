"""Dense reconstruction: sparse model -> PatchMatch per view -> geometric consistency -> fusion.

Output folder: cache/ (decoded working-resolution images), stage1/ (PatchMatch depth and normal
per view), depth/ (depth after the consistency check), fused.ply and summary.json. Every stage
writes its own files, so a run can be inspected or re-done by hand.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

import numpy as np

from gpu_mvs import __version__
from gpu_mvs.colmap import load_model
from gpu_mvs.colmap_types import Model
from gpu_mvs.consistency import ConsistencyOptions, fuse_depths
from gpu_mvs.fusion import (
    FusionOptions,
    VoxelAccumulator,
    pixel_footprint,
    view_points,
    voxel_size,
    voxel_sums,
)
from gpu_mvs.gpu import Gpu
from gpu_mvs.images import cache_image, load_rgb, to_gray
from gpu_mvs.neighbours import Selection, depth_range, seed_map, select_neighbours
from gpu_mvs.pace import Pacer
from gpu_mvs.patchmatch import PatchOptions, run_view
from gpu_mvs.ply import write_ply
from gpu_mvs.views import View, make_views, observed_points

Log = Callable[[str], None]
T = TypeVar("T")
R = TypeVar("R")
CPU_THREADS = 4  # photos decoded, or views fused, at once; more would crowd the desktop's CPU


def _silent(_message: str) -> None:
    return None


@dataclass(frozen=True)
class DenseOptions:
    max_size: int | None = 2000  # longest side of the working resolution (None = full size)
    neighbours: int = 5  # neighbour views per reference view
    cost_max: float = 0.5  # PatchMatch costs above this are discarded
    patch: PatchOptions = field(  # as the CLI: about 8x as fast as 8 rounds of full patches
        default_factory=lambda: PatchOptions(iterations=3, samples=2, stride=2)
    )
    consistency: ConsistencyOptions = field(default_factory=ConsistencyOptions)
    fusion: FusionOptions = field(default_factory=FusionOptions)
    adapter: str | None = None  # substring of the Vulkan adapter name
    job_ms: float | None = 2.0  # GPU job length on a free GPU, and yield to others (None: greedy)


def depth_range_for(ref: View, nbs: Sequence[View], model: Model) -> tuple[float, float] | None:
    """Plausible depths from the sparse points seen by the reference view and its neighbours."""
    zs = [observed_points(view, model)[1][:, 2] for view in (ref, *nbs)]
    return depth_range(np.concatenate(zs))


def _stage1_paths(folder: Path, index: int) -> tuple[Path, Path]:
    return folder / f"{index:06d}_depth.npy", folder / f"{index:06d}_normal.npy"


def _one_ahead(pool: Executor, items: Sequence[T], fn: Callable[[T], R]) -> Iterator[tuple[T, R]]:
    """Yield (item, fn(item)); fn of the next item runs on `pool` while the caller uses this one.

    The GPU then works while the CPU reads the next view's files, instead of waiting for them.
    """
    ahead = [pool.submit(fn, item) for item in items[:1]]
    for i, item in enumerate(items):
        result = ahead.pop().result()
        ahead += [pool.submit(fn, after) for after in items[i + 1 : i + 2]]
        yield item, result


class _Saver:
    """Writes .npy files on a pool thread, at most one view behind the GPU (bounded memory)."""

    def __init__(self, pool: Executor) -> None:
        self.pool = pool
        self.last: Future | None = None

    def save(self, files: Sequence[tuple[Path, np.ndarray]]) -> None:
        self.flush()
        self.last = self.pool.submit(lambda: [np.save(path, array) for path, array in files])

    def flush(self) -> None:
        if self.last is not None:
            self.last.result()
            self.last = None


def _stage1(
    gpu: Gpu,
    views: Sequence[View],
    nbs: Sequence[Sequence[int]],
    model: Model,
    gray_of: Callable[[int], np.ndarray],
    folder: Path,
    opts: DenseOptions,
    log: Log,
) -> list[int]:
    """PatchMatch for every view with neighbours and sparse points. Returns the views done."""
    folder.mkdir(parents=True, exist_ok=True)
    done: list[int] = []

    def inputs(view: View) -> tuple | str:
        """run_view's arguments after the GPU, or why the view is skipped."""
        if not nbs[view.index]:
            return "no neighbours"
        nb_views = [views[j] for j in nbs[view.index]]
        drange = depth_range_for(view, nb_views, model)
        if drange is None:
            return "no sparse points"
        grays = [gray_of(v.index) for v in nb_views]
        return view, nb_views, gray_of(view.index), grays, drange, seed_map(view, model)

    with ThreadPoolExecutor(2) as pool:
        saver = _Saver(pool)
        for view, args in _one_ahead(pool, views, inputs):
            if isinstance(args, str):
                log(f"view {view.index} ({view.name}): {args}, skipped")
                continue
            res = run_view(gpu, *args, opts.patch)
            depth = np.where(res.cost <= opts.cost_max, res.depth, 0.0).astype(np.float32)
            depth_path, normal_path = _stage1_paths(folder, view.index)
            saver.save([(depth_path, depth), (normal_path, res.normal)])
            done.append(view.index)
            log(f"stage 1 view {view.index} ({view.name}): {np.mean(depth > 0):.0%} kept")
        saver.flush()
    return done


def _stage2(
    gpu: Gpu,
    views: Sequence[View],
    nbs: Sequence[Sequence[int]],
    done: Sequence[int],
    stage1: Path,
    folder: Path,
    opts: DenseOptions,
    log: Log,
) -> None:
    """Geometric consistency: each depth map checked against its neighbours' stage-1 depths."""
    folder.mkdir(parents=True, exist_ok=True)
    done_set = set(done)

    @lru_cache(maxsize=16)
    def depth_of(index: int) -> np.ndarray:
        return np.load(_stage1_paths(stage1, index)[0])

    def inputs(index: int) -> tuple:
        return depth_of(index), [(views[j], depth_of(j)) for j in nbs[index] if j in done_set]

    with ThreadPoolExecutor(2) as pool:
        saver = _Saver(pool)
        for index, (ref_depth, pairs) in _one_ahead(pool, list(done), inputs):
            if pairs:
                consistent = fuse_depths(gpu, views[index], ref_depth, pairs, opts.consistency)
            else:
                consistent = np.zeros_like(ref_depth)
            saver.save([(folder / f"{index:06d}.npy", consistent)])
            log(
                f"stage 2 view {index}: {np.mean(consistent > 0):.0%} consistent, "
                f"{len(pairs)} pairs"
            )
        saver.flush()


def _fuse(
    views: Sequence[View],
    done: Sequence[int],
    out: Path,
    opts: DenseOptions,
    log: Log,
) -> dict:
    """Voxel fusion of the consistent depth maps into fused.ply. Returns counts and voxel size."""
    depth_dir, stage1 = out / "depth", out / "stage1"
    footprints = []
    for index in done:
        footprints.append(pixel_footprint(views[index], np.load(depth_dir / f"{index:06d}.npy")))
    voxel = voxel_size(footprints, opts.fusion.voxel_scale)
    log(f"fusion: voxel {voxel:.5f} (scale {opts.fusion.voxel_scale})")
    acc = VoxelAccumulator(voxel)

    def sums_of(index: int) -> tuple:
        depth = np.load(depth_dir / f"{index:06d}.npy")
        normal = np.load(_stage1_paths(stage1, index)[1])
        rgb = load_rgb(out / "cache" / f"{views[index].image_id:06d}.npy")
        return voxel_sums(*view_points(views[index], depth, normal, rgb), voxel)

    # Loading and summing a view is numpy work that releases the GIL: a few threads share it.
    with ThreadPoolExecutor(CPU_THREADS) as pool:
        for index, sums in zip(done, pool.map(sums_of, done), strict=True):
            acc.add_sums(index, *sums)
    xyz, normals, colour = acc.result(opts.fusion.min_views)
    write_ply(out / "fused.ply", xyz, normals, colour, acc.visibility(opts.fusion.min_views))
    return {"voxel": voxel, "points": len(xyz), "fused_views": len(done)}


def run_dense(
    sparse_dir: Path,
    image_dir: Path,
    out_dir: Path,
    opts: DenseOptions = DenseOptions(),
    log: Log = _silent,
) -> dict:
    """Run the whole dense pipeline and write its outputs into out_dir. Returns the summary."""
    started = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(Path(sparse_dir))
    views = make_views(model, opts.max_size)
    if not views:
        raise ValueError(f"no registered images in {sparse_dir}")
    with ThreadPoolExecutor(CPU_THREADS) as pool:  # decoding releases the GIL
        paths = pool.map(lambda v: cache_image(v, Path(image_dir), out / "cache"), views)
        cache_paths = {v.index: path for v, path in zip(views, paths, strict=True)}
    nbs = select_neighbours(views, model, Selection(count=opts.neighbours))
    log(f"{len(views)} views at working size {views[0].width}x{views[0].height}")

    @lru_cache(maxsize=24)
    def gray_of(index: int) -> np.ndarray:
        return to_gray(load_rgb(cache_paths[index]))

    pacer = None if opts.job_ms is None else Pacer(target=opts.job_ms / 1000.0)
    gpu = Gpu(opts.adapter, pacer)
    log(f"gpu: {gpu.name}")
    t0 = time.perf_counter()
    done = _stage1(gpu, views, nbs, model, gray_of, out / "stage1", opts, log)
    t1 = time.perf_counter()
    _stage2(gpu, views, nbs, done, out / "stage1", out / "depth", opts, log)
    t2 = time.perf_counter()
    fused = _fuse(views, done, out, opts, log)
    t3 = time.perf_counter()
    if pacer is not None:
        p = pacer.summary()
        busy = f"{p['busy_probes']} of {p['probes']} probes found it busy"
        log(f"gpu shared: {busy}, slept {p['slept']} s")
    summary = {
        "version": __version__,
        "gpu": gpu.name,
        "views": len(views),
        **fused,
        "seconds": {
            "stage1": round(t1 - t0, 3),
            "stage2": round(t2 - t1, 3),
            "fusion": round(t3 - t2, 3),
            "total": round(time.perf_counter() - started, 3),
        },
        "pacing": None if pacer is None else pacer.summary(),
        "options": asdict(opts),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
