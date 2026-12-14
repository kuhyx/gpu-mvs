"""PatchMatch depth and normal estimation for one reference view, on the GPU.

Shaders: shaders/patchmatch.wgsl (init_state, sweep). Each sweep is a checkerboard half-pass:
parity 0 then 1, once per iteration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from gpu_mvs.gpu import WORKGROUP, Gpu, groups_for
from gpu_mvs.views import View

SHADERS = ("common.wgsl", "patchmatch.wgsl")
PARAMS_FMT = "IIIIffffffIIII"  # matches struct Params in patchmatch.wgsl
MAX_NEIGHBOURS = 16  # fixed-size cost array in shaders/patchmatch.wgsl


@dataclass(frozen=True)
class PatchOptions:
    radius: int = 3  # window half size: (2r+1)^2 pixels
    iterations: int = 3
    samples: int = 3  # random-search candidates per sweep
    seed: int = 1
    band_rows: int = 0  # rows per GPU job; 0 = whole image. Small bands keep the desktop smooth.


@dataclass
class DepthMaps:
    depth: np.ndarray  # (H, W) float32, camera depth along the ray (z)
    normal: np.ndarray  # (H, W, 3) float32, unit, camera frame, facing the camera
    cost: np.ndarray  # (H, W) float32, mean of (1 - NCC) over neighbours


def relative_pose(ref: View, nb: View) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) mapping reference camera coordinates to neighbour camera coordinates."""
    rot = nb.rot @ ref.rot.T
    return rot, nb.t - rot @ ref.t


def plane_homography_terms(ref: View, nb: View) -> np.ndarray:
    """12 floats: A = K_nb R K_ref^-1 (row-major 3x3) then b = K_nb t.

    The plane-induced homography of a reference pixel is H = A + b m^T / c (see the shader).
    """
    rot, t = relative_pose(ref, nb)
    a = nb.k @ rot @ np.linalg.inv(ref.k)
    b = nb.k @ t
    return np.concatenate([a.ravel(), b]).astype(np.float32)


def pack_neighbours(
    nbs: Sequence[View], grays: Sequence[np.ndarray], ref: View
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(meta u32 (4 per view), mat f32 (12 per view), images f32 concatenated)."""
    meta, offset = [], 0
    for view, gray in zip(nbs, grays, strict=True):
        meta += [offset, view.width, view.height, 0]
        offset += gray.size
    mat = np.concatenate([plane_homography_terms(ref, nb) for nb in nbs])
    return (
        np.array(meta, dtype=np.uint32),
        mat,
        np.concatenate([np.asarray(g, np.float32).ravel() for g in grays]),
    )


def run_view(
    gpu: Gpu,
    ref: View,
    nbs: Sequence[View],
    ref_gray: np.ndarray,
    nb_grays: Sequence[np.ndarray],
    depth_range: tuple[float, float],
    seeds: np.ndarray,
    opts: PatchOptions = PatchOptions(),
) -> DepthMaps:
    """Estimate depth, normal and cost for every pixel of `ref` against `nbs`."""
    if not nbs:
        raise ValueError(f"view {ref.name} has no neighbour views")
    if len(nbs) > MAX_NEIGHBOURS:
        raise ValueError(f"at most {MAX_NEIGHBOURS} neighbour views (got {len(nbs)})")
    meta, mat, nb_img = pack_neighbours(nbs, nb_grays, ref)
    dmin, dmax = depth_range
    n_px = ref.width * ref.height
    buffers = [
        gpu.buffer(np.asarray(ref_gray, np.float32).ravel()),
        gpu.buffer(nb_img),
        gpu.buffer(meta),
        gpu.buffer(mat),
        gpu.buffer(np.asarray(seeds, np.float32).ravel()),
        gpu.empty(4 * n_px),
        gpu.empty(12 * n_px),
        gpu.empty(4 * n_px),
    ]
    depth_buf, normal_buf, cost_buf = buffers[5:8]
    static = [("read", b) for b in buffers[:5]] + [
        ("rw", b) for b in (depth_buf, normal_buf, cost_buf)
    ]
    step = 0

    def params(parity: int, seed: int, row0: int) -> tuple[str, object]:
        values = (
            ref.width, ref.height, len(nbs), opts.radius,
            ref.k[0, 0], ref.k[1, 1], ref.k[0, 2], ref.k[1, 2],
            dmin, dmax, parity, opts.samples, seed, row0,
        )  # fmt: skip
        return ("read", gpu.params(PARAMS_FMT, *values))

    # A job covers whole workgroup tiles, so a band must be a whole number of tile rows, or
    # the rows past its end would run twice in one sweep.
    tile = WORKGROUP[1]
    band = -(-opts.band_rows // tile) * tile if opts.band_rows > 0 else ref.height

    def run(entry: str, parity: int) -> None:
        # Within one half sweep, pixels read only the other colour, so bands may run in any order.
        # All bands of a sweep share one seed, so banding does not change the result.
        nonlocal step
        step += 1
        seed = (opts.seed * 1000003 + step * 7919) & 0xFFFFFFFF
        for row0 in range(0, ref.height, band):
            rows = min(band, ref.height - row0)
            bindings = [params(parity, seed, row0), *static]
            gpu.dispatch(SHADERS, entry, bindings, groups_for(ref.width, rows))
            if opts.band_rows > 0:
                gpu.wait()

    run("init_state", 0)
    for _ in range(opts.iterations):
        for parity in (0, 1):
            run("sweep", parity)

    shape = (ref.height, ref.width)
    return DepthMaps(
        depth=gpu.read(depth_buf).reshape(shape),
        normal=gpu.read(normal_buf).reshape(*shape, 3),
        cost=gpu.read(cost_buf).reshape(shape),
    )
