"""Geometric consistency: keep depths that agree across neighbour views (GPU pair kernel)."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from gpu_mvs.gpu import Gpu
from gpu_mvs.patchmatch import relative_pose
from gpu_mvs.views import View

SHADERS = ("consistency.wgsl",)
PAIR_FMT = "IIII" + "f" * 22 + "II"  # struct Pair: 4 ints, 10 floats, R (9), t (3), col0, row0


@dataclass(frozen=True)
class ConsistencyOptions:
    max_px: float = 1.0  # reprojection error in pixels
    max_rel: float = 0.02  # relative depth disagreement
    min_support: int = 2  # consistent neighbours required


def pair_params(ref: View, nb: View) -> tuple:
    """Values of struct Pair for one reference / neighbour pair (see PAIR_FMT)."""
    rot, t = relative_pose(ref, nb)
    return (
        ref.width, ref.height, nb.width, nb.height,
        ref.k[0, 0], ref.k[1, 1], ref.k[0, 2], ref.k[1, 2],
        nb.k[0, 0], nb.k[1, 1], nb.k[0, 2], nb.k[1, 2],
        0.0, 0.0,
        *rot.ravel(), *t,
    )  # fmt: skip


def fuse_depths(
    gpu: Gpu,
    ref: View,
    ref_depth: np.ndarray,
    nbs: Sequence[tuple[View, np.ndarray]],
    opts: ConsistencyOptions = ConsistencyOptions(),
) -> np.ndarray:
    """Depth map of `ref` averaged over the neighbour depths that agree with it, else 0.

    `nbs` pairs each neighbour view with its stage-1 depth map (0 = no depth).
    """
    n_px = ref.width * ref.height
    flat_ref = gpu.buffer(np.asarray(ref_depth, np.float32).ravel())
    acc_sum = gpu.buffer(np.zeros(n_px, np.float32))
    acc_cnt = gpu.buffer(np.zeros(n_px, np.float32))
    for nb, nb_depth in nbs:
        params = pair_params(ref, nb)
        params = (*params[:12], opts.max_px, opts.max_rel, *params[14:])
        nb_buf = gpu.buffer(np.asarray(nb_depth, np.float32).ravel())
        bindings = [("read", flat_ref), ("read", nb_buf), ("rw", acc_sum), ("rw", acc_cnt)]

        def pack(col0: int, row0: int, params: tuple = params) -> bytes:
            return struct.pack("<" + PAIR_FMT, *params, col0, row0)

        gpu.run_tiled(SHADERS, "pair", pack, bindings, (ref.width, ref.height))
    total = gpu.read(acc_sum).astype(np.float64)
    count = gpu.read(acc_cnt).astype(np.float64)
    ref_flat = np.asarray(ref_depth, np.float64).ravel()
    keep = (count >= opts.min_support) & (ref_flat > 0)
    out = np.where(keep, (ref_flat + total) / (1.0 + count), 0.0)
    return out.reshape(ref.height, ref.width).astype(np.float32)
