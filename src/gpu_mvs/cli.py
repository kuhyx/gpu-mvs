"""Command line: `gpu-mvs info`, `synth` (test data) and `dense` (reconstruction)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from gpu_mvs.consistency import ConsistencyOptions
from gpu_mvs.fusion import FusionOptions
from gpu_mvs.gpu import ADAPTER_ENV, list_adapters, pick_adapter
from gpu_mvs.patchmatch import PatchOptions
from gpu_mvs.pipeline import DenseOptions, run_dense
from gpu_mvs.synthetic import make_dataset, write_dataset

JOB_MS = 2.0  # --paced GPU job length on a free GPU: the desktop draws between jobs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpu-mvs", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("info", help="list the Vulkan adapters and the one that would be used")

    synth = commands.add_parser("synth", help="write a synthetic room: sparse model, images, depth")
    synth.add_argument("folder", type=Path)
    synth.add_argument("--views", type=int, default=8)
    synth.add_argument("--width", type=int, default=320)
    synth.add_argument("--height", type=int, default=240)
    synth.add_argument("--points", type=int, default=6000, help="sparse points to draw")
    synth.add_argument("--seed", type=int, default=0)

    dense = commands.add_parser(
        "dense", help="PatchMatch + consistency + fusion into a point cloud"
    )
    dense.add_argument("sparse", type=Path, help="COLMAP sparse model folder (PINHOLE cameras)")
    dense.add_argument("images", type=Path, help="undistorted images named as in the model")
    dense.add_argument("out", type=Path, help="output folder")
    dense.add_argument("--max-size", type=int, default=2000, help="longest side; 0 keeps full size")
    dense.add_argument("--neighbours", type=int, default=5)
    dense.add_argument("--iterations", type=int, default=3, help="PatchMatch iterations")
    dense.add_argument("--samples", type=int, default=2, help="random-search samples per sweep")
    dense.add_argument(
        "--stride", type=int, default=2, help="match every n-th pixel of each 7x7 window"
    )
    dense.add_argument(
        "--paced",
        action="store_true",
        help=f"short GPU jobs ({JOB_MS:g} ms) that yield to other programs: the desktop stays "
        "smooth, the run takes about 1.3x as long (default: whole-image jobs, same result)",
    )
    dense.add_argument(
        "--job-ms", type=float, default=None, help="paced GPU job length in ms (implies --paced)"
    )
    dense.add_argument("--cost-max", type=float, default=0.5)
    dense.add_argument("--voxel-scale", type=float, default=2.0)
    dense.add_argument("--min-views", type=int, default=2)
    dense.add_argument(
        "--adapter",
        default=None,
        help=f"part of the adapter name (default: ${ADAPTER_ENV}, else the best GPU)",
    )
    dense.add_argument("--quiet", action="store_true", help="no progress lines")
    return parser


def dense_options(args: argparse.Namespace) -> DenseOptions:
    return DenseOptions(
        max_size=args.max_size or None,
        neighbours=args.neighbours,
        cost_max=args.cost_max,
        patch=PatchOptions(iterations=args.iterations, samples=args.samples, stride=args.stride),
        consistency=ConsistencyOptions(),
        fusion=FusionOptions(voxel_scale=args.voxel_scale, min_views=args.min_views),
        adapter=args.adapter,
        job_ms=args.job_ms if args.job_ms is not None else (JOB_MS if args.paced else None),
    )


def _info() -> int:
    for adapter in list_adapters():
        print(f"{adapter['name']} ({adapter['type']}, {adapter['backend']})")
    print(f"selected: {pick_adapter().info['device']}")
    return 0


def _synth(args: argparse.Namespace) -> int:
    ds = make_dataset(args.views, args.width, args.height, args.points, args.seed)
    write_dataset(ds, args.folder)
    print(f"wrote {len(ds.model.images)} views and {len(ds.model.points)} points to {args.folder}")
    return 0


def _dense(args: argparse.Namespace) -> int:
    def log(message: str) -> None:
        if not args.quiet:
            print(message, file=sys.stderr)

    summary = run_dense(args.sparse, args.images, args.out, dense_options(args), log)
    print(
        f"{summary['points']} points from {summary['fused_views']} views in "
        f"{summary['seconds']['total']} s -> {Path(args.out) / 'fused.ply'}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "info":
        return _info()
    if args.command == "synth":
        return _synth(args)
    return _dense(args)
