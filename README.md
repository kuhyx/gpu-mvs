# `gpu-mvs` does the dense step of a 3D scan on the GPU

This tool runs PatchMatch on the GPU through Vulkan.
It needs no CUDA and no closed drivers.
NVK, the free Mesa driver, runs it on an RTX 3090.

COLMAP finds where each camera stood and a sparse set of points.
This tool reads that model and does the slow dense step on the GPU.
It writes one PLY file with a cloud of points.
Each point has a colour and a normal.
OpenMVS, Open3D, or MeshLab can turn that cloud into a mesh.

## You set it up with uv

You need Python `3.11+`, uv, and a Vulkan driver.
Mesa has four such drivers: NVK, RADV, ANV, and llvmpipe on the CPU.

```sh
git clone https://github.com/kuhyx/gpu-mvs && cd gpu-mvs
uv sync
uv run gpu-mvs info        # it lists each Vulkan adapter and the one it picks
```

## You run it on a COLMAP model

```sh
uv run gpu-mvs dense SPARSE_DIR IMAGE_DIR OUT_DIR
```

- `SPARSE_DIR` holds a COLMAP model with PINHOLE cameras, as `.bin` or `.txt` files.
- The `colmap image_undistorter` step writes such a model to `sparse/`.
- `IMAGE_DIR` holds the undistorted photos from that step, in `images/`.
- `OUT_DIR` gets `fused.ply`, the cloud of points.
- `OUT_DIR` also gets `summary.json` with the counts, the times, and the flags.
- `OUT_DIR` keeps the files of each step, so you can check each one.
- `cache/` holds the photos at work size.
- `stage1/` holds the depth and normal maps from PatchMatch.
- `depth/` holds the depth maps that pass the check.

These flags count the most:

- `--max-size 2000` sets the long side of each photo, and `0` keeps the full size.
- `--neighbours 5` sets the count of neighbour photos for each photo.
- `--iterations 3` sets the rounds of PatchMatch.
- `--stride 2` reads every other pixel of each patch; `1` reads all of them, which is slower.
- `--cost-max 0.5` drops weak points, and a low cap keeps few but sure points.
- `--min-views 2` sets the count of photos that must back each depth.
- By default each GPU step runs as one big job: fastest, but the screen may stutter meanwhile.
- `--paced` cuts each step into jobs of at most 2 ms (`--job-ms` sets another cap).
  The screen draws between two of those short jobs, so it stays smooth.
  The tool also waits between its jobs while other apps use the GPU.
  A paced run takes about 1.3 times as long, and gives the same maps to the bit.
- `--adapter NAME` or `GPU_MVS_ADAPTER` picks the GPU.
- `uv run gpu-mvs dense --help` lists all the flags.

OpenMVS can mesh the cloud with the cameras of its own `scene.mvs` file.
Each point lists the views that saw it, and `ReconstructMesh` reads those lists.

```sh
ReconstructMesh -i scene.mvs -p OUT_DIR/fused.ply -o mesh.ply
```

The `uv run gpu-mvs synth DIR` call writes a fake room with known depth.
The tests use that room.

## Four steps turn the photos into one cloud

1. Each photo picks the neighbour photos that share the most sparse points with it.
   It drops a pair when the angle is too small or too large.
2. PatchMatch on the GPU gives each pixel a depth and a normal.
   Each pixel gets a random first guess in the range of the sparse points.
   Then each pixel takes the best depth of the next pixels.
   It treats half the grid at a time, like the black squares of chess.
   Small random steps then try to beat each guess.
   The score checks a `7x7` patch with NCC in each neighbour photo.
   It takes the mean of the best half.
   So one blocked view can't spoil the score.
3. The GPU keeps a depth only when two neighbour depth maps match it.
4. A voxel grid joins the kept points of all photos into one cloud.

[DOCS-design.md](DOCS-design.md) holds the rest of the design.

## The benchmark checks the speed

| Scene | Input | Step | Time | Result |
| --- | --- | --- | --- | --- |
| Synthetic room (`gpu-mvs synth`) | 6 views, 320x240 | whole `dense` run, RTX 3090 (NVK) | about 1.5 s | all fused points within 2 cm of the true walls (median 0.16 cm) |
| Bathroom photos | 168 views, 12 MP, at 2000x1499 | `dense --paced` (2 ms GPU jobs), RTX 3090 (NVK) | 2 min 6 s | 3.59 M points from all 168 views |
| Bathroom photos | same input | `dense` with its defaults (whole-image GPU jobs; the screen may stutter) | 1 min 40 s | 3.59 M points from all 168 views |
| Bathroom photos | same input | `dense`, old defaults (8 rounds, full patches, one-by-one fusion) | 16 min 32 s | 3.59 M points from all 168 views |
| Bathroom photos | same input | OpenMVS `DensifyPointCloud --max-resolution 2000`, Ryzen 9 7900X3D, 24 threads | 30 min 45 s, then a crash | no cloud (segfault in the last step) |
| Bathroom cloud | 3.59 M points | OpenMVS `ReconstructMesh` on 2 CPU cores | 11 min 34 s | mesh of 1.05 M vertices, 2.10 M faces |

The PC ran other jobs at the same time: OpenMVS, a second `gpu-mvs` run, and a film.
That load slows the GPU runs a bit: alone, a view takes about 0.45 s, and here 0.49 s.
The paced 2 min 6 s split: 82 s PatchMatch, 21 s consistency, 17 s fusion, 6 s to decode the photos.
With the default whole-image jobs: 65 s PatchMatch, 11 s consistency, 15 s fusion, 9 s to decode the photos.

## Some scenes still beat the tool

- Plain white tiles give no texture to match.
  So the tool keeps few points there.
- Each view sees the shine on the tiles in a new spot.
  That fools the match.
- The tool reads only PINHOLE cameras, so undistort the photos with COLMAP first.

## These steps test the code

```sh
uv run pytest -q                       # it runs the tests on the GPU
GPU_MVS_ADAPTER=llvmpipe uv run pytest -q   # it runs the tests on the CPU
uv run ruff check src tests            # it checks the style
uv run pytest -q --cov=gpu_mvs --cov-branch # it checks that the tests reach each branch
```

The code has the MIT license.
