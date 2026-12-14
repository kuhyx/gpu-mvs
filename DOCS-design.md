# This doc shows how `gpu-mvs` works

[This page](README.md) shows how to run the tool.
This doc shows the parts of the code and the math in them.

## The tool picks wgpu for the GPU

The WGSL files in `src/gpu_mvs/shaders/` hold the GPU code.
The wgpu tool sends that code to Vulkan.
So the tool needs no CUDA, and it runs on NVK.
The same code runs on llvmpipe, so CI can test it with no GPU.
`gpu.py` picks the adapter, makes the buffers, and runs each step.
`GPU_MVS_ADAPTER` or `--adapter` picks an adapter by a part of its name.
With no hint, the tool takes the best GPU that Vulkan lists.

## Each file has one job

| File | Job |
| --- | --- |
| `colmap.py`, `colmap_binary.py`, `colmap_text.py`, `colmap_types.py` | read a COLMAP model |
| `colmap_write.py` | write a COLMAP model as text (for tests) |
| `views.py` | scale each camera to the work size |
| `images.py` | load, scale, and cache the photos |
| `neighbours.py` | pick neighbour views, depth ranges, and seeds |
| `patchmatch.py`, `shaders/patchmatch.wgsl` | PatchMatch on the GPU |
| `consistency.py`, `shaders/consistency.wgsl` | check each depth map with its neighbours |
| `fusion.py` | merge the depth maps on a voxel grid |
| `ply.py` | write the PLY file |
| `pace.py`, `gpu.py` | split GPU work into short jobs, and yield the GPU to other apps |
| `pipeline.py` | run all steps and write `summary.json` |
| `synthetic.py` | draw a fake room with known depth |
| `cli.py` | the `gpu-mvs` command |

## The first step picks the neighbours

`neighbours.py` counts the sparse points that each pair of views shares.
Both views must see a shared point at a fair angle.
Each pair needs an angle from `2°` to `60°` at the point.
Each view then takes up to five views with the most shared points.
A pair needs `12` shared points to count as strong.
A view with no strong pair still takes its best weak pairs.
The sparse points of a view and its neighbours set its depth range.
The sparse points of the view also give the first depth of some pixels.

## The second step runs PatchMatch on the GPU

Each pixel holds one plane in the frame of its camera.
The plane has a depth and a normal.
Chance picks the first depth, so that `1/z` spreads flat in the range.
The first guess takes the depth of a sparse point in the pixel.

This math gives the cost of a plane.
The plane maps a `7x7` patch of the photo into each neighbour photo.
The code takes `1 - NCC` of the two patches for each neighbour.
It sorts these costs and takes the mean of the best half.
A neighbour that can't see the patch adds a cost of `1`.
So one view can't spoil the score of a wall that it can't see.

Each round runs two half sweeps, like the black and white squares of chess.
A pixel in one half reads only the other half.
So no two threads write the same spot.
Each pixel tries the planes of its four next pixels.
Then it tries random small steps from its best plane.
Each new step takes half the size of the last.
The default run does three rounds, with two random steps per pixel.
It reads every other pixel of each `7x7` patch, so 16 of its 49 pixels (`--stride 2`).
That makes a view about eight times as fast as eight rounds of full patches.
The depths then differ by a median 0.6% from that slow run.
Each half sweep starts one thread per pixel of its colour, so its jobs span half the width.
With one thread per pixel, half the threads of each group of 32 did nothing.
The maps stay the same to the bit.

`pipeline.py` drops each depth with a cost past `--cost-max`.
It saves the depth and the normal maps in `stage1/`.
While the GPU works on a view, a thread reads the photos of the next view and saves the last maps.
The GPU waited for that CPU work before: about 0.3 s per view.
Four threads decode the photos at the start.

## Short GPU jobs keep the desktop smooth

The GPU can't pause a job, so the screen waits for each job to end.
One whole half sweep of a 2000 px photo takes about 190 ms on the RTX 3090.
So the screen would wait that long, and drop to about six frames a second.

`pace.py` splits each GPU step into blocks of 16 by 16 pixel tiles.
With `--paced`, each job runs one block, and a job may take at most `--job-ms` (2 ms).
By default each step is one job: the run is about 1.3 times as fast, and the screen may stutter.
A job never takes less than about 1 ms, even for one tile.
And up to about 100 tiles take no more time than one, since the GPU runs them side by side.
So the tool can't guess the time of a bigger job; it tries it.
After each pass, a block that fit the cap doubles, and a block too long halves.
The halved size then stays the cap for 64 passes.
At 2000 px, a block of 64 tiles takes about 1.7 ms.

The tool sends jobs in batches of about 16 ms of work, then waits for the GPU.
Between two of those jobs, the GPU runs the work of other apps.
A frame of the screen then waits about 1.5 ms, and 2.5 ms in the worst 5%.

Every 20 ms the tool times a probe: a job of one thread.
On a free GPU the probe takes about 0.2 ms.
A video player or the desktop makes it wait behind their short jobs, often over 1 ms.
Those apps stay smooth anyway, since our jobs are short.
So the GPU counts as busy only when a probe takes 2 ms more than the fastest probe so far.
Then another app held the GPU for longer than one of our jobs, as a game does.
With 1 ms as the line, mpv and a chat app made the tool sleep 457 s of a 13 min run.
Then the tool sleeps after each batch, up to four times the batch's time.
The sleep halves for each second in which the GPU stays free.
A pass that met a busy GPU doesn't change the block size.

The jobs of a half sweep share one seed, so they give the same maps as one big job.
The tests check that.
With the old eight rounds and full patches, a paced view took about 5 s, and a greedy one 3.2 s.

Each step puts the settings of all its jobs in one buffer.
`Gpu.buffer` uploads big arrays in 8 MB chunks.
The RTX 3090 here lets the CPU write to only 256 MB of its memory at once.
Two runs that uploaded whole photos at once used up that space, and NVK killed one of them.

## The third step checks each depth map

`shaders/consistency.wgsl` takes each pixel of a view and its depth.
It casts that point into each neighbour view and reads the depth there.
Then it casts the point back into the first view.
A neighbour backs the depth when the point lands at most one pixel off.
Each pair must also hold its depth gap to `2%` or less.
The tool keeps a depth only when two neighbours back it.
The tool writes the kept depths to `depth/`.

## The fourth step joins the points into one cloud

`fusion.py` turns each kept depth into a 3D point.
Each view first sums its points per voxel, with one sort.
Four threads load and sum the views side by side.
Then one sort puts all the views' voxels in order, and one pass sums each voxel.
Four threads share that merge, each one range of voxel keys.
The number of views that saw a voxel is its number of rows.
Merging the grid again for each view, or in batches, took over a minute on the bathroom.
The size of one pixel at the mid depth sets the voxel size.
Each voxel spans two such pixels.
Each voxel sums the points, the normals, and the colours that fall in it.
It keeps the mean of each one.
The tool drops each voxel with points from less than two views.
Each voxel also keeps the list of views that saw it.
`ply.py` then writes the cloud to `fused.ply`.
Each point holds that list as `view_indices`, the field that OpenMVS reads.
OpenMVS `ReconstructMesh` needs those lists, or it fails.

## The tests use a fake room

`synthetic.py` draws a room with known walls, cameras, and depth.
The tests run the whole tool on that room on the GPU.
They check that each point lands near a true wall.
CI runs the same tests on llvmpipe.
The tests reach each branch of the code.
