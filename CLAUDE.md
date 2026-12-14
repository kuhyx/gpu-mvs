# gpu-mvs

Open-source GPU dense reconstruction (PatchMatch multi-view stereo) on Vulkan, via wgpu-py (WGSL).
Input: a COLMAP sparse model with undistorted images. Output: a fused coloured point cloud (PLY with normals).

## Commands

- run: `uv run gpu-mvs dense SPARSE_DIR IMAGE_DIR OUT_DIR`
- test: `uv run pytest -q`
- test-changed: `scripts/test_changed.sh`
- lint: `uv run ruff check src tests`
- coverage: `uv run pytest -q --cov=gpu_mvs --cov-report=lcov:coverage/lcov.info`
- coverage-gaps: `coverage-gaps coverage/lcov.info`

## Notes

- GPU tests need a Vulkan adapter. On the RTX 3090 (NVK) the default is used. Set `GPU_MVS_ADAPTER=llvmpipe` to run on the CPU Vulkan driver (CI does this).
- Design notes: `DOCS-design.md`. Benchmark: `README.md`.
- Never commit photos or other binary files; keep test data synthetic.
