"""Vulkan compute through wgpu-py: adapter choice, buffers, pipelines, dispatch.

Adapter choice: the first Vulkan adapter whose name contains GPU_MVS_ADAPTER (if set),
otherwise a discrete GPU, then an integrated one, then the CPU driver (llvmpipe, lavapipe).

Every buffer is a storage buffer. Parameters are passed as a small storage buffer holding one
WGSL struct made only of 4-byte scalars, so no uniform-buffer alignment rules apply.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Sequence
from importlib import resources
from typing import Any

import numpy as np
import wgpu

ADAPTER_ENV = "GPU_MVS_ADAPTER"
WORKGROUP = (16, 16, 1)
_RANK = {"DiscreteGPU": 0, "IntegratedGPU": 1, "VirtualGPU": 2, "CPU": 3}
_KIND_TYPE = {"read": "read-only-storage", "rw": "storage"}
_USAGE = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST


def _vulkan_adapters() -> list[Any]:
    return [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info.get("backend_type") == "Vulkan"]


def list_adapters() -> list[dict[str, str]]:
    """Vulkan adapters as dicts with name, type and backend."""
    return [
        {"name": a.info["device"], "type": a.info["adapter_type"], "backend": "Vulkan"}
        for a in _vulkan_adapters()
    ]


def pick_adapter(hint: str | None = None) -> Any:
    """The Vulkan adapter to use (see the module docstring)."""
    hint = hint or os.environ.get(ADAPTER_ENV) or ""
    adapters = _vulkan_adapters()
    if hint:
        adapters = [a for a in adapters if hint.lower() in a.info["device"].lower()]
    if not adapters:
        raise RuntimeError(f"no Vulkan adapter matches {hint!r}; see `gpu-mvs info`")
    adapters.sort(key=lambda a: _RANK.get(a.info["adapter_type"], 9))
    return adapters[0]


def load_shader(*names: str) -> str:
    """WGSL source: the named files from the package's shaders/ folder, concatenated."""
    folder = resources.files("gpu_mvs") / "shaders"
    return "\n".join((folder / name).read_text() for name in names)


class Gpu:
    """One device plus caches of shader modules and compute pipelines."""

    def __init__(self, hint: str | None = None) -> None:
        adapter = pick_adapter(hint)
        limits = adapter.limits
        self.device = adapter.request_device_sync(
            required_limits={
                "max-storage-buffer-binding-size": limits["max-storage-buffer-binding-size"],
                "max-buffer-size": limits["max-buffer-size"],
            }
        )
        self.name: str = adapter.info["device"]
        self._modules: dict[tuple[str, ...], Any] = {}
        self._pipelines: dict[tuple, tuple[Any, Any]] = {}

    def buffer(self, data: np.ndarray) -> Any:
        """A storage buffer holding the bytes of `data`."""
        return self.device.create_buffer_with_data(data=np.ascontiguousarray(data), usage=_USAGE)

    def empty(self, nbytes: int) -> Any:
        """A zero-filled storage buffer of `nbytes` bytes (at least 4)."""
        return self.device.create_buffer(size=max(4, int(nbytes)), usage=_USAGE)

    def params(self, fmt: str, *values: float | int) -> Any:
        """A parameter buffer: the values packed little-endian with struct format `fmt`."""
        return self.buffer(np.frombuffer(struct.pack("<" + fmt, *values), dtype=np.uint8))

    def read(
        self, buf: Any, dtype: type = np.float32, shape: Sequence[int] | None = None
    ) -> np.ndarray:
        """Copy a buffer back to the CPU as a numpy array."""
        out = np.frombuffer(self.device.queue.read_buffer(buf), dtype=dtype).copy()
        return out if shape is None else out.reshape(shape)

    def dispatch(
        self,
        shaders: tuple[str, ...],
        entry: str,
        bindings: Sequence[tuple[str, Any]],
        groups: tuple[int, int, int],
    ) -> None:
        """Run one compute entry point and wait until it has been submitted.

        `bindings` lists (kind, buffer) in binding order; kind is "read" (read-only storage)
        or "rw" (read-write storage). `groups` is the number of workgroups per axis.
        """
        kinds = tuple(kind for kind, _ in bindings)
        pipe, layout = self._pipeline(shaders, entry, kinds)
        bind_group = self.device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": i, "resource": {"buffer": buf, "offset": 0, "size": buf.size}}
                for i, (_, buf) in enumerate(bindings)
            ],
        )
        enc = self.device.create_command_encoder()
        compute_pass = enc.begin_compute_pass()
        compute_pass.set_pipeline(pipe)
        compute_pass.set_bind_group(0, bind_group)
        compute_pass.dispatch_workgroups(*groups)
        compute_pass.end()
        self.device.queue.submit([enc.finish()])

    def wait(self) -> None:
        """Block until the GPU has finished all submitted work."""
        self.device.queue.on_submitted_work_done_sync()

    def _module(self, shaders: tuple[str, ...]) -> Any:
        if shaders not in self._modules:
            self._modules[shaders] = self.device.create_shader_module(code=load_shader(*shaders))
        return self._modules[shaders]

    def _pipeline(self, shaders: tuple[str, ...], entry: str, kinds: tuple[str, ...]) -> tuple:
        key = (shaders, entry, kinds)
        if key not in self._pipelines:
            dev = self.device
            layout = dev.create_bind_group_layout(
                entries=[
                    {
                        "binding": i,
                        "visibility": wgpu.ShaderStage.COMPUTE,
                        "buffer": {"type": _KIND_TYPE[kind]},
                    }
                    for i, kind in enumerate(kinds)
                ]
            )
            pipe = dev.create_compute_pipeline(
                layout=dev.create_pipeline_layout(bind_group_layouts=[layout]),
                compute={"module": self._module(shaders), "entry_point": entry},
            )
            self._pipelines[key] = (pipe, layout)
        return self._pipelines[key]


def groups_for(width: int, height: int) -> tuple[int, int, int]:
    """Workgroup counts covering a width x height image with WORKGROUP tiles."""
    return (-(-width // WORKGROUP[0]), -(-height // WORKGROUP[1]), 1)
