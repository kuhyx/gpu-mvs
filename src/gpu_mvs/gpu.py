"""Vulkan compute through wgpu-py: adapter choice, buffers, pipelines, dispatch.

Adapter choice: the first Vulkan adapter whose name contains GPU_MVS_ADAPTER (if set),
otherwise a discrete GPU, then an integrated one, then the CPU driver (llvmpipe, lavapipe).

Every buffer is a storage buffer. Parameters are passed as a small storage buffer holding one
WGSL struct made only of 4-byte scalars, so no uniform-buffer alignment rules apply.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Callable, Sequence
from importlib import resources
from typing import Any

import numpy as np
import wgpu

from gpu_mvs.pace import Pacer, layout

ADAPTER_ENV = "GPU_MVS_ADAPTER"
WORKGROUP = (16, 16, 1)
_RANK = {"DiscreteGPU": 0, "IntegratedGPU": 1, "VirtualGPU": 2, "CPU": 3}
_KIND_TYPE = {"read": "read-only-storage", "rw": "storage"}
UPLOAD_CHUNK = 8 << 20  # bytes per upload step (Gpu.buffer)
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
    """One device plus caches of shader modules and compute pipelines.

    With a `pacer`, the long stages split their work into short jobs and yield the GPU to other
    programs (see pace.py); without one, they send whole-image jobs back to back.
    """

    def __init__(self, hint: str | None = None, pacer: Pacer | None = None) -> None:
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
        self._probe_buf: Any = None
        self._align: int = adapter.limits["min-storage-buffer-offset-alignment"]
        self.pacer = pacer
        if pacer is not None:
            pacer.probe = self.probe

    def buffer(self, data: np.ndarray) -> Any:
        """A storage buffer holding the bytes of `data`, uploaded UPLOAD_CHUNK bytes at a time.

        An upload passes through memory the CPU can write. On a GPU without resizable BAR
        (RTX 3090: a 256 MB window) whole images at once, in two processes, used up that window
        and NVK killed a process with SIGBUS. One chunk in flight at a time keeps the use small.
        """
        raw = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
        raw = np.concatenate([raw, np.zeros(-raw.size % 4, np.uint8)])  # writes: 4-byte multiples
        buf = self.device.create_buffer(size=max(4, raw.size), usage=_USAGE)
        queue = self.device.queue
        for start in range(0, raw.size, UPLOAD_CHUNK):
            if start:
                queue.submit([])  # sends the previous chunk; its staging memory is freed
                self.wait()
            queue.write_buffer(buf, start, raw[start : start + UPLOAD_CHUNK])
        return buf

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
        or "rw" (read-write storage). A (buffer, offset, size) tuple binds part of a buffer.
        `groups` is the number of workgroups per axis.
        """
        kinds = tuple(kind for kind, _ in bindings)
        pipe, layout = self._pipeline(shaders, entry, kinds)
        bind_group = self.device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": i, "resource": _resource(buf)} for i, (_, buf) in enumerate(bindings)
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

    def probe(self) -> None:
        """Run a one-thread job and wait for it: it waits behind other programs' GPU work."""
        if self._probe_buf is None:
            self._probe_buf = self.empty(4)
        self.dispatch(("probe.wgsl",), "probe", [("rw", self._probe_buf)], (1, 1, 1))
        self.wait()

    def run_tiled(
        self,
        shaders: tuple[str, ...],
        entry: str,
        params_for: Callable[[int, int], bytes],
        bindings: Sequence[tuple[str, Any]],
        size: tuple[int, int],
        band_rows: int = 0,
    ) -> None:
        """Run `entry` over a width x height image as one or more jobs.

        `params_for(col0, row0)` packs the parameters (binding 0) of the job whose first pixel is
        there; `bindings` follow it. All jobs' parameters go into one buffer, each job binding its
        slice: creating a mapped buffer per job is slow, and NVK has crashed (SIGBUS) in buffer
        creation while another process set up its own GPU work.

        `band_rows` > 0 sends fixed full-width bands. Else, with a pacer, the pacer sizes the jobs
        and yields the GPU (pace.py); without one, the whole image is one job.
        """
        width, height = size
        tw, th = WORKGROUP[0], WORKGROUP[1]
        if band_rows > 0:
            rows = -(-band_rows // th) * th  # whole tile rows, or rows past a band would run twice
            blocks = [(0, y, width, min(rows, height - y)) for y in range(0, height, rows)]
        elif self.pacer is None:
            blocks = [(0, 0, width, height)]
        else:
            blocks = layout(width, height, self.pacer.tiles(entry), (tw, th))
        packed = [params_for(col0, row0) for col0, row0, _, _ in blocks]
        length = len(packed[0])
        stride = -(-length // self._align) * self._align
        data = b"".join(p.ljust(stride, b"\0") for p in packed)
        params = self.buffer(np.frombuffer(data, dtype=np.uint8))

        def job(i: int) -> None:
            _, _, w, h = blocks[i]
            slot = ("read", (params, i * stride, length))
            self.dispatch(shaders, entry, [slot, *bindings], groups_for(w, h))

        if self.pacer is None or band_rows > 0:
            for i in range(len(blocks)):
                job(i)
                if band_rows > 0:
                    self.wait()
            return
        per_wait = self.pacer.per_wait()
        total = 0.0
        self.pacer.begin()
        for i in range(len(blocks)):
            job(i)
            if (i + 1) % per_wait == 0 or i + 1 == len(blocks):
                total += self.pacer.settle(self.wait)
        self.pacer.resize(entry, total / len(blocks))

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


def _resource(buf: Any) -> dict[str, Any]:
    if isinstance(buf, tuple):
        whole, offset, size = buf
        return {"buffer": whole, "offset": offset, "size": size}
    return {"buffer": buf, "offset": 0, "size": buf.size}


def groups_for(width: int, height: int) -> tuple[int, int, int]:
    """Workgroup counts covering a width x height image with WORKGROUP tiles."""
    return (-(-width // WORKGROUP[0]), -(-height // WORKGROUP[1]), 1)
