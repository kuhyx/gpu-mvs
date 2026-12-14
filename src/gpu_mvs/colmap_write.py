"""Writers for COLMAP model files, text or binary (used by the synthetic data and tests)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from gpu_mvs.colmap_binary import CAMERA_MODELS
from gpu_mvs.colmap_types import Model


def _image_pose(image) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(image.qvec, float), np.asarray(image.tvec, float)


def write_text(model: Model, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "cameras.txt").open("w") as f:
        for cam in model.cameras.values():
            params = " ".join(repr(float(v)) for v in cam.params)
            f.write(f"{cam.camera_id} {cam.model} {cam.width} {cam.height} {params}\n")
    with (folder / "images.txt").open("w") as f:
        for img in model.images.values():
            q, t = _image_pose(img)
            f.write(
                f"{img.image_id} {' '.join(repr(float(v)) for v in q)} "
                f"{' '.join(repr(float(v)) for v in t)} {img.camera_id} {img.name}\n"
            )
            obs = " ".join(
                f"{float(x)!r} {float(y)!r} {int(pid)}"
                for (x, y), pid in zip(img.xys, img.point3d_ids, strict=True)
            )
            f.write(obs + "\n")
    with (folder / "points3D.txt").open("w") as f:
        for pt in model.points.values():
            xyz = " ".join(repr(float(v)) for v in pt.xyz)
            rgb = " ".join(str(int(v)) for v in pt.rgb)
            f.write(f"{pt.point3d_id} {xyz} {rgb} 0.0\n")


def write_binary(model: Model, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model_ids = {name: mid for mid, (name, _) in CAMERA_MODELS.items()}
    buf = bytearray(struct.pack("<Q", len(model.cameras)))
    for cam in model.cameras.values():
        buf += struct.pack("<iiQQ", cam.camera_id, model_ids[cam.model], cam.width, cam.height)
        buf += np.asarray(cam.params, "<f8").tobytes()
    (folder / "cameras.bin").write_bytes(bytes(buf))

    buf = bytearray(struct.pack("<Q", len(model.images)))
    for img in model.images.values():
        q, t = _image_pose(img)
        buf += (
            struct.pack("<i", img.image_id) + q.astype("<f8").tobytes() + t.astype("<f8").tobytes()
        )
        buf += struct.pack("<i", img.camera_id) + img.name.encode() + b"\x00"
        buf += struct.pack("<Q", len(img.xys))
        block = np.zeros(len(img.xys), dtype=np.dtype([("xy", "<f8", 2), ("pid", "<i8")]))
        block["xy"] = img.xys
        block["pid"] = img.point3d_ids
        buf += block.tobytes()
    (folder / "images.bin").write_bytes(bytes(buf))

    buf = bytearray(struct.pack("<Q", len(model.points)))
    for pt in model.points.values():
        buf += struct.pack("<Q", pt.point3d_id) + np.asarray(pt.xyz, "<f8").tobytes()
        buf += np.asarray(pt.rgb, np.uint8).tobytes() + struct.pack("<dQ", 0.0, 0)
    (folder / "points3D.bin").write_bytes(bytes(buf))
