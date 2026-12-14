import struct

import numpy as np
import pytest

from gpu_mvs.gpu import ADAPTER_ENV, Gpu, groups_for, list_adapters, load_shader, pick_adapter


def test_adapters_and_pick(gpu):
    names = [a["name"] for a in list_adapters()]
    assert names
    assert pick_adapter().info["device"] in names
    assert gpu.name in names


def test_unknown_adapter_hint_is_an_error(monkeypatch):
    with pytest.raises(RuntimeError, match="no Vulkan adapter"):
        pick_adapter("no-such-device-xyz")
    monkeypatch.setenv(ADAPTER_ENV, "no-such-device-xyz")
    with pytest.raises(RuntimeError, match="no-such-device-xyz"):
        pick_adapter()
    with pytest.raises(RuntimeError):
        Gpu("no-such-device-xyz")


def test_buffer_round_trip(gpu):
    data = np.arange(10, dtype=np.float32)
    assert np.array_equal(gpu.read(gpu.buffer(data)), data)
    assert gpu.read(gpu.empty(40), shape=(2, 5)).shape == (2, 5)
    assert gpu.empty(0).size == 4


def test_big_buffers_upload_in_chunks(gpu, monkeypatch):
    monkeypatch.setattr("gpu_mvs.gpu.UPLOAD_CHUNK", 16)
    data = np.arange(13, dtype=np.float32)  # 52 bytes: chunks of 16, 16, 16, 4
    assert np.array_equal(gpu.read(gpu.buffer(data)), data)
    odd = np.arange(7, dtype=np.uint8)  # padded to 8 bytes
    assert gpu.read(gpu.buffer(odd), np.uint8).tolist() == [0, 1, 2, 3, 4, 5, 6, 0]


def test_params_pack_little_endian(gpu):
    raw = gpu.read(gpu.params("If", 3, 1.5), np.uint8).tobytes()
    assert raw == struct.pack("<If", 3, 1.5)


def test_load_shader_concatenates_files():
    text = load_shader("common.wgsl", "consistency.wgsl")
    assert "fn rand01" in text and "fn pair" in text


def test_groups_for_rounds_up():
    assert groups_for(16, 16) == (1, 1, 1)
    assert groups_for(17, 1) == (2, 1, 1)


def test_without_a_hint_the_best_ranked_adapter_wins(monkeypatch):
    monkeypatch.delenv(ADAPTER_ENV, raising=False)
    ranks = {"DiscreteGPU": 0, "IntegratedGPU": 1, "VirtualGPU": 2, "CPU": 3}
    best = min(ranks.get(a["type"], 9) for a in list_adapters())
    assert ranks.get(pick_adapter().info["adapter_type"], 9) == best
