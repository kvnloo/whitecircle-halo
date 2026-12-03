"""Tests for startup config/JSON caches (isolation, stat invalidation, and monkeypatch bypass)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import AutoConfig, PretrainedConfig

import halo.model_loading.lazy_safetensors.materialization as mat
from halo.checkpoint.reading import read_checkpoint_config, read_checkpoint_index
from halo.model_loading.lazy_safetensors.materialization import (
    SafetensorsWeightLoader,
    WeightAction,
    WeightPlan,
    _partition_prefetch_windows,
    _plan_cuda_prefetch,
)
from halo.model_loading.model_preparation import _auto_config_cache, load_cached_auto_config


def test_load_cached_auto_config_isolates_copies_and_invalidates_on_edit(tmp_path: Path, monkeypatch) -> None:
    """Cached configs must return fresh deep copies and re-read when local config.json changes."""
    cfg_dir = tmp_path / "ckpt"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.json"
    cfg_path.write_text(json.dumps({"model_type": "qwen2", "hidden_size": 64}), encoding="utf-8")

    monkeypatch.setattr(
        "halo.model_loading.model_preparation._ORIG_AUTO_CONFIG_FROM_PRETRAINED",
        AutoConfig.from_pretrained,
    )
    calls = 0

    def fake_from_pretrained(path: str, **_kwargs) -> PretrainedConfig:
        nonlocal calls
        calls += 1
        data = json.loads(Path(path, "config.json").read_text(encoding="utf-8"))
        return PretrainedConfig(**data)

    _auto_config_cache.clear()
    try:
        with patch.object(AutoConfig, "from_pretrained", side_effect=fake_from_pretrained) as mocked:
            # Make _ORIG match the mock to exercise cache hits, isolation, and stat invalidation.
            monkeypatch.setattr(
                "halo.model_loading.model_preparation._ORIG_AUTO_CONFIG_FROM_PRETRAINED",
                mocked,
            )
            first = load_cached_auto_config(str(cfg_dir))
            first.hidden_size = 999
            second = load_cached_auto_config(str(cfg_dir))
            assert second.hidden_size == 64
            assert calls == 1

            cfg_path.write_text(json.dumps({"model_type": "qwen2", "hidden_size": 128}), encoding="utf-8")
            third = load_cached_auto_config(str(cfg_dir))
            assert third.hidden_size == 128
            assert calls == 2
    finally:
        _auto_config_cache.clear()


def test_load_cached_auto_config_bypasses_cache_when_patched(tmp_path: Path) -> None:
    """Patching AutoConfig.from_pretrained without updating _ORIG bypasses the cache."""
    cfg_dir = tmp_path / "ckpt"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")

    _auto_config_cache.clear()
    try:
        sentinel = PretrainedConfig(hidden_size=42)
        with patch.object(AutoConfig, "from_pretrained", return_value=sentinel) as mocked:
            got = load_cached_auto_config(str(cfg_dir))
            assert got is sentinel
            mocked.assert_called_once()
    finally:
        _auto_config_cache.clear()


def test_checkpoint_json_cache_isolates_and_invalidates(tmp_path: Path) -> None:
    """read_checkpoint_config / read_checkpoint_index return fresh dicts and invalidate on file change."""
    cfg_path = tmp_path / "config.json"
    idx_path = tmp_path / "model.safetensors.index.json"
    cfg_path.write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")
    idx_path.write_text(json.dumps({"weight_map": {"w": "s0.safetensors"}}), encoding="utf-8")

    with patch("halo.checkpoint.reading.json.load", wraps=json.load) as load_spy:
        c1 = read_checkpoint_config(str(tmp_path))
        assert c1 == {"hidden_size": 16}
        c1["hidden_size"] = 0
        c2 = read_checkpoint_config(str(tmp_path))
        assert c2 == {"hidden_size": 16}
        assert load_spy.call_count == 1

        cfg_path.write_text(json.dumps({"hidden_size": 32, "vocab_size": 100}), encoding="utf-8")
        c3 = read_checkpoint_config(str(tmp_path))
        assert c3 == {"hidden_size": 32, "vocab_size": 100}
        assert load_spy.call_count == 2

        i1 = read_checkpoint_index(str(tmp_path))
        i1["weight_map"]["extra"] = "bad"
        i2 = read_checkpoint_index(str(tmp_path))
        assert i2 == {"weight_map": {"w": "s0.safetensors"}}
        assert load_spy.call_count == 3

    with pytest.raises(FileNotFoundError):
        read_checkpoint_config(str(tmp_path), filename="missing.json")
    assert read_checkpoint_config(str(tmp_path), filename="missing.json", missing_ok=True) is None


def test_bounded_cuda_prefetch_limits_peak_unassigned_memory_and_matches_values(tmp_path: Path, monkeypatch) -> None:
    """Streaming CUDA prefetch bounds simultaneous unassigned GPU tensors/bytes and preserves exact weights."""
    n_layers = 10
    expected = {f"w{i}": torch.arange(i * 1024, (i + 1) * 1024, dtype=torch.float32) for i in range(n_layers)}
    shard_name = "model.safetensors"
    save_file(expected, str(tmp_path / shard_name))
    weight_map = dict.fromkeys(expected, shard_name)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for i in range(n_layers):
                setattr(self, f"w{i}", nn.Parameter(torch.empty(1024, dtype=torch.float32, device="meta")))

    plans = [
        WeightPlan(action=WeightAction.REPLICATE, shard_file=shard_name, disk_key=f"w{i}", model_key=f"w{i}")
        for i in range(n_layers)
    ]

    # Each float32[1024] tensor is 4096 bytes -> 10 tensors = 40960 bytes total.
    # Cap window at 3 tensors and 12288 bytes -> requires 4 streaming windows.
    monkeypatch.setattr(mat, "_PINNED_PREFETCH_MIN_BYTES", 8192)
    monkeypatch.setattr(mat, "_PINNED_PREFETCH_WINDOW_TENSORS", 3)
    monkeypatch.setattr(mat, "_PINNED_PREFETCH_WINDOW_BYTES", 12288)
    monkeypatch.setattr(mat, "_PINNED_CHUNK_BYTES", 8192)
    monkeypatch.setattr(mat, "_PINNED_SLOTS", 2)
    monkeypatch.setattr(mat, "_PINNED_WORKERS", 2)

    entries = _plan_cuda_prefetch(str(tmp_path), weight_map, plans)
    assert entries is not None
    windows = _partition_prefetch_windows(
        plans,
        entries,
        max_window_bytes=12288,
        max_window_tensors=3,
    )
    assert len(windows) == 4
    assert all(len(rkeys) <= 3 for _, rkeys, _ in windows)

    peak_window_tensors = 0
    peak_window_bytes = 0
    orig_fetch_window = mat._PinnedCudaPrefetcher.fetch_window

    def _tracking_fetch_window(self, window_rkeys):
        nonlocal peak_window_tensors, peak_window_bytes
        res = orig_fetch_window(self, window_rkeys)
        peak_window_tensors = max(peak_window_tensors, len(res))
        peak_window_bytes = max(peak_window_bytes, sum(t.numel() * t.element_size() for t in res.values()))
        return res

    class _FakeStream:
        def synchronize(self) -> None:
            pass

    class _FakeEvent:
        def record(self, _stream=None) -> None:
            pass

        def synchronize(self) -> None:
            pass

    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        if isinstance(kwargs.get("device"), str) and kwargs["device"].startswith("cuda"):
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    model = _ToyModel()
    loader = SafetensorsWeightLoader(str(tmp_path), weight_map, device="cuda:0")

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        patch.object(torch.cuda, "Event", side_effect=_FakeEvent),
        patch.object(mat.torch, "empty", side_effect=_cpu_empty),
        patch.object(mat._PinnedCudaPrefetcher, "fetch_window", _tracking_fetch_window),
        patch.object(loader, "_handle", return_value=None),
    ):
        loader.load_into_model(model, plans)

    assert peak_window_tensors <= 3
    assert peak_window_bytes <= 12288
    for i in range(n_layers):
        loaded = getattr(model, f"w{i}")
        assert torch.equal(loaded.detach(), expected[f"w{i}"])


def test_oversized_single_plan_routes_to_direct_reader_without_exceeding_cap(tmp_path: Path, monkeypatch) -> None:
    """A single plan exceeding the byte or tensor cap must use direct self._read rather than bypassing the window cap."""
    expected = {
        "small0": torch.arange(0, 1024, dtype=torch.float32),  # 4096 B
        "big": torch.arange(0, 8192, dtype=torch.float32),  # 32768 B (> 12288 B cap)
        "small1": torch.arange(1024, 2048, dtype=torch.float32),  # 4096 B
    }
    shard_name = "model.safetensors"
    save_file(expected, str(tmp_path / shard_name))
    weight_map = dict.fromkeys(expected, shard_name)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.small0 = nn.Parameter(torch.empty(1024, dtype=torch.float32, device="meta"))
            self.big = nn.Parameter(torch.empty(8192, dtype=torch.float32, device="meta"))
            self.small1 = nn.Parameter(torch.empty(1024, dtype=torch.float32, device="meta"))

    plans = [
        WeightPlan(action=WeightAction.REPLICATE, shard_file=shard_name, disk_key=k, model_key=k)
        for k in ("small0", "big", "small1")
    ]

    monkeypatch.setattr(mat, "_PINNED_PREFETCH_MIN_BYTES", 4096)
    monkeypatch.setattr(mat, "_PINNED_PREFETCH_WINDOW_TENSORS", 4)
    monkeypatch.setattr(mat, "_PINNED_PREFETCH_WINDOW_BYTES", 12288)
    monkeypatch.setattr(mat, "_PINNED_CHUNK_BYTES", 8192)
    monkeypatch.setattr(mat, "_PINNED_SLOTS", 2)
    monkeypatch.setattr(mat, "_PINNED_WORKERS", 2)

    entries = _plan_cuda_prefetch(str(tmp_path), weight_map, plans)
    assert entries is not None
    windows = _partition_prefetch_windows(plans, entries, max_window_bytes=12288, max_window_tensors=4)
    assert len(windows) == 3
    assert [p.model_key for p in windows[0][0]] == ["small0"] and len(windows[0][1]) == 1
    assert [p.model_key for p in windows[1][0]] == ["big"] and windows[1][1] == []
    assert [p.model_key for p in windows[2][0]] == ["small1"] and len(windows[2][1]) == 1

    direct_reads: list[str] = []
    prefetched_keys: list[str] = []
    orig_fetch_window = mat._PinnedCudaPrefetcher.fetch_window

    def _tracking_fetch_window(self, window_rkeys):
        prefetched_keys.extend(rk[0] for rk in window_rkeys)
        return orig_fetch_window(self, window_rkeys)

    class _FakeStream:
        def synchronize(self) -> None:
            pass

    class _FakeEvent:
        def record(self, _stream=None) -> None:
            pass

        def synchronize(self) -> None:
            pass

    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        if isinstance(kwargs.get("device"), str) and kwargs["device"].startswith("cuda"):
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    model = _ToyModel()
    loader = SafetensorsWeightLoader(str(tmp_path), weight_map, device="cuda:0")

    def _direct_read(disk_key: str, _plan: WeightPlan) -> torch.Tensor:
        direct_reads.append(disk_key)
        return expected[disk_key].clone()

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_stream", return_value=_FakeStream()),
        patch.object(torch.cuda, "Event", side_effect=_FakeEvent),
        patch.object(mat.torch, "empty", side_effect=_cpu_empty),
        patch.object(mat._PinnedCudaPrefetcher, "fetch_window", _tracking_fetch_window),
        patch.object(loader, "_handle", return_value=None),
        patch.object(loader, "_read", side_effect=_direct_read),
    ):
        loader.load_into_model(model, plans)

    assert direct_reads == ["big"]
    assert prefetched_keys == ["small0", "small1"]
    for key, exp_tensor in expected.items():
        assert torch.equal(getattr(model, key).detach(), exp_tensor)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
