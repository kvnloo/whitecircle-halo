"""Tests for startup config/JSON caches (isolation, stat invalidation, and monkeypatch bypass)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from transformers import AutoConfig, PretrainedConfig

from halo.checkpoint.reading import read_checkpoint_config, read_checkpoint_index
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
