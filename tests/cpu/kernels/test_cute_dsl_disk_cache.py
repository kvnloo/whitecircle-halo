"""Unit tests for persistent JIT disk caches, CuTe-DSL AOT `.o` caching, and cached VRAM headroom checks."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest
import torch

from halo.kernels import jit_cache
from halo.kernels.jit_cache import (
    cached_free_vram_bytes,
    ensure_persistent_jit_cache_env,
    invalidate_vram_free_cache,
    load_or_compile_cute_dsl,
)


def test_ensure_persistent_jit_cache_env_anchors_on_hf_home(monkeypatch, tmp_path):
    hf_home = tmp_path / "hf"
    hf_home.mkdir()
    monkeypatch.setenv("HF_HOME", str(hf_home))
    vars_to_subdirs = {
        "TORCHINDUCTOR_CACHE_DIR": "inductor_cache",
        "TRITON_CACHE_DIR": "triton_cache",
        "QUACK_CACHE_DIR": "quack_cache",
        "TVM_FFI_CACHE_DIR": "tvm_ffi_cache",
        "CUDA_CACHE_PATH": "cuda_compute_cache",
        "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": "flash_attn_cute_dsl_cache",
        "HALO_CUTE_DSL_CACHE_DIR": "halo_cute_dsl_cache",
    }
    for var in (
        *vars_to_subdirs,
        "TORCHINDUCTOR_FX_GRAPH_CACHE",
        "TORCHINDUCTOR_AUTOGRAD_CACHE",
        "QUACK_CACHE_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)

    ensure_persistent_jit_cache_env()

    for var, subdir in vars_to_subdirs.items():
        assert os.environ[var] == str(hf_home / subdir)
    assert os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"
    assert os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "1"
    assert os.environ["QUACK_CACHE_ENABLED"] == "1"


def test_load_or_compile_cute_dsl_hits_disk_and_invalidates_on_source_or_key(monkeypatch, tmp_path):
    cache_dir = tmp_path / "cute_cache"
    src_file = tmp_path / "kernel_src.py"
    src_file.write_text("TILE = 64\n", encoding="utf-8")

    monkeypatch.setenv("HALO_CUTE_DSL_CACHE", "1")
    monkeypatch.setenv("HALO_CUTE_DSL_CACHE_DIR", str(cache_dir))
    jit_cache._hash_source_paths.cache_clear()
    jit_cache._cute_dsl_runtime_stamp.cache_clear()

    compile_calls = 0

    class _FakeCompiled:
        def __init__(self, tag: str):
            self.tag = tag

        def export_to_c(self, *, object_file_path: str, function_name: str) -> None:
            Path(object_file_path).write_text(f"{function_name}:{self.tag}", encoding="utf-8")

    def _fake_compile():
        nonlocal compile_calls
        compile_calls += 1
        return _FakeCompiled(f"v{compile_calls}")

    def _fake_load(o_path: Path):
        text = o_path.read_text(encoding="utf-8")
        if text == "CORRUPT":
            raise RuntimeError("corrupt object")
        return ("loaded", text)

    with (
        mock.patch.object(jit_cache, "_cute_dsl_runtime_stamp", return_value=("sm_120", "13.0", "4.6", "0.1", "3.12")),
        mock.patch.object(jit_cache, "_load_cute_dsl_object", side_effect=_fake_load),
    ):
        first = load_or_compile_cute_dsl("test_k", ("bf16", 128), [src_file], _fake_compile)
        assert compile_calls == 1
        assert isinstance(first, _FakeCompiled)

        # Warm hit skips compile_fn and loads from .o on disk.
        second = load_or_compile_cute_dsl("test_k", ("bf16", 128), [src_file], _fake_compile)
        assert compile_calls == 1
        assert second == ("loaded", "func:v1")

        # Parameter key change misses and recompiles.
        third = load_or_compile_cute_dsl("test_k", ("fp16", 128), [src_file], _fake_compile)
        assert compile_calls == 2
        assert isinstance(third, _FakeCompiled)

        # Source change misses and recompiles.
        src_file.write_text("TILE = 128\n", encoding="utf-8")
        jit_cache._hash_source_paths.cache_clear()
        fourth = load_or_compile_cute_dsl("test_k", ("bf16", 128), [src_file], _fake_compile)
        assert compile_calls == 3
        assert isinstance(fourth, _FakeCompiled)

        # Corrupt .o recovers cleanly by deleting and recompiling.
        for o_file in cache_dir.glob("*.o"):
            o_file.write_text("CORRUPT", encoding="utf-8")
        fifth = load_or_compile_cute_dsl("test_k", ("bf16", 128), [src_file], _fake_compile)
        assert compile_calls == 4
        assert isinstance(fifth, _FakeCompiled)

        # Disabled flag bypasses disk cache.
        monkeypatch.setenv("HALO_CUTE_DSL_CACHE", "0")
        sixth = load_or_compile_cute_dsl("test_k", ("bf16", 128), [src_file], _fake_compile)
        assert compile_calls == 5
        assert isinstance(sixth, _FakeCompiled)

        # CUTE_DSL_KEEP_CUBIN / CUTE_DSL_DUMP_DIR also bypasses .o cache so cubins are emitted.
        monkeypatch.delenv("HALO_CUTE_DSL_CACHE")
        monkeypatch.setenv("CUTE_DSL_KEEP_CUBIN", "1")
        seventh = load_or_compile_cute_dsl("test_k", ("bf16", 128), [src_file], _fake_compile)
        assert compile_calls == 6
        assert isinstance(seventh, _FakeCompiled)
        monkeypatch.delenv("CUTE_DSL_KEEP_CUBIN")
        monkeypatch.setenv("CUTE_DSL_DUMP_DIR", str(tmp_path))
        eighth = load_or_compile_cute_dsl("test_k", ("bf16", 128), [src_file], _fake_compile)
        assert compile_calls == 7
        assert isinstance(eighth, _FakeCompiled)


def test_cached_free_vram_bytes_avoids_redundant_queries():
    invalidate_vram_free_cache()
    gib = 1024**3
    reserved = 30 * gib
    driver_free = 60 * gib
    mem_calls = 0

    def _mem_get_info(_dev):
        nonlocal mem_calls
        mem_calls += 1
        return (driver_free, 100 * gib)

    dev = torch.device("cuda:0")
    with (
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda _d: reserved),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=_mem_get_info),
    ):
        # First call queries driver.
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 60 * gib
        assert mem_calls == 1

        # Subsequent call with ample headroom reuses cached snapshot without calling mem_get_info.
        reserved = 31 * gib
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 59 * gib
        assert mem_calls == 1

        # Drop in reserved (e.g. empty_cache) forces refresh.
        reserved = 25 * gib
        driver_free = 65 * gib
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 65 * gib
        assert mem_calls == 2

        # Tight headroom within 2 GiB safety margin forces exact refresh.
        reserved = 70 * gib  # est_free = 65 - 45 = 20 GiB; 20 - 1 < 18 + 2 -> refresh
        driver_free = 20 * gib
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 20 * gib
        assert mem_calls == 3

    invalidate_vram_free_cache()


def test_load_or_compile_cute_dsl_read_only_dir_falls_back_cleanly(monkeypatch, tmp_path):
    """Read-only cache directories must never raise PermissionError on lock creation; valid .o still loads."""
    cache_dir = tmp_path / "ro_cache"
    cache_dir.mkdir()
    src_file = tmp_path / "kernel_src.py"
    src_file.write_text("TILE = 64\n", encoding="utf-8")

    monkeypatch.setenv("HALO_CUTE_DSL_CACHE", "1")
    monkeypatch.setenv("HALO_CUTE_DSL_CACHE_DIR", str(cache_dir))
    jit_cache._hash_source_paths.cache_clear()
    jit_cache._cute_dsl_runtime_stamp.cache_clear()

    compile_calls = 0

    class _FakeCompiled:
        def __init__(self, tag: str):
            self.tag = tag

        def export_to_c(self, *, object_file_path: str, function_name: str) -> None:
            Path(object_file_path).write_text(f"{function_name}:{self.tag}", encoding="utf-8")

    def _fake_compile():
        nonlocal compile_calls
        compile_calls += 1
        return _FakeCompiled(f"v{compile_calls}")

    def _fake_load(o_path: Path):
        text = o_path.read_text(encoding="utf-8")
        if text == "CORRUPT":
            raise RuntimeError("corrupt object")
        return ("loaded", text)

    real_open = os.open

    def _ro_open(path, flags, *args, **kwargs):
        if str(path).endswith(".lock"):
            raise PermissionError("read-only cache directory")
        return real_open(path, flags, *args, **kwargs)

    with (
        mock.patch.object(jit_cache, "_cute_dsl_runtime_stamp", return_value=("sm_120", "13.0", "4.6", "0.1", "3.12")),
        mock.patch.object(jit_cache, "_load_cute_dsl_object", side_effect=_fake_load),
    ):
        # Empty read-only dir: lock creation fails with PermissionError -> compiles cleanly without crashing.
        with mock.patch.object(jit_cache.os, "open", side_effect=_ro_open):
            res = load_or_compile_cute_dsl("ro_k", ("bf16", 128), [src_file], _fake_compile)
            assert compile_calls == 1
            assert isinstance(res, _FakeCompiled)

        # Populate a valid .o while writable, then test read-only hit (shared lock fails, .o still loads).
        res_pop = load_or_compile_cute_dsl("ro_k", ("bf16", 128), [src_file], _fake_compile)
        assert compile_calls == 2
        assert isinstance(res_pop, _FakeCompiled)

        with mock.patch.object(jit_cache.os, "open", side_effect=_ro_open):
            hit = load_or_compile_cute_dsl("ro_k", ("bf16", 128), [src_file], _fake_compile)
            assert compile_calls == 2
            assert hit == ("loaded", "func:v2")

        # Corrupt .o inside a read-only dir falls back cleanly to compiling without raising PermissionError.
        for o_file in cache_dir.glob("*.o"):
            o_file.write_text("CORRUPT", encoding="utf-8")
        with mock.patch.object(jit_cache.os, "open", side_effect=_ro_open):
            fallback = load_or_compile_cute_dsl("ro_k", ("bf16", 128), [src_file], _fake_compile)
            assert compile_calls == 3
            assert isinstance(fallback, _FakeCompiled)


def test_cached_free_vram_bytes_ttl_large_alloc_and_capture_guard():
    """TTL expiry catches external-process allocs, large allocs refresh, and CUDA Graph capture never syncs."""
    invalidate_vram_free_cache()
    gib = 1024**3
    reserved = 20 * gib
    driver_free = 60 * gib
    now = 100.0
    capturing = False
    mem_calls = 0

    def _mem_get_info(_dev):
        nonlocal mem_calls
        mem_calls += 1
        return (driver_free, 100 * gib)

    dev = torch.device("cuda:0")
    with (
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda _d: reserved),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=_mem_get_info),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", side_effect=lambda: capturing),
        mock.patch.object(jit_cache.time, "monotonic", side_effect=lambda: now),
    ):
        # Cold capture never calls mem_get_info and returns conservative 0.
        capturing = True
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 0
        assert mem_calls == 0

        # Warm outside capture queries driver once.
        capturing = False
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 60 * gib
        assert mem_calls == 1

        # External process consumes 30 GiB while this process's reserved stays flat: TTL expiry forces refresh.
        driver_free = 30 * gib
        now += jit_cache._VRAM_SNAPSHOT_TTL_S + 0.1
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 30 * gib
        assert mem_calls == 2

        # Large headroom-sensitive allocation (needed=8 GiB: 30-8=22 < 18 + max(2, 8)=26) forces refresh even within TTL.
        driver_free = 28 * gib
        now += 0.1
        assert cached_free_vram_bytes(dev, 8 * gib, 18 * gib) == 28 * gib
        assert mem_calls == 3

        # Warm CUDA Graph capture returns conservative cached estimate without ever calling mem_get_info.
        capturing = True
        reserved = 23 * gib
        now += 10.0
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 25 * gib
        assert mem_calls == 3

    invalidate_vram_free_cache()


def test_cached_free_vram_bytes_capture_check_first_and_no_sync_on_runtime_error():
    """Capture check runs before memory_reserved, and RuntimeError in either never falls back to mem_get_info."""
    invalidate_vram_free_cache()
    gib = 1024**3
    dev = torch.device("cuda:0")
    order: list[str] = []
    mem_calls = 0

    def _capturing():
        order.append("capture")
        return False

    def _reserved(_d):
        order.append("reserved")
        return 10 * gib

    def _mem_info(_d):
        nonlocal mem_calls
        mem_calls += 1
        return (50 * gib, 100 * gib)

    with (
        mock.patch.object(torch.cuda, "is_current_stream_capturing", side_effect=_capturing),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=_reserved),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=_mem_info),
    ):
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 50 * gib
        assert order == ["capture", "reserved"]
        assert mem_calls == 1

    # When capture check raises RuntimeError, return conservative 0 (never stale snap[0]) without calling reserved/mem_get_info.
    with (
        mock.patch.object(torch.cuda, "is_current_stream_capturing", side_effect=RuntimeError("capture err")),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=AssertionError("must not run")),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=AssertionError("must not sync")),
    ):
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 0

    # When memory_reserved raises RuntimeError, return conservative 0 (never stale snap[0]) without calling mem_get_info.
    with (
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=RuntimeError("reserved err")),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=AssertionError("must not sync")),
    ):
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 0

    # Cold cache + RuntimeError returns conservative 0 without calling mem_get_info.
    invalidate_vram_free_cache()
    with (
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=RuntimeError("reserved err")),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=AssertionError("must not sync")),
    ):
        assert cached_free_vram_bytes(dev, 1 * gib, 18 * gib) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
