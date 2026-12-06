"""CPU unit tests and offline sm_120a SASS audit for SM120 warp-specialized CuTe-DSL attention forward."""

from __future__ import annotations

import glob
import re
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch

from halo.models.attention import sm120_warpspec_fwd as ws


def _make_fake_cuda_tensors(
    *,
    B: int = 2,
    H: int = 24,
    H_KV: int = 8,
    S: int = 128,
    D: int = 128,
    E: int = 1024,
    dtype: torch.dtype = torch.bfloat16,
    transposed_qkv: bool = True,
    transposed_sinks: bool = True,
    with_valid: bool = False,
):
    if transposed_qkv:
        q = torch.empty((B, S, H, D), dtype=dtype).transpose(1, 2)
        k = torch.empty((B, S, H_KV, D), dtype=dtype).transpose(1, 2)
        v = torch.empty((B, S, H_KV, D), dtype=dtype).transpose(1, 2)
    else:
        q = torch.empty((B, H, S, D), dtype=dtype)
        k = torch.empty((B, H_KV, S, D), dtype=dtype)
        v = torch.empty((B, H_KV, S, D), dtype=dtype)
    bias_bsh = torch.empty((B, S, H, E), dtype=dtype)
    sinks_3d = (
        torch.empty((B, S, H), dtype=dtype).transpose(1, 2)
        if transposed_sinks
        else torch.empty((B, H, S), dtype=dtype)
    )
    first_k = torch.zeros((B, S), dtype=torch.int32)
    valid = torch.ones((B, S), dtype=torch.int8) if with_valid else None
    out = torch.empty((B, S, H, D), dtype=dtype)
    lse = torch.empty((B, H, S), dtype=torch.float32)
    return q, k, v, bias_bsh, sinks_3d, first_k, valid, out, lse


def test_warpspec_fwd_env_flag(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FWD", raising=False)
    assert ws.warpspec_fwd_enabled() is True
    for off_val in ("0", "false", "no", "none", "off", "OFF"):
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_FWD", off_val)
        assert ws.warpspec_fwd_enabled() is False
    for on_val in ("auto", "1", "true", "on", "yes"):
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_FWD", on_val)
        assert ws.warpspec_fwd_enabled() is True


def test_warpspec_fwd_guard_rejects_cpu_and_non_ring():
    tensors = _make_fake_cuda_tensors()
    # CPU tensors must always be rejected
    assert ws.can_use_sm120_warpspec_fwd(*tensors, use_ring=True, window_fits_extent=True) is False
    # Non-ring layout must always be rejected even on mocked SM120
    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(ws, "is_sm120_gpu", return_value=True),
        mock.patch.object(ws, "_check_cute_deps", return_value=True),
    ):
        assert ws.can_use_sm120_warpspec_fwd(*tensors, use_ring=False, window_fits_extent=True) is False


def test_warpspec_fwd_guard_accepts_transposed_qkv_and_sinks_and_rejects_invalid_shapes(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FWD", raising=False)
    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(ws, "is_sm120_gpu", return_value=True),
        mock.patch.object(ws, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        # Transposed Q/K/V and transposed sinks_3d (stride(-1) == H != 1) MUST pass!
        tensors = _make_fake_cuda_tensors(transposed_qkv=True, transposed_sinks=True, with_valid=True)
        assert ws.can_use_sm120_warpspec_fwd(*tensors, use_ring=True, window_fits_extent=True) is True
        assert ws.can_use_sm120_warpspec_fwd(*tensors, use_ring=True, window_fits_extent=False) is True

        # Non-power-of-2 extent or extent < 64 rejected
        assert (
            ws.can_use_sm120_warpspec_fwd(*_make_fake_cuda_tensors(E=96), use_ring=True, window_fits_extent=True)
            is False
        )
        assert (
            ws.can_use_sm120_warpspec_fwd(*_make_fake_cuda_tensors(E=32), use_ring=True, window_fits_extent=True)
            is False
        )

        # Unsupported head_dim rejected
        assert (
            ws.can_use_sm120_warpspec_fwd(*_make_fake_cuda_tensors(D=64), use_ring=True, window_fits_extent=True)
            is False
        )
        assert (
            ws.can_use_sm120_warpspec_fwd(*_make_fake_cuda_tensors(D=256), use_ring=True, window_fits_extent=True)
            is False
        )

        # torch.compile active -> rejected
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert ws.can_use_sm120_warpspec_fwd(*tensors, use_ring=True, window_fits_extent=True) is False

        # Mid-CUDA-Graph-capture guard: uncached key falls back cleanly, cached key runs!
        cache_key = (torch.bfloat16, 128, 3, True, True)
        with (
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.dict(ws._fwd_compile_cache, {}, clear=True),
        ):
            assert ws.can_use_sm120_warpspec_fwd(*tensors, use_ring=True, window_fits_extent=True) is False
            ws._fwd_compile_cache[cache_key] = object()
            assert ws.can_use_sm120_warpspec_fwd(*tensors, use_ring=True, window_fits_extent=True) is True


def test_warpspec_fwd_offline_sm120a_sass_zero_spill():
    if not ws._check_cute_deps():
        pytest.skip("CuTe-DSL / quack / flash_attn.cute dependencies not installed")

    with tempfile.TemporaryDirectory() as tmpdir:
        for tag, win_fits, has_valid in [
            ("win_nomask", True, False),
            ("full_valid", False, True),
        ]:
            dump_dir = Path(tmpdir) / tag
            dump_dir.mkdir(parents=True, exist_ok=True)
            ws.compile_sm120_warpspec_fwd(
                dtype=torch.bfloat16,
                head_dim=128,
                gqa_groups=3,
                window_fits_extent=win_fits,
                has_valid_mask=has_valid,
                extra_options=f"--keep-cubin --gpu-arch sm_120a --dump-dir {dump_dir}",
            )
            cubins = sorted(glob.glob(f"{dump_dir}/*.cubin"))
            assert cubins, f"No cubin emitted for {tag}"
            cubin = cubins[-1]
            res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
            sass = subprocess.check_output(["cuobjdump", "-sass", cubin], text=True)
            reg_m = re.search(r"REG:(\d+)", res)
            assert reg_m is not None and int(reg_m.group(1)) <= 168, f"{tag} REG too high: {res}"
            assert "STACK:0" in res and "LOCAL:0" in res, f"{tag} stack/local spill: {res}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"{tag} emitted STL"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"{tag} emitted LDL"
            assert "UTMA" in sass and "HMMA" in sass and "SETMAXREG" in sass, f"{tag} missing TMA/HMMA/SETMAXREG"


def test_warpspec_factored_fwd_guard(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FWD", raising=False)
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FACTORED_FWD", raising=False)
    B, H, H_KV, S, D, D_REL, E = 4, 24, 8, 1024, 128, 16, 1024
    dtype = torch.bfloat16
    q = torch.empty((B, H, S, D), dtype=dtype)
    k = torch.empty((B, H_KV, S, D), dtype=dtype)
    v = torch.empty((B, H_KV, S, D), dtype=dtype)
    rel = torch.empty((B, S, H, D_REL), dtype=dtype)
    proj = torch.empty((D_REL, E), dtype=dtype)
    sinks_3d = torch.empty((B, H, S), dtype=dtype)
    fk = torch.zeros((B, S), dtype=torch.int32)
    valid = torch.ones((B, S), dtype=torch.int8)
    out = torch.empty((B, S, H, D), dtype=dtype)
    lse = torch.empty((B, H, S), dtype=torch.float32)

    assert (
        ws.can_use_sm120_warpspec_factored_fwd(
            q, k, v, rel, proj, sinks_3d, fk, valid, out, lse, use_ring=True, window_fits_extent=True
        )
        is False
    )

    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(ws, "is_sm120_gpu", return_value=True),
        mock.patch.object(ws, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        assert (
            ws.can_use_sm120_warpspec_factored_fwd(
                q, k, v, rel, proj, sinks_3d, fk, valid, out, lse, use_ring=True, window_fits_extent=True
            )
            is True
        )
        assert (
            ws.can_use_sm120_warpspec_factored_fwd(
                q, k, v, rel, proj, sinks_3d, fk, valid, out, lse, use_ring=False, window_fits_extent=True
            )
            is False
        )
        assert (
            ws.can_use_sm120_warpspec_factored_fwd(
                q[:2],
                k[:2],
                v[:2],
                rel[:2],
                proj,
                sinks_3d[:2],
                fk[:2],
                valid[:2],
                out[:2],
                lse[:2],
                use_ring=True,
                window_fits_extent=True,
            )
            is False
        )
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_FACTORED_FWD", "on")
        assert (
            ws.can_use_sm120_warpspec_factored_fwd(
                q, k, v, rel, proj, sinks_3d, fk, valid, out, lse, use_ring=False, window_fits_extent=True
            )
            is True
        )
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_FACTORED_FWD", "off")
        assert (
            ws.can_use_sm120_warpspec_factored_fwd(
                q, k, v, rel, proj, sinks_3d, fk, valid, out, lse, use_ring=True, window_fits_extent=True
            )
            is False
        )


def test_warpspec_factored_fwd_rejects_mismatched_devices_and_switches_cuda_device(monkeypatch):
    import contextlib  # noqa: PLC0415

    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FWD", raising=False)
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FACTORED_FWD", raising=False)
    B, H, H_KV, S, D, D_REL, E = 2, 24, 8, 1024, 128, 16, 1024
    dtype = torch.bfloat16
    q = torch.empty((B, H, S, D), dtype=dtype)
    k = torch.empty((B, H_KV, S, D), dtype=dtype)
    v = torch.empty((B, H_KV, S, D), dtype=dtype)
    rel = torch.empty((B, S, H, D_REL), dtype=dtype)
    proj = torch.empty((D_REL, E), dtype=dtype)
    sinks_3d = torch.empty((B, H, S), dtype=dtype)
    fk = torch.zeros((B, S), dtype=torch.int32)
    valid = torch.ones((B, S), dtype=torch.int8)
    out = torch.empty((B, S, H, D), dtype=dtype)
    lse = torch.empty((B, H, S), dtype=torch.float32)

    q_meta = torch.empty((B, H, S, D), dtype=dtype, device="meta")
    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(ws, "is_sm120_gpu", return_value=True),
        mock.patch.object(ws, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        assert (
            ws.can_use_sm120_warpspec_factored_fwd(
                q_meta, k, v, rel, proj, sinks_3d, fk, valid, out, lse, use_ring=True, window_fits_extent=True
            )
            is False
        )
        valid_meta = torch.empty((B, S), dtype=torch.int8, device="meta")
        assert (
            ws.can_use_sm120_warpspec_factored_fwd(
                q, k, v, rel, proj, sinks_3d, fk, valid_meta, out, lse, use_ring=True, window_fits_extent=True
            )
            is False
        )

    entered: list[torch.device] = []
    cuda1 = torch.device("cuda", 1)

    @contextlib.contextmanager
    def _track_device(dev):
        entered.append(dev)
        yield

    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=cuda1),
        mock.patch.object(torch.cuda, "device", side_effect=_track_device),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        mock.patch.object(ws, "is_sm120_gpu", return_value=True),
        mock.patch.object(ws, "_check_cute_deps", return_value=True),
        mock.patch.object(ws, "compile_sm120_warpspec_factored_fwd", return_value=lambda *args: None),
    ):
        assert (
            ws.can_use_sm120_warpspec_factored_fwd(
                q, k, v, rel, proj, sinks_3d, fk, valid, out, lse, use_ring=True, window_fits_extent=True
            )
            is True
        )
        ws.launch_sm120_warpspec_factored_fwd(
            q, k, v, rel, proj, sinks_3d, fk, valid, out, lse, D**-0.5, window_fits_extent=True
        )
        ws.warm_sm120_warpspec_factored_fwd(dtype=dtype, head_dim=D, d_rel=D_REL, gqa_groups=H // H_KV, device=cuda1)
    assert entered == [cuda1, cuda1, cuda1]


def test_warpspec_fwd_warmup_covers_sliding_full_and_valid_mask(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FWD", raising=False)
    compiled: list[tuple[bool, bool]] = []

    def _fake_compile(**kwargs):
        compiled.append((kwargs["window_fits_extent"], kwargs["has_valid_mask"]))
        return object()

    with (
        mock.patch.object(ws, "is_sm120_gpu", return_value=True),
        mock.patch.object(ws, "_check_cute_deps", return_value=True),
        mock.patch.object(ws, "compile_sm120_warpspec_fwd", side_effect=_fake_compile),
    ):
        ws.warm_sm120_warpspec_fwd(dtype=torch.bfloat16, head_dim=128, gqa_groups=3, device=torch.device("cpu"))
    assert compiled == [(True, False), (True, True), (False, False), (False, True)]


def test_warpspec_factored_fwd_warmup_covers_sliding_full_and_valid_mask(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FWD", raising=False)
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_FACTORED_FWD", raising=False)
    compiled: list[tuple[bool, bool]] = []

    def _fake_compile(**kwargs):
        compiled.append((kwargs["window_fits_extent"], kwargs["has_valid_mask"]))
        return object()

    with (
        mock.patch.object(ws, "is_sm120_gpu", return_value=True),
        mock.patch.object(ws, "_check_cute_deps", return_value=True),
        mock.patch.object(ws, "compile_sm120_warpspec_factored_fwd", side_effect=_fake_compile),
    ):
        ws.warm_sm120_warpspec_factored_fwd(
            dtype=torch.bfloat16, head_dim=128, d_rel=16, gqa_groups=3, device=torch.device("cpu")
        )
    assert compiled == [(True, False), (True, True), (False, False), (False, True)]


def test_warpspec_factored_fwd_offline_sm120a_sass_zero_spill():
    if not ws._check_cute_deps():
        pytest.skip("CuTe-DSL / quack / flash_attn.cute dependencies not installed")

    with tempfile.TemporaryDirectory() as tmpdir:
        for tag, win_fits, has_valid in [
            ("win_nomask", True, False),
            ("full_valid", False, True),
        ]:
            dump_dir = Path(tmpdir) / tag
            dump_dir.mkdir(parents=True, exist_ok=True)
            ws.compile_sm120_warpspec_factored_fwd(
                dtype=torch.bfloat16,
                head_dim=128,
                d_rel=16,
                gqa_groups=3,
                window_fits_extent=win_fits,
                has_valid_mask=has_valid,
                extra_options=f"--keep-cubin --gpu-arch sm_120a --dump-dir {dump_dir}",
            )
            cubins = sorted(glob.glob(f"{dump_dir}/*.cubin"))
            assert cubins, f"No cubin emitted for {tag}"
            cubin = cubins[-1]
            res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
            sass = subprocess.check_output(["cuobjdump", "-sass", cubin], text=True)
            reg_m = re.search(r"REG:(\d+)", res)
            assert reg_m is not None and int(reg_m.group(1)) <= 168, f"{tag} REG too high: {res}"
            assert "STACK:0" in res and "LOCAL:0" in res, f"{tag} stack/local spill: {res}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"{tag} emitted STL"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"{tag} emitted LDL"
            assert "UTMA" in sass and "HMMA" in sass and "SETMAXREG" in sass


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
