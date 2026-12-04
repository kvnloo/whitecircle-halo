"""CPU unit tests and offline sm_120a SASS audit for SM120 warp-specialized factored bwd_dkdv."""

from __future__ import annotations

import glob
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch

from halo.models.attention import sm120_warpspec_factored_dkdv as wsdkdv


def _make_tensors(
    *,
    B: int = 8,
    H: int = 24,
    H_KV: int = 8,
    S: int = 1024,
    D: int = 128,
    D_REL: int = 16,
    E: int = 1024,
    dtype: torch.dtype = torch.bfloat16,
    transposed_qkv: bool = True,
    with_valid: bool = False,
    with_ds: bool = True,
):
    q = torch.empty((B, S, H, D), dtype=dtype).transpose(1, 2) if transposed_qkv else torch.empty((B, H, S, D), dtype=dtype)
    k = torch.empty((B, S, H_KV, D), dtype=dtype).transpose(1, 2) if transposed_qkv else torch.empty((B, H_KV, S, D), dtype=dtype)
    v = torch.empty((B, S, H_KV, D), dtype=dtype).transpose(1, 2) if transposed_qkv else torch.empty((B, H_KV, S, D), dtype=dtype)
    rel = torch.empty((B, S, H, D_REL), dtype=dtype)
    proj = torch.empty((D_REL, E), dtype=dtype)
    do = torch.empty((B, S, H, D), dtype=dtype)
    lse = torch.empty((B, H, S), dtype=torch.float32)
    delta = torch.empty((B, H, S), dtype=torch.float32)
    dk = torch.empty((B, H_KV, S, D), dtype=dtype)
    dv = torch.empty((B, H_KV, S, D), dtype=dtype)
    ds = torch.empty((B, S, H, E), dtype=dtype) if with_ds else None
    fk = torch.zeros((B, S), dtype=torch.int32)
    lq = torch.full((B, S), S - 1, dtype=torch.int32)
    valid = torch.ones((B, S), dtype=torch.int8) if with_valid else None
    return q, k, v, rel, proj, do, lse, delta, dk, dv, ds, fk, lq, valid


def test_warpspec_dkdv_env_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_DKDV", raising=False)
    assert wsdkdv.warpspec_dkdv_mode() == "auto"
    for off_val in ("0", "false", "no", "none", "off"):
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DKDV", off_val)
        assert wsdkdv.warpspec_dkdv_mode() == "off"
    for on_val in ("1", "true", "on", "yes"):
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DKDV", on_val)
        assert wsdkdv.warpspec_dkdv_mode() == "on"


def test_warpspec_dkdv_guards_threshold_layouts_and_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_DKDV", raising=False)
    # CPU tensors rejected
    assert (
        wsdkdv.can_use_sm120_warpspec_factored_dkdv(
            *_make_tensors(B=1, S=2048, E=64), use_ring=True, window_fits_extent=True, write_ds=True
        )
        is False
    )

    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(wsdkdv, "is_sm120_gpu", return_value=True),
        mock.patch.object(wsdkdv, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        # Auto mode protects < 1024 tokens, enables >= 1024
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *_make_tensors(B=1, S=512, E=64), use_ring=True, window_fits_extent=True, write_ds=True
            )
            is False
        )
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *_make_tensors(B=1, S=1024, E=64), use_ring=True, window_fits_extent=True, write_ds=True
            )
            is True
        )
        t_win = _make_tensors(B=8, S=1024, E=64, transposed_qkv=True, with_valid=True, with_ds=True)
        t_full = _make_tensors(B=1, S=2048, E=64, transposed_qkv=False, with_valid=False, with_ds=False)
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *t_win, use_ring=True, window_fits_extent=True, write_ds=True
            )
            is True
        )
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *t_full, use_ring=False, window_fits_extent=False, write_ds=False
            )
            is True
        )
        # write_ds requires use_ring + window_fits_extent + ds_bsh
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *t_win, use_ring=False, window_fits_extent=True, write_ds=True
            )
            is False
        )
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *t_full, use_ring=True, window_fits_extent=True, write_ds=True
            )
            is False
        )

        # Forced on allows < 1024; forced off disables all
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DKDV", "on")
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *_make_tensors(B=1, S=512, E=64), use_ring=True, window_fits_extent=True, write_ds=True
            )
            is True
        )
        monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DKDV", "off")
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *t_win, use_ring=True, window_fits_extent=True, write_ds=True
            )
            is False
        )
        monkeypatch.delenv("HALO_INKLING2_WARPSPEC_DKDV")

        # Invalid shapes / non-pow2 E / E < 64 / compile rejected
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *_make_tensors(B=8, S=1024, E=32), use_ring=True, window_fits_extent=True, write_ds=True
            )
            is False
        )
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *_make_tensors(B=8, S=1024, E=96), use_ring=True, window_fits_extent=True, write_ds=True
            )
            is False
        )
        assert (
            wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                *_make_tensors(B=8, S=1024, D=64, E=64), use_ring=True, window_fits_extent=True, write_ds=True
            )
            is False
        )
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert (
                wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                    *t_win, use_ring=True, window_fits_extent=True, write_ds=True
                )
                is False
            )

        # Mid-CUDA-Graph-capture guard prevents cold CuTe-DSL JIT compile during graph capture
        cache_key = (torch.bfloat16, 128, 16, 3, 64, True, True, True)
        with (
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.dict(wsdkdv._dkdv_compile_cache, {}, clear=True),
        ):
            assert (
                wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                    *t_win, use_ring=True, window_fits_extent=True, write_ds=True
                )
                is False
            )
            wsdkdv._dkdv_compile_cache[cache_key] = object()
            assert (
                wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                    *t_win, use_ring=True, window_fits_extent=True, write_ds=True
                )
                is True
            )

        cache_key_1k1 = (torch.bfloat16, 128, 16, 3, 32, True, True, False)
        t_1k1 = _make_tensors(B=1, S=1024, E=64, transposed_qkv=True, with_valid=False, with_ds=True)
        with (
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.dict(wsdkdv._dkdv_compile_cache, {}, clear=True),
        ):
            assert (
                wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                    *t_1k1, use_ring=True, window_fits_extent=True, write_ds=True
                )
                is False
            )
            wsdkdv._dkdv_compile_cache[cache_key_1k1] = object()
            assert (
                wsdkdv.can_use_sm120_warpspec_factored_dkdv(
                    *t_1k1, use_ring=True, window_fits_extent=True, write_ds=True
                )
                is True
            )


def test_warpspec_dkdv_warmup_covers_masked_and_sliding_no_ds_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING2_WARPSPEC_DKDV", raising=False)
    compiled: list[tuple[int, bool, bool, bool]] = []

    def _fake_compile(**kwargs):
        compiled.append((kwargs["tile_n"], kwargs["window_fits_extent"], kwargs["write_ds"], kwargs["has_valid_mask"]))
        return object()

    with (
        mock.patch.object(wsdkdv, "is_sm120_gpu", return_value=True),
        mock.patch.object(wsdkdv, "_check_cute_deps", return_value=True),
        mock.patch.object(wsdkdv, "compile_sm120_warpspec_factored_dkdv", side_effect=_fake_compile),
    ):
        wsdkdv.warm_sm120_warpspec_factored_dkdv(
            dtype=torch.bfloat16, head_dim=128, d_rel=16, gqa_groups=3, device=torch.device("cpu")
        )
        assert compiled == [
            (wsdkdv.WARPSPEC_DKDV_TILE_N, True, True, False),
            (wsdkdv.WARPSPEC_DKDV_TILE_N, True, True, True),
            (wsdkdv.WARPSPEC_DKDV_TILE_N, True, False, False),
            (wsdkdv.WARPSPEC_DKDV_TILE_N, True, False, True),
            (wsdkdv.WARPSPEC_DKDV_TILE_N, False, False, False),
            (wsdkdv.WARPSPEC_DKDV_TILE_N, False, False, True),
            (32, True, True, False),
            (32, True, True, True),
            (32, True, False, False),
            (32, True, False, True),
            (32, False, False, False),
            (32, False, False, True),
        ]


@pytest.mark.skipif(shutil.which("cuobjdump") is None, reason="cuobjdump not available")
def test_warpspec_dkdv_offline_sm120a_sass_zero_spill() -> None:
    if not wsdkdv._check_cute_deps():
        pytest.skip("CuTe-DSL / quack / flash_attn.cute dependencies not installed")

    with tempfile.TemporaryDirectory() as tmpdir:
        for dt, tile_n, wfe, wds in (
            (torch.bfloat16, 64, True, True),
            (torch.bfloat16, 64, False, False),
            (torch.bfloat16, 32, True, True),
            (torch.float16, 64, True, True),
        ):
            tag = f"{str(dt).split('.')[-1]}_{tile_n}_{int(wfe)}_{int(wds)}"
            dump_dir = Path(tmpdir) / tag
            dump_dir.mkdir(parents=True, exist_ok=True)
            wsdkdv.compile_sm120_warpspec_factored_dkdv(
                dtype=dt,
                head_dim=128,
                d_rel=16,
                gqa_groups=3,
                tile_n=tile_n,
                window_fits_extent=wfe,
                write_ds=wds,
                has_valid_mask=False,
                extra_options=f"--keep-cubin --gpu-arch sm_120a --dump-dir {dump_dir}",
            )
            cubins = sorted(glob.glob(f"{dump_dir}/*.cubin"))
            assert cubins, f"No cubin emitted for {tag}"
            cubin = cubins[-1]
            res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
            sass = subprocess.check_output(["cuobjdump", "-sass", cubin], text=True)
            reg_m = re.search(r"REG:(\d+)", res)
            max_reg = 224 if tile_n == 32 else 168
            assert reg_m is not None and int(reg_m.group(1)) <= max_reg, f"{tag} REG too high: {res}"
            assert "STACK:0" in res and "LOCAL:0" in res, f"{tag} spill: {res}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"{tag} emitted STL"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"{tag} emitted LDL"
            assert "UTMALDG" in sass and "HMMA" in sass, f"{tag} missing TMA/HMMA"
            if wds:
                assert "STG.E.128" in sass, f"{tag} missing STG.E.128"
                assert len(re.findall(r"STG\.E\.U16", sass)) <= 2, f"{tag} too many scalar STG.E.U16"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
