"""CPU unit tests and offline sm_120a SASS audit for SM120 Q-stationary full-layer bwd_dq + dR."""

from __future__ import annotations

import contextlib
import glob
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch

from halo.models.attention import sm120_warpspec_factored_bwd_dq as bwd_dq


def _make_tensors(
    *,
    B: int = 1,
    H: int = 24,
    H_KV: int = 8,
    S: int = 2048,
    D: int = 128,
    D_REL: int = 16,
    E: int = 1024,
    dtype: torch.dtype = torch.bfloat16,
    transposed_qkv: bool = True,
    with_valid: bool = False,
):
    q = (
        torch.empty((B, S, H, D), dtype=dtype).transpose(1, 2)
        if transposed_qkv
        else torch.empty((B, H, S, D), dtype=dtype)
    )
    k = (
        torch.empty((B, S, H_KV, D), dtype=dtype).transpose(1, 2)
        if transposed_qkv
        else torch.empty((B, H_KV, S, D), dtype=dtype)
    )
    v = (
        torch.empty((B, S, H_KV, D), dtype=dtype).transpose(1, 2)
        if transposed_qkv
        else torch.empty((B, H_KV, S, D), dtype=dtype)
    )
    rel = torch.empty((B, S, H, D_REL), dtype=dtype)
    proj = torch.empty((D_REL, E), dtype=dtype)
    do = torch.empty((B, S, H, D), dtype=dtype)
    lse = torch.empty((B, H, S), dtype=torch.float32)
    delta = torch.empty((B, H, S), dtype=torch.float32)
    fk = torch.zeros((B, S), dtype=torch.int32)
    valid = torch.ones((B, S), dtype=torch.int8) if with_valid else None
    return q, k, v, rel, proj, do, lse, delta, fk, valid


def test_bwd_dq_env_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING_CUTE_FULL_DQ", raising=False)
    assert bwd_dq.cute_full_dq_mode() == "auto"
    for off_val in ("0", "false", "no", "none", "off"):
        monkeypatch.setenv("HALO_INKLING_CUTE_FULL_DQ", off_val)
        assert bwd_dq.cute_full_dq_mode() == "off"
    for on_val in ("1", "true", "on", "yes"):
        monkeypatch.setenv("HALO_INKLING_CUTE_FULL_DQ", on_val)
        assert bwd_dq.cute_full_dq_mode() == "on"
    monkeypatch.setenv("HALO_INKLING_CUTE_FULL_DQ", "unexpected")
    assert bwd_dq.cute_full_dq_mode() == "auto"


def test_bwd_dq_guards_threshold_layouts_and_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING_CUTE_FULL_DQ", raising=False)
    # CPU tensors rejected in auto mode
    assert (
        bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
            *_make_tensors(B=1, S=2048, E=1024),
            window_fits_extent=False,
            compute_dq=True,
            compute_dr=True,
        )
        is False
    )

    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(bwd_dq, "is_sm120_gpu", return_value=True),
        mock.patch.object(bwd_dq, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "device", side_effect=lambda _dev: contextlib.nullcontext()),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        t_full = _make_tensors(B=1, S=2048, E=1024, transposed_qkv=True, with_valid=False)
        t_full_contig = _make_tensors(B=1, S=2049, E=1024, transposed_qkv=False, with_valid=True)

        # Auto mode is off for B*S < 2048 and on from 2048, including S that is not a multiple of 64
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=1024, E=1024),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
            is False
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full, window_fits_extent=False, compute_dq=True, compute_dr=True
            )
            is True
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full_contig, window_fits_extent=False, compute_dq=True, compute_dr=True
            )
            is True
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full, window_fits_extent=False, compute_dq=True, compute_dr=False
            )
            is True
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full, window_fits_extent=False, compute_dq=False, compute_dr=True
            )
            is True
        )

        # Sliding-window layers (window_fits_extent=True) and neither dQ nor dR rejected
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full, window_fits_extent=True, compute_dq=True, compute_dr=True
            )
            is False
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full, window_fits_extent=False, compute_dq=False, compute_dr=False
            )
            is False
        )

        # Forced on allows small S (including non-multiple-of-64 S=97) while still rejecting sliding layers
        monkeypatch.setenv("HALO_INKLING_CUTE_FULL_DQ", "on")
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=97, E=64),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
            is True
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full, window_fits_extent=True, compute_dq=True, compute_dr=True
            )
            is False
        )
        monkeypatch.setenv("HALO_INKLING_CUTE_FULL_DQ", "off")
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full, window_fits_extent=False, compute_dq=True, compute_dr=True
            )
            is False
        )
        monkeypatch.delenv("HALO_INKLING_CUTE_FULL_DQ")

        # Invalid shapes, non-pow2 E, E < 64, unsupported dtype, torch.compile rejected
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=2048, E=32),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
            is False
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=2048, E=96),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
            is False
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=2048, D=64, E=64),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
            is False
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=2048, D_REL=8, E=64),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
            is False
        )
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=2048, E=64, dtype=torch.float32),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
            is False
        )
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            assert (
                bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                    *t_full, window_fits_extent=False, compute_dq=True, compute_dr=True
                )
                is False
            )
        with mock.patch.object(bwd_dq, "_fits_int32_span", return_value=False):
            assert (
                bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                    *t_full, window_fits_extent=False, compute_dq=True, compute_dr=True
                )
                is False
            )

        # Mid-CUDA-Graph-capture guard prevents cold CuTe-DSL JIT compile during graph capture
        cache_key = (torch.bfloat16, 128, 16, 3, True, True, False, False)
        with (
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.dict(bwd_dq._bwd_dq_compile_cache, {}, clear=True),
        ):
            assert (
                bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                    *t_full, window_fits_extent=False, compute_dq=True, compute_dr=True
                )
                is False
            )
            bwd_dq._bwd_dq_compile_cache[cache_key] = object()
            assert (
                bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                    *t_full, window_fits_extent=False, compute_dq=True, compute_dr=True
                )
                is True
            )


def test_bwd_dq_forced_on_raises_on_unsupported_device_or_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HALO_INKLING_CUTE_FULL_DQ", "on")

    # Sliding-window layers and dK/dV-only calls stay outside full-layer path without raising
    t_base = _make_tensors(B=1, S=2048, E=1024)
    assert (
        bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
            *t_base, window_fits_extent=True, compute_dq=True, compute_dr=True
        )
        is False
    )
    assert (
        bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
            *t_base, window_fits_extent=False, compute_dq=False, compute_dr=False
        )
        is False
    )

    with pytest.raises(RuntimeError, match="SM120 CUDA"):
        bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
            *t_base, window_fits_extent=False, compute_dq=True, compute_dr=True
        )

    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(bwd_dq, "is_sm120_gpu", return_value=True),
        mock.patch.object(bwd_dq, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "device", side_effect=lambda _dev: contextlib.nullcontext()),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        with pytest.raises(ValueError, match="D=64"):
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=2048, D=64, E=1024),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
        with pytest.raises(ValueError, match="extent E=96"):
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=2048, E=96),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
        with pytest.raises(ValueError, match="unsupported query dtype"):
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *_make_tensors(B=1, S=2048, E=1024, dtype=torch.float32),
                window_fits_extent=False,
                compute_dq=True,
                compute_dr=True,
            )
        with (
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.dict(bwd_dq._bwd_dq_compile_cache, {}, clear=True),
            pytest.raises(RuntimeError, match="CUDA Graph capture"),
        ):
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_base, window_fits_extent=False, compute_dq=True, compute_dr=True
            )


def test_bwd_dq_device_guard_switches_to_cuda1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING_CUTE_FULL_DQ", raising=False)
    monkeypatch.delenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raising=False)
    cuda1 = torch.device("cuda:1")
    active_dev: list[torch.device] = [torch.device("cuda:0")]
    events: list[tuple[str, torch.device]] = []
    launched_args: list[tuple[object, ...]] = []

    @contextlib.contextmanager
    def _fake_cuda_device(dev: torch.device):
        prev = active_dev[0]
        active_dev[0] = dev
        events.append(("enter", dev))
        try:
            yield
        finally:
            active_dev[0] = prev
            events.append(("exit", dev))

    def _fake_capturing() -> bool:
        events.append(("capturing", active_dev[0]))
        return False

    def _fake_compiled(*args) -> None:
        events.append(("launch", active_dev[0]))
        launched_args.append(args)

    def _fake_compile(**_kw):
        events.append(("compile", active_dev[0]))
        return _fake_compiled

    t_full = _make_tensors(B=1, S=2048, E=1024)
    q, k, v, rel, proj, do, lse, delta, fk, valid = t_full
    grad_q = torch.empty_like(q)
    grad_r = torch.empty_like(rel)

    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(torch.Tensor, "device", new_callable=mock.PropertyMock, return_value=cuda1),
        mock.patch.object(bwd_dq, "is_sm120_gpu", return_value=True),
        mock.patch.object(bwd_dq, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "device", side_effect=_fake_cuda_device),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", side_effect=_fake_capturing),
        mock.patch.object(bwd_dq, "compile_sm120_warpspec_factored_bwd_dq", side_effect=_fake_compile),
    ):
        assert (
            bwd_dq.can_use_sm120_warpspec_factored_bwd_dq(
                *t_full, window_fits_extent=False, compute_dq=True, compute_dr=True
            )
            is True
        )
        assert ("capturing", cuda1) in events

        events.clear()
        bwd_dq.launch_sm120_warpspec_factored_bwd_dq(
            q, k, v, rel, proj, do, lse, delta, grad_q, grad_r, fk, valid, 0.125
        )
        assert events == [
            ("enter", cuda1),
            ("compile", cuda1),
            ("launch", cuda1),
            ("exit", cuda1),
        ]

        # When grad_q is None (compute_dq=False, compute_dr=True), passes concrete query buffer without allocating
        events.clear()
        launched_args.clear()
        bwd_dq.launch_sm120_warpspec_factored_bwd_dq(
            q, k, v, rel, proj, do, lse, delta, None, grad_r, fk, valid, 0.125
        )
        assert launched_args[0][8] is q

        events.clear()
        bwd_dq.warm_sm120_warpspec_factored_bwd_dq(
            dtype=torch.bfloat16, head_dim=128, d_rel=16, gqa_groups=3, device=cuda1
        )
        assert events[0] == ("enter", cuda1)
        assert events[-1] == ("exit", cuda1)
        assert events.count(("compile", cuda1)) == 12


def test_bwd_dq_warmup_compiles_all_reachable_grad_and_mask_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HALO_INKLING_CUTE_FULL_DQ", raising=False)
    monkeypatch.delenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raising=False)
    compiled_calls: list[dict[str, object]] = []

    with (
        mock.patch.object(bwd_dq, "is_sm120_gpu", return_value=True),
        mock.patch.object(bwd_dq, "_check_cute_deps", return_value=True),
        mock.patch.object(torch.cuda, "device", side_effect=lambda _dev: contextlib.nullcontext()),
        mock.patch.object(
            bwd_dq,
            "compile_sm120_warpspec_factored_bwd_dq",
            side_effect=lambda **kw: compiled_calls.append(kw),
        ),
    ):
        bwd_dq.warm_sm120_warpspec_factored_bwd_dq(
            dtype=torch.bfloat16, head_dim=128, d_rel=16, gqa_groups=3, device=torch.device("cuda:0")
        )
        got = {
            (c["compute_dq"], c["compute_dr"], c["has_valid_mask"], c["interior_fast"])
            for c in compiled_calls
        }
        expected = {
            (compute_dq, compute_dr, has_valid_mask, interior_fast)
            for compute_dq, compute_dr in ((True, True), (True, False), (False, True))
            for has_valid_mask in (False, True)
            for interior_fast in (False, True)
        }
        assert len(compiled_calls) == 12
        assert got == expected

        for raw, interior_fast in (("on", True), ("off", False)):
            compiled_calls.clear()
            monkeypatch.setenv("HALO_INKLING_ATTN_DQ_INTERIOR_FAST", raw)
            bwd_dq.warm_sm120_warpspec_factored_bwd_dq(
                dtype=torch.bfloat16, head_dim=128, d_rel=16, gqa_groups=3, device=torch.device("cuda:0")
            )
            assert len(compiled_calls) == 6
            assert {c["interior_fast"] for c in compiled_calls} == {interior_fast}

        compiled_calls.clear()
        monkeypatch.setenv("HALO_INKLING_CUTE_FULL_DQ", "off")
        bwd_dq.warm_sm120_warpspec_factored_bwd_dq(
            dtype=torch.bfloat16, head_dim=128, d_rel=16, gqa_groups=3, device=torch.device("cuda:0")
        )
        assert compiled_calls == []


def test_bwd_dq_dispatch_routes_full_layers_and_skips_bias_prod(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("triton")
    from halo.models.attention import inkling2_relative_triton as ink_triton  # noqa: PLC0415

    B, H, H_KV, S, D, D_REL, E = 1, 6, 2, 128, 128, 16, 64
    q, k, v, rel, proj, do, lse, _, fk, _ = _make_tensors(
        B=B, H=H, H_KV=H_KV, S=S, D=D, D_REL=D_REL, E=E, transposed_qkv=False
    )
    lq = torch.full((B, S), S - 1, dtype=torch.int32)
    out = torch.zeros_like(do)
    sinks_3d = torch.zeros((B, H, S), dtype=q.dtype)
    empty_valid = torch.empty(0, dtype=torch.int8)
    empty_bias = torch.empty(0, dtype=q.dtype)

    class _FakeCtx:
        saved_tensors = (q, k, v, rel, proj, sinks_3d, out, lse, fk, lq, empty_valid, empty_bias)
        has_valid = False
        has_saved_bias = False
        used_nvfp4_warpspec = False
        ring_mode = "off"
        scaling = 1.0 / (D**0.5)
        window_fits_extent = False
        bwd_dq_cfg = (32, 16, 8, 2)
        bwd_dkdv_cfg = (32, 32, 8, 2)
        needs_input_grad = (True, True, True, True, False, False)

    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda *args, **kwargs: None

    calls: list[str] = []

    def _fake_dkdv(_q, _k, _v, _r, _p, _do, _lse, _d, gk, gv, *_rest, **_kw) -> None:
        gk.fill_(1.5)
        gv.fill_(2.5)
        calls.append("dkdv")

    def _fake_dq(_q, _k, _v, _r, _p, _do, _lse, _d, gq, gr, *_rest) -> None:
        assert gq is not None and gq.dtype == q.dtype
        assert gr is not None and gr.dtype == rel.dtype
        gq.fill_(3.5)
        gr.fill_(4.5)
        calls.append("dq")

    monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DQDR", "off")
    monkeypatch.setattr(ink_triton, "_inkling2_attn_bwd_preprocess_kernel", _NoopKernel())
    monkeypatch.setattr(ink_triton, "can_use_sm120_warpspec_factored_bwd_dq", lambda *a, **kw: True)
    monkeypatch.setattr(ink_triton, "can_use_sm120_warpspec_factored_dkdv", lambda *a, **kw: True)
    monkeypatch.setattr(ink_triton, "launch_sm120_warpspec_factored_dkdv", _fake_dkdv)
    monkeypatch.setattr(ink_triton, "launch_sm120_warpspec_factored_bwd_dq", _fake_dq)
    monkeypatch.setattr(
        ink_triton,
        "_launch_causal_panel_bias_prod",
        mock.Mock(side_effect=AssertionError("bias_prod must be skipped on Q-stationary full-layer path")),
    )
    monkeypatch.setattr(
        ink_triton,
        "_launch_causal_panel_dr_contract",
        mock.Mock(side_effect=AssertionError("dr_contract must be skipped on Q-stationary full-layer path")),
    )

    grads = ink_triton._Inkling2RelativeTritonFactoredFn.backward(_FakeCtx(), do)
    grad_q, grad_k, grad_v, grad_r = grads[0], grads[1], grads[2], grads[3]
    assert calls == ["dkdv", "dq"]
    assert len(grads) == 16
    assert grad_q is not None and torch.all(grad_q == 3.5)
    assert grad_k is not None and torch.all(grad_k == 1.5)
    assert grad_v is not None and torch.all(grad_v == 2.5)
    assert grad_r is not None and torch.all(grad_r == 4.5)


def test_bwd_dq_forced_on_raises_when_companion_dkdv_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("triton")
    from halo.models.attention import inkling2_relative_triton as ink_triton  # noqa: PLC0415

    B, H, H_KV, S, D, D_REL, E = 1, 6, 2, 128, 128, 16, 64
    q, k, v, rel, proj, do, lse, _, fk, _ = _make_tensors(
        B=B, H=H, H_KV=H_KV, S=S, D=D, D_REL=D_REL, E=E, transposed_qkv=False
    )
    lq = torch.full((B, S), S - 1, dtype=torch.int32)
    out = torch.zeros_like(do)
    sinks_3d = torch.zeros((B, H, S), dtype=q.dtype)
    empty_valid = torch.empty(0, dtype=torch.int8)
    empty_bias = torch.empty(0, dtype=q.dtype)

    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda *args, **kwargs: None

    def _make_ctx(needs_dkdv: bool):
        class _FakeCtx:
            saved_tensors = (q, k, v, rel, proj, sinks_3d, out, lse, fk, lq, empty_valid, empty_bias)
            has_valid = False
            has_saved_bias = False
            used_nvfp4_warpspec = False
            ring_mode = "off"
            scaling = 1.0 / (D**0.5)
            window_fits_extent = False
            bwd_dq_cfg = (32, 16, 8, 2)
            bwd_dkdv_cfg = (32, 32, 8, 2)
            needs_input_grad = (True, needs_dkdv, needs_dkdv, True, False, False)

        return _FakeCtx()

    dq_calls: list[str] = []

    def _fake_dq(_q, _k, _v, _r, _p, _do, _lse, _d, gq, gr, *_rest) -> None:
        assert gq is not None and gr is not None
        gq.fill_(2.0)
        gr.fill_(3.0)
        dq_calls.append("dq")

    monkeypatch.setenv("HALO_INKLING2_WARPSPEC_DQDR", "off")
    monkeypatch.setattr(ink_triton, "_inkling2_attn_bwd_preprocess_kernel", _NoopKernel())
    monkeypatch.setattr(ink_triton, "can_use_sm120_warpspec_factored_bwd_dq", lambda *a, **kw: True)
    monkeypatch.setattr(ink_triton, "can_use_sm120_warpspec_factored_dkdv", lambda *a, **kw: False)
    monkeypatch.setattr(ink_triton, "launch_sm120_warpspec_factored_bwd_dq", _fake_dq)

    # Forced-on mode must fail loud when dK/dV are needed and companion Sm120WarpSpecFactoredBwdDkDv is unavailable.
    monkeypatch.setenv("HALO_INKLING_CUTE_FULL_DQ", "on")
    with pytest.raises(RuntimeError, match="HALO_INKLING_CUTE_FULL_DQ=on"):
        ink_triton._Inkling2RelativeTritonFactoredFn.backward(_make_ctx(needs_dkdv=True), do)

    # When dK/dV are not needed, forced-on mode still enters Sm120WarpSpecFactoredBwdDq cleanly.
    grads = ink_triton._Inkling2RelativeTritonFactoredFn.backward(_make_ctx(needs_dkdv=False), do)
    assert dq_calls == ["dq"]
    assert grads[0] is not None and torch.all(grads[0] == 2.0)
    assert grads[1] is None and grads[2] is None
    assert grads[3] is not None and torch.all(grads[3] == 3.0)


def test_compile_warpspec_bwd_dq_uses_aot_disk_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []
    sentinel = object()

    def _fake_load_or_compile(name, key_parts, source_paths, compile_fn):
        calls.append((name, key_parts, list(source_paths), callable(compile_fn)))
        return sentinel

    monkeypatch.setattr(bwd_dq, "_bwd_dq_compile_cache", {})
    monkeypatch.setattr(bwd_dq, "load_or_compile_cute_dsl", _fake_load_or_compile)

    got = bwd_dq.compile_sm120_warpspec_factored_bwd_dq(
        dtype=torch.bfloat16,
        head_dim=128,
        d_rel=16,
        gqa_groups=3,
        compute_dq=True,
        compute_dr=True,
        has_valid_mask=False,
        interior_fast=False,
    )
    assert got is sentinel
    assert len(calls) == 1
    assert calls[0][0] == "sm120_warpspec_factored_bwd_dq"
    assert calls[0][1] == (str(torch.bfloat16), 128, 16, 3, True, True, False, False)
    assert calls[0][2] == [bwd_dq.__file__]
    assert calls[0][3] is True

    # Second call hits in-process cache without touching disk cache helper again.
    got2 = bwd_dq.compile_sm120_warpspec_factored_bwd_dq(
        dtype=torch.bfloat16,
        head_dim=128,
        d_rel=16,
        gqa_groups=3,
        compute_dq=True,
        compute_dr=True,
        has_valid_mask=False,
        interior_fast=False,
    )
    assert got2 is sentinel
    assert len(calls) == 1


@pytest.mark.skipif(shutil.which("cuobjdump") is None, reason="cuobjdump not available")
def test_warpspec_bwd_dq_offline_sm120a_sass_zero_spill_zero_atomic() -> None:
    if not bwd_dq._check_cute_deps():
        pytest.skip("CuTe-DSL / quack / flash_attn.cute dependencies not installed")

    with tempfile.TemporaryDirectory() as tmpdir:
        for dt, compute_dq, compute_dr, has_valid in (
            (torch.bfloat16, True, True, False),
            (torch.bfloat16, True, True, True),
            (torch.bfloat16, True, False, False),
            (torch.bfloat16, False, True, False),
            (torch.float16, True, True, False),
        ):
            tag = f"{str(dt).split('.')[-1]}_{int(compute_dq)}_{int(compute_dr)}_{int(has_valid)}"
            dump_dir = Path(tmpdir) / tag
            dump_dir.mkdir(parents=True, exist_ok=True)
            bwd_dq.compile_sm120_warpspec_factored_bwd_dq(
                dtype=dt,
                head_dim=128,
                d_rel=16,
                gqa_groups=3,
                compute_dq=compute_dq,
                compute_dr=compute_dr,
                has_valid_mask=has_valid,
                interior_fast=False,
                extra_options=f"--keep-cubin --gpu-arch sm_120a --dump-dir {dump_dir}",
            )
            cubins = sorted(glob.glob(f"{dump_dir}/*.cubin"))
            assert cubins, f"No cubin emitted for {tag}"
            cubin = cubins[-1]
            res = subprocess.check_output(["cuobjdump", "-res-usage", cubin], text=True)
            sass = subprocess.check_output(["cuobjdump", "-sass", cubin], text=True)
            reg_m = re.search(r"REG:(\d+)", res)
            assert reg_m is not None and int(reg_m.group(1)) <= 168, f"{tag} REG too high: {res}"
            assert "STACK:0" in res and "LOCAL:0" in res, f"{tag} spill: {res}"
            assert len(re.findall(r"\bSTL\b", sass)) == 0, f"{tag} emitted STL"
            assert len(re.findall(r"\bLDL\b", sass)) == 0, f"{tag} emitted LDL"
            assert "UTMALDG" in sass and "HMMA" in sass, f"{tag} missing TMA/HMMA"
            assert "REDG" not in sass and "ATOMG" not in sass, f"{tag} must emit zero global atomics"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
