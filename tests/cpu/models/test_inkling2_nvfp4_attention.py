"""CPU checks for opt-in Inkling 2 NVFP4 factored attention dispatch."""

from __future__ import annotations

import inspect
from unittest import mock

import pytest
import torch

from halo.env import (
    inkling_nvfp4_attn_layer_policy,
    inkling_nvfp4_attn_min_seq,
    inkling_nvfp4_attn_mode,
    inkling_nvfp4_attn_p_sr_mode,
    inkling_nvfp4_attn_reuse_max_seq,
)
from halo.models.attention import inkling2_relative_triton as attn
from halo.models.attention import sm120_nvfp4_warpspec_attn as nvfp4


def _inputs(*, batch: int, seq: int):
    q = torch.empty((batch, 1, seq, 128), dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    rel = torch.empty((batch, seq, 1, 16), dtype=torch.bfloat16)
    proj = torch.empty((16, 64), dtype=torch.bfloat16)
    sinks = torch.empty((batch, 1, seq), dtype=torch.bfloat16)
    first_k = torch.empty((batch, seq), dtype=torch.int32)
    return q, k, v, rel, proj, sinks, first_k, None


def test_nvfp4_attention_default_off_and_per_row_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING_NVFP4_ATTN", raising=False)
    monkeypatch.delenv("HALO_INKLING_NVFP4_ATTN_MIN_SEQ", raising=False)
    assert inkling_nvfp4_attn_mode() == "off"
    assert inkling_nvfp4_attn_min_seq() == 8192
    assert nvfp4.can_use_sm120_nvfp4_warpspec_attn(*_inputs(batch=1, seq=4096)) is False

    with (
        mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True),
        mock.patch.object(nvfp4, "is_sm120_gpu", return_value=True),
        mock.patch.object(torch.compiler, "is_compiling", return_value=False),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN", "all")
        assert nvfp4.can_use_sm120_nvfp4_warpspec_attn(*_inputs(batch=8, seq=1024)) is False
        assert nvfp4.can_use_sm120_nvfp4_warpspec_attn(*_inputs(batch=1, seq=4096)) is False
        assert nvfp4.can_use_sm120_nvfp4_warpspec_attn(*_inputs(batch=1, seq=8192)) is True
        monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_MIN_SEQ", "4096")
        assert nvfp4.can_use_sm120_nvfp4_warpspec_attn(*_inputs(batch=1, seq=2048)) is False
        assert nvfp4.can_use_sm120_nvfp4_warpspec_attn(*_inputs(batch=1, seq=4096)) is True
        monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN", "off")
        assert nvfp4.can_use_sm120_nvfp4_warpspec_attn(*_inputs(batch=1, seq=4096)) is False


def test_nvfp4_attention_reuse_rounding_and_layer_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_INKLING_NVFP4_ATTN_REUSE_MAX_SEQ", raising=False)
    monkeypatch.delenv("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", raising=False)
    monkeypatch.delenv("HALO_INKLING_NVFP4_ATTN_P_SR", raising=False)
    assert inkling_nvfp4_attn_reuse_max_seq() == 8192
    assert inkling_nvfp4_attn_layer_policy() == "all"
    assert inkling_nvfp4_attn_p_sr_mode() == "off"
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_REUSE_MAX_SEQ", "0")
    assert inkling_nvfp4_attn_reuse_max_seq() == 0
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", "sliding_only")
    assert attn._nvfp4_layer_allowed(4, True) is True
    assert attn._nvfp4_layer_allowed(5, True) is False
    assert attn._nvfp4_layer_allowed(5, False) is False
    assert attn._nvfp4_layer_allowed(None, True) is False
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", "skip_ends")
    assert attn._nvfp4_layer_allowed(1, True) is True
    for layer_idx in (None, 0, 46, 47):
        assert attn._nvfp4_layer_allowed(layer_idx, True) is False
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", "hybrid_full_pvbwd")
    assert inkling_nvfp4_attn_layer_policy() == "hybrid_full_pvbwd"
    assert attn._nvfp4_layer_allowed(4, True) is True
    assert attn._nvfp4_layer_allowed(5, False) is True
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", "full_only")
    assert inkling_nvfp4_attn_layer_policy() == "full_only"
    assert sum(attn._nvfp4_layer_allowed(i, i % 6 != 5) for i in range(48)) == 8
    assert attn._nvfp4_layer_allowed(5, True) is True
    assert attn._nvfp4_layer_allowed(None, False) is False
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_P_SR", "all")
    assert inkling_nvfp4_attn_p_sr_mode() == "all"
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_P_SR", "off")
    assert inkling_nvfp4_attn_p_sr_mode() == "off"


@pytest.mark.parametrize("window_fits_extent, expected_qk", [(True, True), (False, False)])
def test_nvfp4_hybrid_full_pvbwd_dispatches_per_layer(
    monkeypatch: pytest.MonkeyPatch, window_fits_extent: bool, expected_qk: bool
) -> None:
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN", "pv_bwd")
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", "hybrid_full_pvbwd")
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_MIN_SEQ", "2048")
    q, k, v, rel, proj, sinks, first_k, _ = _inputs(batch=1, seq=2048)
    prep = tuple(torch.empty(0) for _ in range(9))
    with (
        mock.patch.object(attn, "can_use_sm120_nvfp4_warpspec_attn", return_value=True),
        mock.patch.object(attn, "launch_sm120_nvfp4_warpspec_fwd", return_value=prep) as launch,
    ):
        ctx = mock.Mock()
        attn._Inkling2RelativeTritonFactoredFn.forward(
            ctx,
            q,
            k,
            v,
            rel,
            proj,
            sinks.unsqueeze(-1),
            first_k,
            first_k,
            None,
            1.0,
            window_fits_extent,
            4 if window_fits_extent else 5,
            (64, 64, 4, 1),
            (64, 64, 4, 1),
            (64, 64, 4, 1),
            64,
        )
    assert launch.call_args.kwargs["nvfp4_qk"] is expected_qk
    assert ctx.nvfp4_qk is expected_qk


@pytest.mark.parametrize("needs_grad", [False, True])
def test_nvfp4_backward_returns_one_gradient_per_forward_input(
    monkeypatch: pytest.MonkeyPatch, needs_grad: bool
) -> None:
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN", "all")
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_MIN_SEQ", "2048")
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", "all")
    q, k, v, rel, proj, sinks, first_k, _ = _inputs(batch=1, seq=2048)
    grad_q = torch.empty_like(q)
    prep = tuple(torch.empty(0) for _ in range(9))
    with (
        mock.patch.object(attn, "can_use_sm120_nvfp4_warpspec_attn", return_value=True),
        mock.patch.object(attn, "launch_sm120_nvfp4_warpspec_fwd", return_value=prep),
        mock.patch.object(attn, "launch_sm120_nvfp4_warpspec_bwd", return_value=(grad_q, None, None, None, None)),
    ):
        ctx = mock.Mock()
        attn._Inkling2RelativeTritonFactoredFn.forward(
            ctx,
            q,
            k,
            v,
            rel,
            proj,
            sinks.unsqueeze(-1),
            first_k,
            first_k,
            None,
            1.0,
            True,
            5,
            (64, 64, 4, 1),
            (64, 64, 4, 1),
            (64, 64, 4, 1),
            64,
        )
        ctx.saved_tensors = ctx.save_for_backward.call_args.args
        ctx.needs_input_grad = (needs_grad,) + (False,) * 15
        result = attn._Inkling2RelativeTritonFactoredFn.backward(ctx, torch.empty((1, 2048, 1, 128)))
    forward_inputs = len(inspect.signature(attn._Inkling2RelativeTritonFactoredFn.forward).parameters) - 1
    assert len(result) == forward_inputs == 16
    assert result[0] is (grad_q if needs_grad else None)


def test_nvfp4_forward_releases_quantization_above_reuse_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN", "all")
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_MIN_SEQ", "2048")
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_REUSE_MAX_SEQ", "2048")
    monkeypatch.setenv("HALO_INKLING_NVFP4_ATTN_LAYER_POLICY", "all")
    prep = tuple(torch.empty(0) for _ in range(9))
    with (
        mock.patch.object(attn, "can_use_sm120_nvfp4_warpspec_attn", return_value=True),
        mock.patch.object(attn, "launch_sm120_nvfp4_warpspec_fwd", return_value=prep),
    ):
        for seq, retained in ((2048, True), (4096, False)):
            q, k, v, rel, proj, sinks, first_k, _ = _inputs(batch=1, seq=seq)
            ctx = mock.Mock()
            attn._Inkling2RelativeTritonFactoredFn.forward(
                ctx,
                q,
                k,
                v,
                rel,
                proj,
                sinks.unsqueeze(-1),
                first_k,
                first_k,
                None,
                1.0,
                True,
                5,
                (64, 64, 4, 1),
                (64, 64, 4, 1),
                (64, 64, 4, 1),
                64,
            )
            saved = ctx.save_for_backward.call_args.args
            assert len(saved) == (12 + len(prep) if retained else 12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
