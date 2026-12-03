#!/usr/bin/env python
"""CPU parity, edge-case, and autograd-fallback tests for SwiGLU backward post-BF16 amax partial propagation
to downstream SM120 NVFP4 gate/up ``dX`` quantization."""

from __future__ import annotations

import ast
import copy
import inspect
import math
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.env import env_pinned, sm120_dense_lowp_bwd_sr, sm120_dense_lowp_min_rows, sm120_swiglu_bwd_amax_enabled
from halo.kernels import fused_lora, fused_transformer, sm120_dense_lowp
from halo.kernels.fused_lora import clear_packed_weight_cache, fused_grouped_projection
from halo.kernels.fused_transformer import (
    _collect_swiglu_bwd_amax_partials_ref,
    _swiglu_backward_recompute_2d,
    _swiglu_launch,
    fused_packed_swiglu_down_proj,
)
from halo.kernels.sm120_dense_lowp import (
    attach_amax_partials,
    clear_sm120_dense_weight_cache,
    compute_nvfp4_per_tensor_scale,
    find_verified_amax_partials,
    quantize_nvfp4_blocked_ref,
    sm120_dense_linear_bwd_dx_ref,
    sm120_dense_linear_fwd_ref,
    supports_swiglu_bwd_amax,
)
from halo.models.families.qwen3 import apply_qwen3_patches


def _assert_pts_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape == (1,)
    assert actual.dtype == expected.dtype == torch.float32
    if torch.isnan(expected).item():
        assert torch.isnan(actual).item(), f"expected NaN pts, got {actual.item()!r}"
        return
    assert not torch.isnan(actual).item(), f"unexpected NaN pts, expected {expected.item()!r}"
    actual_bits = actual.contiguous().view(torch.int32).item()
    expected_bits = expected.contiguous().view(torch.int32).item()
    assert actual_bits == expected_bits, (
        f"pts bits mismatch: actual={actual.item()!r} (0x{actual_bits & 0xFFFFFFFF:08x}) "
        f"vs expected={expected.item()!r} (0x{expected_bits & 0xFFFFFFFF:08x})"
    )


def _tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=192,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(cfg)


@contextmanager
def _emulate_sm120_cpu_with_partial_tracking(
    monkeypatch,
    *,
    mode: str = "hybrid",
    use_sr: bool = True,
    seed: int = 2026,
):
    formats = {"hybrid": ("mxfp8", "nvfp4"), "mxfp8": ("mxfp8", "mxfp8"), "nvfp4": ("nvfp4", "nvfp4")}[mode]
    fwd_fmt, bwd_fmt = formats
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sr_counter = torch.tensor([1], dtype=torch.int32)
    records: list[dict[str, object]] = []

    def fake_supports(x_2d, weight, bias=None, *, mode=None):
        if x_2d.ndim != 2 or weight.ndim != 2 or weight.requires_grad:
            return False
        if x_2d.shape[0] < sm120_dense_lowp_min_rows():
            return False
        return weight.shape[0] % 128 == 0 and weight.shape[1] % 128 == 0

    def fake_fwd(x_2d, weight, bias=None):
        if fake_supports(x_2d, weight, bias):
            return sm120_dense_linear_fwd_ref(x_2d, weight, bias, quant_format=fwd_fmt)
        return F.linear(x_2d, weight, bias)

    def fake_bwd(grad_out_2d, weight, *, amax_partials=None):
        if fake_supports(grad_out_2d, weight):
            bwd_sr = bwd_fmt == "nvfp4" and sm120_dense_lowp_bwd_sr()
            if bwd_fmt == "nvfp4":
                e4m3_cap = 448.0 if bwd_sr else 256.0
                pts = compute_nvfp4_per_tensor_scale(
                    grad_out_2d,
                    e4m3_cap=e4m3_cap,
                    use_sr=bwd_sr,
                    seed_counter=sr_counter,
                    amax_partials=amax_partials,
                )
            else:
                pts = None
            records.append(
                {
                    "shape": tuple(grad_out_2d.shape),
                    "weight_shape": tuple(weight.shape),
                    "used_partials": amax_partials is not None,
                    "partials_len": None if amax_partials is None else int(amax_partials.numel()),
                    "pts": None if pts is None else pts.clone(),
                    "sr_counter": int(sr_counter.item()),
                }
            )
            return sm120_dense_linear_bwd_dx_ref(
                grad_out_2d,
                weight,
                quant_format=bwd_fmt,
                use_sr=bwd_sr,
                generator=gen,
                amax_partials=amax_partials,
            )
        return torch.mm(grad_out_2d, weight)

    monkeypatch.setattr(sm120_dense_lowp, "supports_sm120_dense_lowp", fake_supports)
    monkeypatch.setattr(sm120_dense_lowp, "sm120_dense_linear_fwd", fake_fwd)
    monkeypatch.setattr(sm120_dense_lowp, "sm120_dense_linear_bwd_dx", fake_bwd)
    monkeypatch.setattr(fused_lora, "supports_sm120_dense_lowp", fake_supports)
    monkeypatch.setattr(fused_lora, "supports_fused_lora_triton", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(fused_lora, "sm120_dense_linear_fwd", fake_fwd)
    monkeypatch.setattr(fused_lora, "sm120_dense_linear_bwd_dx", fake_bwd)
    monkeypatch.setattr(fused_transformer, "sm120_dense_linear_fwd", fake_fwd)
    monkeypatch.setattr(fused_transformer, "sm120_dense_linear_bwd_dx", fake_bwd)
    with (
        env_pinned("HALO_SM120_DENSE_LOWP", mode),
        env_pinned("HALO_SM120_DENSE_LOWP_BWD_SR", "1" if use_sr else "0"),
        env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
    ):
        yield records, sr_counter


# ---------------------------------------------------------------------------
# 1. Env Toggle & Support Predicates
# ---------------------------------------------------------------------------


def test_sm120_swiglu_bwd_amax_env_toggle(monkeypatch):
    monkeypatch.delenv("HALO_SM120_SWIGLU_BWD_AMAX", raising=False)
    monkeypatch.delenv("HALO_SM120_DENSE_LOWP", raising=False)
    assert sm120_swiglu_bwd_amax_enabled() is True

    for raw, expected in (
        ("0", False),
        ("false", False),
        ("off", False),
        ("no", False),
        ("1", True),
        ("true", True),
        ("on", True),
        ("yes", True),
        ("invalid_flag", True),
    ):
        with env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", raw):
            assert sm120_swiglu_bwd_amax_enabled() is expected

    x_bf16 = torch.randn((16, 128), dtype=torch.bfloat16)
    assert supports_swiglu_bwd_amax(x_bf16) is True
    assert supports_swiglu_bwd_amax(x_bf16.float()) is False
    assert supports_swiglu_bwd_amax(torch.empty((0, 128), dtype=torch.bfloat16)) is False
    assert supports_swiglu_bwd_amax(torch.empty((16, 0), dtype=torch.bfloat16)) is False

    with env_pinned("HALO_SM120_DENSE_LOWP", "mxfp8"):
        assert supports_swiglu_bwd_amax(x_bf16) is False
    with env_pinned("HALO_SM120_DENSE_LOWP", "off"):
        assert supports_swiglu_bwd_amax(x_bf16) is False
    with env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", "0"):
        assert supports_swiglu_bwd_amax(x_bf16) is False
        attach_amax_partials(x_bf16, torch.tensor([999.0], dtype=torch.float32))
        assert find_verified_amax_partials(x_bf16, expected_dtype=torch.bfloat16) is None
        # With toggle off, compute_nvfp4_per_tensor_scale must ignore passed partials and rescan x_bf16.
        pts_off = compute_nvfp4_per_tensor_scale(
            x_bf16, e4m3_cap=448.0, use_sr=False, amax_partials=torch.tensor([999.0], dtype=torch.float32)
        )
        pts_full = compute_nvfp4_per_tensor_scale(x_bf16, e4m3_cap=448.0, use_sr=False)
        _assert_pts_bitwise_equal(pts_off, pts_full)


# ---------------------------------------------------------------------------
# 2. Post-BF16 Rounding Falsifier (Never Pre-BF16!)
# ---------------------------------------------------------------------------


def test_swiglu_bwd_amax_uses_exact_post_bf16_rounded_values():
    """Verify partials are computed on the exact post-BF16-rounded dY written to memory, never pre-BF16 fp32."""
    # Case A: finite fp32 value that rounds UP in BF16 (1.005 -> 1.0078125).
    # At gate = 0, sig = 0.5, dgate = dout * up * 0.5, dup = 0.
    gate = torch.zeros((4, 64), dtype=torch.bfloat16)
    up = torch.full((4, 64), 2.0, dtype=torch.bfloat16)
    # Choose dout = 1.005 in fp32 -> bf16 1.0078125; better yet use gate=1.0 so dgate_fp32 has non-bf16 low bits.
    gate.fill_(1.0)
    up.fill_(1.0)
    dout = torch.full((4, 64), 1.0, dtype=torch.bfloat16)
    d_gu = torch.empty((4, 128), dtype=torch.bfloat16)
    _, partials = _swiglu_backward_recompute_2d(
        gate, up, dout, d_gu[:, :64], d_gu[:, 64:], need_act=False, emit_amax=True
    )
    assert partials is not None
    sig = torch.sigmoid(gate.float())
    pre_bf16_dgate = dout.float() * up.float() * (sig * (1.0 + gate.float() * (1.0 - sig)))
    pre_bf16_dup = dout.float() * gate.float() * sig
    pre_bf16_max = float(torch.maximum(pre_bf16_dgate.abs().amax(), pre_bf16_dup.abs().amax()).item())
    post_bf16_max = float(d_gu.abs().amax().float().item())
    assert pre_bf16_max != post_bf16_max, "test input must separate pre-BF16 fp32 max from post-BF16 max"
    assert float(partials.amax().item()) == post_bf16_max
    pts_partial = compute_nvfp4_per_tensor_scale(d_gu, e4m3_cap=448.0, amax_partials=partials)
    pts_full = compute_nvfp4_per_tensor_scale(d_gu, e4m3_cap=448.0)
    _assert_pts_bitwise_equal(pts_partial, pts_full)

    # Case B: finite fp32 dgate overflows BF16 to +Inf (~3.39e38 is finite in fp32, Inf in BF16).
    gate_ov = torch.zeros((4, 64), dtype=torch.bfloat16)
    up_ov = torch.full((4, 64), 3.3895313892515355e38, dtype=torch.bfloat16)
    dout_ov = torch.full((4, 64), 2.5, dtype=torch.bfloat16)
    d_gu_ov = torch.empty((4, 128), dtype=torch.bfloat16)
    _, partials_ov = _swiglu_backward_recompute_2d(
        gate_ov, up_ov, dout_ov, d_gu_ov[:, :64], d_gu_ov[:, 64:], need_act=False, emit_amax=True
    )
    assert partials_ov is not None
    assert torch.isinf(d_gu_ov[:, :64]).all()
    pts_ov_part = compute_nvfp4_per_tensor_scale(d_gu_ov, e4m3_cap=448.0, amax_partials=partials_ov)
    pts_ov_full = compute_nvfp4_per_tensor_scale(d_gu_ov, e4m3_cap=448.0)
    assert torch.isinf(pts_ov_part).item() and pts_ov_part.item() > 0
    _assert_pts_bitwise_equal(pts_ov_part, pts_ov_full)


# ---------------------------------------------------------------------------
# 3. Exhaustive Partial-Reduction Matrix (Empty, Partial, NaN, +/-Inf, -0.0, Normal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_rows", "width"),
    [
        (0, 64),
        (1, 64),
        (3, 64),
        (4, 128),
        (7, 512),
        (9, 576),
        (5, 1088),
        (13, 1152),
        (17, 1600),
        (16, 1024),
    ],
)
@pytest.mark.parametrize(
    "case",
    [
        "normal",
        "all_pos_zero",
        "all_neg_zero",
        "mixed_signed_zero",
        "pos_inf_gate",
        "neg_inf_up",
        "nan_gate_only",
        "nan_up_boundary_tile",
        "nan_and_inf_same_tile",
        "nan_and_inf_diff_tiles",
        "max_at_last_valid_elem",
    ],
)
def test_swiglu_bwd_amax_partial_reduction_matrix(n_rows: int, width: int, case: str):
    """Verify exact bitwise equality of global scale, packed NVFP4 nibbles/scales, and SR seed advance across
    empty, partial, boundary, signed-zero, infinite, NaN, and normal tiles in both ``_swiglu_launch`` regimes."""
    torch.manual_seed(n_rows * 131 + width * 17 + sum(ord(c) for c in case))
    d_gu = torch.empty((n_rows, 2 * width), dtype=torch.bfloat16)
    if n_rows > 0:
        if case == "normal":
            d_gu.copy_((torch.randn((n_rows, 2 * width)) * 3.25).to(torch.bfloat16))
        elif case == "all_pos_zero":
            d_gu.fill_(0.0)
        elif case == "all_neg_zero":
            d_gu.fill_(-0.0)
        elif case == "mixed_signed_zero":
            d_gu.fill_(0.0)
            d_gu[:, 1::2] = -0.0
        elif case == "pos_inf_gate":
            d_gu.copy_(torch.randn((n_rows, 2 * width)).to(torch.bfloat16))
            d_gu[0, 0] = float("inf")
        elif case == "neg_inf_up":
            d_gu.copy_(torch.randn((n_rows, 2 * width)).to(torch.bfloat16))
            d_gu[-1, width + width - 1] = float("-inf")
        elif case == "nan_gate_only":
            d_gu.fill_(1.25)
            d_gu[0, 0] = float("nan")
        elif case == "nan_up_boundary_tile":
            d_gu.copy_(torch.randn((n_rows, 2 * width)).to(torch.bfloat16))
            d_gu[-1, 2 * width - 1] = float("nan")
        elif case == "nan_and_inf_same_tile":
            d_gu.copy_(torch.randn((n_rows, 2 * width)).to(torch.bfloat16))
            d_gu[0, 0] = float("inf")
            d_gu[0, 1] = float("nan")
        elif case == "nan_and_inf_diff_tiles":
            d_gu.copy_(torch.randn((n_rows, 2 * width)).to(torch.bfloat16))
            d_gu[0, 0] = float("-inf")
            d_gu[-1, 2 * width - 1] = float("nan")
        elif case == "max_at_last_valid_elem":
            d_gu.copy_((torch.randn((n_rows, 2 * width)) * 0.25).to(torch.bfloat16))
            d_gu[-1, 2 * width - 1] = -93.5

    if n_rows > 0:
        partials = _collect_swiglu_bwd_amax_partials_ref(d_gu[:, :width], d_gu[:, width:])
        (grid_m, grid_n), _, _ = _swiglu_launch(n_rows, width)
        assert partials.shape == (grid_m * grid_n,)
        assert partials.dtype == torch.float32
    else:
        partials = None

    for e4m3_cap, use_sr, use_four_six in ((448.0, True, False), (256.0, False, True), (448.0, False, False)):
        seed_full = torch.tensor([17], dtype=torch.int32)
        seed_part = torch.tensor([17], dtype=torch.int32)
        pts_full = compute_nvfp4_per_tensor_scale(d_gu, e4m3_cap=e4m3_cap, use_sr=use_sr, seed_counter=seed_full)
        pts_part = compute_nvfp4_per_tensor_scale(
            d_gu, e4m3_cap=e4m3_cap, use_sr=use_sr, seed_counter=seed_part, amax_partials=partials
        )
        _assert_pts_bitwise_equal(pts_part, pts_full)
        assert torch.equal(seed_part, seed_full)
        assert int(seed_part.item()) == (18 if use_sr else 17)

        # Compare packed NVFP4 nibbles, blocked E4M3 scales, and pts across two consecutive replays.
        gen_full = torch.Generator(device="cpu").manual_seed(909)
        gen_part = torch.Generator(device="cpu").manual_seed(909)
        for _ in range(2):
            q_f, sf_f, pts_qf = quantize_nvfp4_blocked_ref(
                d_gu, use_sr=use_sr, use_four_six=use_four_six, generator=gen_full
            )
            q_p, sf_p, pts_qp = quantize_nvfp4_blocked_ref(
                d_gu, use_sr=use_sr, use_four_six=use_four_six, generator=gen_part, amax_partials=partials
            )
            _assert_pts_bitwise_equal(pts_qp, pts_qf)
            assert torch.equal(q_p, q_f)
            assert torch.equal(sf_p.view(torch.uint8), sf_f.view(torch.uint8))


def test_swiglu_bwd_amax_empty_cols_falls_back_cleanly():
    empty_cols = torch.empty((8, 0), dtype=torch.bfloat16)
    seed_a = torch.tensor([5], dtype=torch.int32)
    seed_b = torch.tensor([5], dtype=torch.int32)
    pts_a = compute_nvfp4_per_tensor_scale(empty_cols, e4m3_cap=448.0, use_sr=True, seed_counter=seed_a)
    pts_b = compute_nvfp4_per_tensor_scale(
        empty_cols, e4m3_cap=448.0, use_sr=True, seed_counter=seed_b, amax_partials=torch.tensor([12.0])
    )
    _assert_pts_bitwise_equal(pts_a, torch.tensor([1e-12], dtype=torch.float32))
    _assert_pts_bitwise_equal(pts_b, pts_a)
    assert int(seed_a.item()) == int(seed_b.item()) == 6


# ---------------------------------------------------------------------------
# 4. Autograd-Edge Propagation, Rejection on Mutation/Accumulation/Cast/Hook
# ---------------------------------------------------------------------------


def _build_mlp_lora_pair(*, dropout_p: float, seed: int = 11):
    torch.manual_seed(seed)
    mlp = nn.Module()
    mlp.gate_proj = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    mlp.up_proj = nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    mlp.down_proj = nn.Linear(256, 128, bias=False, dtype=torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=dropout_p,
        target_modules=["gate_proj", "up_proj", "down_proj"],
    )
    wrapped = get_peft_model(mlp, lora_cfg)
    with torch.no_grad():
        for name, param in wrapped.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    return wrapped.base_model.model, copy.deepcopy(wrapped.base_model.model)


def _run_packed_mlp_step(mlp, x_in, g_out, *, mode_fn):
    clear_packed_weight_cache(mlp)
    x = x_in.detach().clone().requires_grad_(True)
    down = mlp.down_proj
    adapter = down.active_adapters[0]
    w_down = down.base_layer.weight
    w_a = down.lora_A[adapter].weight
    w_b = down.lora_B[adapter].weight
    scaling = float(down.scaling[adapter])
    drop_mod = down.lora_dropout[adapter]
    drop_p = float(drop_mod.p) if isinstance(drop_mod, nn.Dropout) and down.training else 0.0

    def _body(inp: torch.Tensor) -> torch.Tensor:
        gate_up = fused_grouped_projection(mlp, "gate_up", (mlp.gate_proj, mlp.up_proj), inp)
        assert gate_up is not None
        return mode_fn(gate_up, w_down, w_a, w_b, scaling, drop_p)

    out = _body(x)
    out.backward(g_out)
    grads = {"x": x.grad.detach().clone()}
    for name, param in mlp.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"missing grad for {name}"
            grads[name] = param.grad.detach().clone()
    return out.detach().clone(), grads


@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
@pytest.mark.parametrize("ckpt_mode", ["none", "non_reentrant", "reentrant"])
def test_autograd_edge_direct_reuse_matches_baseline_bitwise(monkeypatch, dropout_p: float, ckpt_mode: str):
    """Direct ``fused_grouped_projection -> fused_packed_swiglu_down_proj`` edge reuses post-BF16 partials
    and produces bit-identical outputs, gradients, scales, and SR counter vs ``HALO_SM120_SWIGLU_BWD_AMAX=0``."""
    mlp_on, mlp_off = _build_mlp_lora_pair(dropout_p=dropout_p, seed=21)
    torch.manual_seed(31)
    x_in = torch.randn((2, 16, 128), dtype=torch.bfloat16)
    g_out = torch.randn((2, 16, 128), dtype=torch.bfloat16)

    def _run_model(mlp, flag_val: str):
        torch.manual_seed(777)
        with (
            env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", flag_val),
            _emulate_sm120_cpu_with_partial_tracking(monkeypatch, mode="hybrid", use_sr=True, seed=42) as (
                records,
                sr_counter,
            ),
        ):
            if ckpt_mode == "none":

                def mode_fn(gate_up, w_down, w_a, w_b, scaling, drop_p):
                    return fused_packed_swiglu_down_proj(gate_up, w_down, None, w_a, w_b, None, scaling, drop_p)

                out, grads = _run_packed_mlp_step(mlp, x_in, g_out, mode_fn=mode_fn)
            else:
                clear_packed_weight_cache(mlp)
                x = x_in.detach().clone().requires_grad_(True)
                down = mlp.down_proj
                adapter = down.active_adapters[0]
                w_down = down.base_layer.weight
                w_a = down.lora_A[adapter].weight
                w_b = down.lora_B[adapter].weight
                scaling = float(down.scaling[adapter])
                drop_mod = down.lora_dropout[adapter]
                drop_p = float(drop_mod.p) if isinstance(drop_mod, nn.Dropout) and down.training else 0.0

                def ckpt_fn(inp):
                    gu = fused_grouped_projection(mlp, "gate_up", (mlp.gate_proj, mlp.up_proj), inp)
                    return fused_packed_swiglu_down_proj(gu, w_down, None, w_a, w_b, None, scaling, drop_p)

                out = checkpoint(ckpt_fn, x, use_reentrant=(ckpt_mode == "reentrant"))
                out.backward(g_out)
                grads = {"x": x.grad.detach().clone()}
                for name, param in mlp.named_parameters():
                    if param.requires_grad:
                        grads[name] = param.grad.detach().clone()
                out = out.detach().clone()
            return out, grads, records, int(sr_counter.item())

    out_on, grads_on, rec_on, cnt_on = _run_model(mlp_on, "1")
    out_off, grads_off, rec_off, cnt_off = _run_model(mlp_off, "0")

    # Expect 2 bwd calls: down_proj (no partials) + gate_up (with partials when flag=1).
    assert len(rec_on) == len(rec_off) == 2
    assert rec_on[0]["used_partials"] is False
    assert rec_on[1]["used_partials"] is True
    assert rec_on[1]["partials_len"] == math.ceil(32 / 4) * math.ceil(256 / 1024)
    assert all(r["used_partials"] is False for r in rec_off)

    assert cnt_on == cnt_off
    _assert_pts_bitwise_equal(rec_on[1]["pts"], rec_off[1]["pts"])
    assert torch.equal(out_on, out_off)
    for key in grads_off:
        assert torch.equal(grads_on[key], grads_off[key]), f"grad mismatch on {key}"


@pytest.mark.parametrize(
    "mutation",
    [
        "fanout_swiglu_first",
        "fanout_extra_first",
        "fanout_double_swiglu",
        "cast_in_between",
        "hook_out_of_place",
        "hook_inplace_return",
        "hook_inplace_none",
    ],
)
def test_autograd_edge_falls_back_when_dy_modified_or_accumulated(monkeypatch, mutation: str):
    """Any gradient accumulation, intermediate cast, or backward hook must invalidate partial reuse and fall back
    cleanly to the full amax scan with bit-identical results."""
    mlp_on, mlp_off = _build_mlp_lora_pair(dropout_p=0.05, seed=53)
    torch.manual_seed(61)
    x_in = torch.randn((2, 16, 128), dtype=torch.bfloat16)
    g_out = torch.randn((2, 16, 128), dtype=torch.bfloat16)

    def make_mode_fn():
        def mode_fn(gate_up, w_down, w_a, w_b, scaling, drop_p):
            if mutation == "fanout_swiglu_first":
                y = fused_packed_swiglu_down_proj(gate_up, w_down, None, w_a, w_b, None, scaling, drop_p)
                return y + 0.5 * gate_up[..., :128].sin()
            if mutation == "fanout_extra_first":
                extra = 0.5 * gate_up[..., :128].sin()
                y = fused_packed_swiglu_down_proj(gate_up, w_down, None, w_a, w_b, None, scaling, drop_p)
                return extra + y
            if mutation == "fanout_double_swiglu":
                y1 = fused_packed_swiglu_down_proj(gate_up, w_down, None, w_a, w_b, None, scaling, drop_p)
                y2 = fused_packed_swiglu_down_proj(gate_up, w_down, None, w_a, w_b, None, scaling, drop_p)
                return y1 + y2
            if mutation == "cast_in_between":
                return fused_packed_swiglu_down_proj(
                    gate_up.float(), w_down, None, w_a, w_b, None, scaling, drop_p
                ).to(torch.bfloat16)
            if mutation == "hook_out_of_place":
                gate_up.register_hook(lambda g: g * 7.0)
                return fused_packed_swiglu_down_proj(gate_up, w_down, None, w_a, w_b, None, scaling, drop_p)
            if mutation == "hook_inplace_return":
                gate_up.register_hook(lambda g: g.mul_(7.0))
                return fused_packed_swiglu_down_proj(gate_up, w_down, None, w_a, w_b, None, scaling, drop_p)
            if mutation == "hook_inplace_none":

                def _inplace_hook(g: torch.Tensor) -> None:
                    g.mul_(7.0)

                gate_up.register_hook(_inplace_hook)
                return fused_packed_swiglu_down_proj(gate_up, w_down, None, w_a, w_b, None, scaling, drop_p)
            raise AssertionError(f"unknown mutation {mutation}")

        return mode_fn

    def _run_model(mlp, flag_val: str):
        torch.manual_seed(888)
        with (
            env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", flag_val),
            _emulate_sm120_cpu_with_partial_tracking(monkeypatch, mode="hybrid", use_sr=True, seed=99) as (
                records,
                sr_counter,
            ),
        ):
            out, grads = _run_packed_mlp_step(mlp, x_in, g_out, mode_fn=make_mode_fn())
            return out, grads, records, int(sr_counter.item())

    out_on, grads_on, rec_on, cnt_on = _run_model(mlp_on, "1")
    out_off, grads_off, rec_off, cnt_off = _run_model(mlp_off, "0")

    # Every mutation MUST reject partials on the gate_up backward edge.
    assert all(r["used_partials"] is False for r in rec_on), f"partials were wrongly reused under {mutation}: {rec_on}"
    assert cnt_on == cnt_off
    assert torch.equal(out_on, out_off)
    for key in grads_off:
        assert torch.equal(grads_on[key], grads_off[key]), f"grad mismatch under {mutation} on {key}"


def test_metadata_rejects_inplace_mutation_views_casts_and_fresh_tensors():
    """Verify ``find_verified_amax_partials`` never trusts raw pointer reuse or mutated/viewed/cast tensors."""
    t = torch.randn((8, 128), dtype=torch.bfloat16)
    partials = torch.tensor([1.5, 2.0], dtype=torch.float32)
    attach_amax_partials(t, partials)
    assert find_verified_amax_partials(t, expected_dtype=torch.bfloat16) is not None
    assert find_verified_amax_partials(t, expected_dtype=torch.float32) is None

    # Views and slices do not inherit edge metadata.
    assert find_verified_amax_partials(t.view(2, 4, 128)) is None
    assert find_verified_amax_partials(t[:, :64]) is None
    assert find_verified_amax_partials(t.transpose(0, 1)) is None

    # In-place mutation increments _version and immediately invalidates metadata.
    t.mul_(2.0)
    assert find_verified_amax_partials(t, expected_dtype=torch.bfloat16) is None

    # Fresh tensor with no attached metadata always returns None.
    fresh = torch.randn((8, 128), dtype=torch.bfloat16)
    assert find_verified_amax_partials(fresh, expected_dtype=torch.bfloat16) is None


# ---------------------------------------------------------------------------
# 5. End-to-End Tiny Qwen3 LoRA Multi-Step Bitwise Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_sr", [True, False])
def test_tiny_qwen3_lora_swiglu_amax_bitwise_parity(monkeypatch, use_sr: bool):
    """Two consecutive training steps on a patched 2-layer Qwen3 LoRA model produce bit-identical loss,
    parameter gradients, global scales, and SR seed counter with ``HALO_SM120_SWIGLU_BWD_AMAX=1`` vs ``0``."""
    apply_qwen3_patches()
    clear_packed_weight_cache()
    clear_sm120_dense_weight_cache()

    base = _tiny_qwen3(seed=73).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    m_on = get_peft_model(copy.deepcopy(base), lora_cfg)
    m_off = copy.deepcopy(m_on)
    with torch.no_grad():
        for (name, p_on), (_, p_off) in zip(m_on.named_parameters(), m_off.named_parameters(), strict=True):
            if "lora_B" in name:
                p_on.normal_(0.0, 0.05)
            p_off.copy_(p_on)

    torch.manual_seed(101)
    batches = [torch.randint(0, 192, (2, 16)) for _ in range(2)]

    def _run_two_steps(model, flag_val: str):
        torch.manual_seed(555)
        losses: list[torch.Tensor] = []
        step_grads: list[dict[str, torch.Tensor]] = []
        with (
            env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", flag_val),
            _emulate_sm120_cpu_with_partial_tracking(monkeypatch, mode="hybrid", use_sr=use_sr, seed=314) as (
                records,
                sr_counter,
            ),
        ):
            for input_ids in batches:
                model.zero_grad(set_to_none=True)
                out = model(input_ids=input_ids, labels=input_ids)
                out.loss.backward()
                losses.append(out.loss.detach().clone())
                step_grads.append(
                    {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
                )
            return losses, step_grads, records, int(sr_counter.item())

    losses_on, grads_on, rec_on, cnt_on = _run_two_steps(m_on, "1")
    losses_off, grads_off, rec_off, cnt_off = _run_two_steps(m_off, "0")

    # 2 layers x 2 steps = 4 gate_up partial-amax hits when ON; 0 when OFF.
    assert sum(1 for r in rec_on if r["used_partials"]) == 4
    assert sum(1 for r in rec_off if r["used_partials"]) == 0
    assert len(rec_on) == len(rec_off)
    assert cnt_on == cnt_off

    for r_on, r_off in zip(rec_on, rec_off, strict=True):
        _assert_pts_bitwise_equal(r_on["pts"], r_off["pts"])
        assert r_on["sr_counter"] == r_off["sr_counter"]

    for step_idx in range(2):
        assert torch.equal(losses_on[step_idx], losses_off[step_idx])
        for name in grads_off[step_idx]:
            assert torch.equal(grads_on[step_idx][name], grads_off[step_idx][name]), (
                f"step {step_idx} grad mismatch on {name}"
            )


# ---------------------------------------------------------------------------
# 6. Static Triton Kernel Guardrail Verification (No Spin Barriers, Post-Cast)
# ---------------------------------------------------------------------------


def test_triton_kernels_have_no_spin_barriers_and_preserve_seed_order():
    """Verify statically that SwiGLU backward emits partials without atomics/spin barriers or SR counter writes,
    and that the partial reducer uses zero grid-wide atomics while advancing ``seed_counter_ptr`` under ``INC_SEED``."""
    ft_tree = ast.parse(inspect.getsource(fused_transformer))
    lowp_tree = ast.parse(inspect.getsource(sm120_dense_lowp))

    def _find_fn(tree: ast.AST, name: str) -> ast.FunctionDef:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
        raise AssertionError(f"missing kernel definition {name}")

    swiglu_fn = _find_fn(ft_tree, "_swiglu_bwd_recompute_kernel")
    reduce_fn = _find_fn(lowp_tree, "_reduce_nvfp4_amax_partials_pts_kernel")

    forbidden_atomics = {"atomic_add", "atomic_cas", "atomic_xchg", "atomic_max", "atomic_min"}
    for fn in (swiglu_fn, reduce_fn):
        called_attrs = {
            node.func.attr
            for node in ast.walk(fn)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert not (called_attrs & forbidden_atomics), f"{fn.name} must not use spin/atomic barriers: {called_attrs}"

    swiglu_arg_names = {arg.arg for arg in swiglu_fn.args.args}
    assert "seed_counter_ptr" not in swiglu_arg_names
    assert "partial_amax_ptr" in swiglu_arg_names
    assert "EMIT_AMAX" in swiglu_arg_names

    # Verify exact-IEEE sigmoid (tl.div_rn, zero tl.sigmoid) and post-cast EMIT_AMAX ordering.
    swiglu_src = ast.unparse(swiglu_fn)
    assert "tl.div_rn(" in swiglu_src and "tl.sigmoid(" not in swiglu_src
    assert swiglu_src.index("dgate_out = dgate.to(dgate_ptr.dtype.element_ty)") < swiglu_src.index("if EMIT_AMAX:")
    assert swiglu_src.index("dup_out = dup.to(dup_ptr.dtype.element_ty)") < swiglu_src.index("if EMIT_AMAX:")

    reduce_arg_names = {arg.arg for arg in reduce_fn.args.args}
    assert {"partials_ptr", "pts_out_ptr", "seed_counter_ptr", "INC_SEED"} <= reduce_arg_names


def test_qwen3_swiglu_amax_composes_with_retained_x_drops_and_exact_ieee(monkeypatch):
    """End-to-end composition check: retained LoRA ``saved_x_drops`` (``need_act=False`` on frozen ``down_proj``)
    and packed SwiGLU post-BF16 amax partials (``emit_amax=True``) compose simultaneously on Qwen3 LoRA with
    ``lora_dropout=0.05`` and default ``HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS=0``, producing bitwise-identical
    loss and gradients vs both toggles disabled."""
    from halo.kernels import lora_triton  # noqa: PLC0415
    from halo.kernels.fused_lora import patch_peft_lora_linear  # noqa: PLC0415

    apply_qwen3_patches()
    patch_peft_lora_linear()

    base = _tiny_qwen3(seed=314).to(torch.bfloat16)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    m_on = get_peft_model(copy.deepcopy(base), lora_cfg)
    with torch.no_grad():
        for name, p in m_on.named_parameters():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)
    m_off = copy.deepcopy(m_on)
    ids = torch.randint(0, 192, (2, 16))

    def _run_model(model, *, retain_drops: str, swiglu_amax: str):
        clear_packed_weight_cache()
        clear_sm120_dense_weight_cache()
        swiglu_calls: list[tuple[bool, bool, bool]] = []
        orig_swiglu_bwd = fused_transformer._swiglu_backward_recompute_2d
        orig_philox_multi = lora_triton._philox_dropout_multi
        philox_calls = {"count": 0}
        # Pin a deterministic Philox dropout seed sequence across the ON/OFF pair.
        seed_counter = {"val": 100}

        def tracked_swiglu_bwd(gate, up, d_act, dgate, dup, *, need_act, emit_amax=False):
            act, partials = orig_swiglu_bwd(gate, up, d_act, dgate, dup, need_act=need_act, emit_amax=emit_amax)
            swiglu_calls.append((need_act, emit_amax, partials is not None))
            return act, partials

        def tracked_philox_multi(*args, **kwargs):
            philox_calls["count"] += 1
            return orig_philox_multi(*args, **kwargs)

        def deterministic_seed(dev, *, use_dropout):
            seed_counter["val"] += 1
            return torch.tensor([seed_counter["val"]], dtype=torch.int32, device=dev), False

        with (
            _emulate_sm120_cpu_with_partial_tracking(monkeypatch, mode="hybrid", use_sr=True, seed=777) as (
                records,
                sr_counter,
            ),
            monkeypatch.context() as mp,
            env_pinned("HALO_QWEN3_FUSED_OPS", "1"),
            env_pinned("HALO_QWEN3_FUSED_WEIGHTS", "1"),
            env_pinned("HALO_QWEN3_FUSED_LORA_DROPOUT", "1"),
            env_pinned("HALO_LORA_RETAIN_DROPPED_OPERANDS", retain_drops),
            env_pinned("HALO_SM120_SWIGLU_BWD_AMAX", swiglu_amax),
            env_pinned("HALO_SM120_DENSE_LOWP", "hybrid"),
            env_pinned("HALO_SM120_DENSE_LOWP_MIN_ROWS", "1"),
            env_pinned("HALO_SM120_DENSE_LOWP_SKIP_EDGE_LAYERS", ""),
        ):
            mp.setattr(fused_transformer, "_swiglu_backward_recompute_2d", tracked_swiglu_bwd)
            mp.setattr(lora_triton, "_philox_dropout_multi", tracked_philox_multi)
            mp.setattr(lora_triton, "supports_fused_lora_triton", lambda *_a, **_k: True)
            mp.setattr(fused_lora, "supports_fused_lora_triton", lambda *_a, **_k: True)
            mp.setattr(fused_transformer, "supports_fused_lora_triton", lambda *_a, **_k: True)
            mp.setattr(fused_lora, "resolve_lora_dropout_seed", deterministic_seed)
            mp.setattr(fused_transformer, "resolve_lora_dropout_seed", deterministic_seed)

            model.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            return loss.detach().clone(), grads, swiglu_calls, philox_calls["count"], records, int(sr_counter.item())

    loss_on, grads_on, swiglu_on, philox_on, rec_on, sr_on = _run_model(m_on, retain_drops="1", swiglu_amax="1")
    loss_off, grads_off, swiglu_off, philox_off, rec_off, sr_off = _run_model(m_off, retain_drops="0", swiglu_amax="0")

    # With both active: every layer skips act recompute (need_act=False) AND emits amax partials (emit_amax=True).
    assert swiglu_on == [(False, True, True), (False, True, True)]
    assert swiglu_off == [(True, False, False), (True, False, False)]
    # Retained x_drops eliminates backward Philox recomputation across all 2 layers x 4 projections (8 fwd vs 16 fwd+bwd).
    assert philox_on == 8 and philox_off == 16
    # Downstream gate_up NVFP4 dX consumes verified amax partials on all 2 layers.
    assert sum(1 for r in rec_on if r["used_partials"]) == 2
    assert sum(1 for r in rec_off if r["used_partials"]) == 0
    assert sr_on == sr_off
    assert torch.equal(loss_on, loss_off)
    for name in grads_off:
        assert torch.equal(grads_on[name], grads_off[name]), f"grad mismatch on {name}"


# ---------------------------------------------------------------------------
# 7. CUDA GPU Parity & Static CUDA Graph Multi-Step Replay
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for SwiGLU partial-amax Triton kernels")
def test_cuda_swiglu_bwd_amax_partials_parity_and_graph_replay():
    device = torch.device("cuda")
    torch.manual_seed(2026)
    n_rows, width = 1024, 1536
    gate = torch.randn((n_rows, width), device=device, dtype=torch.bfloat16)
    up = torch.randn((n_rows, width), device=device, dtype=torch.bfloat16)
    d_act = torch.randn((n_rows, width), device=device, dtype=torch.bfloat16)
    d_gu = torch.empty((n_rows, 2 * width), device=device, dtype=torch.bfloat16)

    _, partials = _swiglu_backward_recompute_2d(
        gate, up, d_act, d_gu[:, :width], d_gu[:, width:], need_act=False, emit_amax=True
    )
    assert partials is not None
    seed_part = torch.tensor([7], dtype=torch.int32, device=device)
    seed_full = torch.tensor([7], dtype=torch.int32, device=device)
    pts_part = compute_nvfp4_per_tensor_scale(
        d_gu, e4m3_cap=448.0, use_sr=True, seed_counter=seed_part, amax_partials=partials
    )
    pts_full = compute_nvfp4_per_tensor_scale(d_gu, e4m3_cap=448.0, use_sr=True, seed_counter=seed_full)
    _assert_pts_bitwise_equal(pts_part.cpu(), pts_full.cpu())
    assert int(seed_part.item()) == int(seed_full.item()) == 8

    # Static CUDA Graph capture + multi-step replay across finite -> NaN -> finite transitions.
    g_seed = torch.tensor([10], dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, g_partials = _swiglu_backward_recompute_2d(
            gate, up, d_act, d_gu[:, :width], d_gu[:, width:], need_act=False, emit_amax=True
        )
        g_pts = compute_nvfp4_per_tensor_scale(
            d_gu, e4m3_cap=448.0, use_sr=True, seed_counter=g_seed, amax_partials=g_partials
        )

    # Replay 1: finite
    d_act.normal_(0.0, 2.0)
    graph.replay()
    torch.cuda.synchronize()
    ref1 = compute_nvfp4_per_tensor_scale(d_gu, e4m3_cap=448.0, use_sr=False)
    _assert_pts_bitwise_equal(g_pts.cpu(), ref1.cpu())
    assert int(g_seed.item()) == 11

    # Replay 2: NaN injected in boundary tile
    d_act[-1, -1] = float("nan")
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isnan(g_pts).all()
    assert int(g_seed.item()) == 12

    # Replay 3: finite again (proves zero stale NaN across static graph replays)
    d_act.fill_(0.5)
    graph.replay()
    torch.cuda.synchronize()
    ref3 = compute_nvfp4_per_tensor_scale(d_gu, e4m3_cap=448.0, use_sr=False)
    _assert_pts_bitwise_equal(g_pts.cpu(), ref3.cpu())
    assert int(g_seed.item()) == 13


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
