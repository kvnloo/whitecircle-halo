#!/usr/bin/env python
"""CPU and CUDA-conditional unit, parity, hook-bypass, and CUDA-Graph tests for Muse-WS8 direct-COAT FP8 producers
and backward consumers."""

from __future__ import annotations

import ast
import contextlib
import copy
import inspect

import pytest
import torch
import torch.nn as nn
import triton
from peft import LoraConfig, get_peft_model

try:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
except ImportError:  # pragma: no cover - CPU-only hosts with stub Triton
    GPUTarget = None
    ASTSource = None
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

import halo.kernels.coat_actcomp as coat_mod
import halo.kernels.muse_glimmer as muse_mod
from halo.env import env_pinned, muse_direct_coat_enabled
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    COAT_FP8_DTYPE,
    CoatActCompStats,
    coat_actcomp_context,
    is_coat_actcomp_context_active,
    preserve_coat_checkpoint_input,
    resolve_active_coat_group_size,
)
from halo.kernels.muse_glimmer import (
    _validate_coat_fp8_storage,
    centered_rms_norm,
    fused_swiglu_down_proj,
    qk_norm_rope,
    sigmoid_gate,
    swiglu,
)
from halo.models.families.muse_glimmer import apply_muse_glimmer_pointwise


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, (
        f"shape/dtype mismatch ({label}): {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
    )
    if actual.dtype == torch.bfloat16:
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)), f"bf16 bit mismatch ({label})"
    elif actual.dtype == torch.float32:
        assert torch.equal(actual.view(torch.uint32), expected.view(torch.uint32)), f"fp32 bit mismatch ({label})"
    else:
        assert torch.equal(actual, expected), f"tensor mismatch ({label})"


@contextlib.contextmanager
def _count_coat_calls(*, record_shapes: bool = False):
    counts: dict[str, object] = {"pack": 0, "unpack": 0}
    if record_shapes:
        counts["pack_shapes"] = []
        counts["unpack_shapes"] = []
    orig_pack = coat_mod.pack_bf16_to_coat_fp8
    orig_unpack = coat_mod.unpack_coat_fp8_to_bf16

    def _counting_pack(*args, **kwargs):
        counts["pack"] = int(counts["pack"]) + 1
        if record_shapes and args:
            counts["pack_shapes"].append(tuple(args[0].shape))
        return orig_pack(*args, **kwargs)

    def _counting_unpack(*args, **kwargs):
        counts["unpack"] = int(counts["unpack"]) + 1
        if record_shapes and args:
            counts["unpack_shapes"].append(tuple(args[0].orig_shape))
        return orig_unpack(*args, **kwargs)

    coat_mod.pack_bf16_to_coat_fp8 = _counting_pack
    coat_mod.unpack_coat_fp8_to_bf16 = _counting_unpack
    try:
        yield counts
    finally:
        coat_mod.pack_bf16_to_coat_fp8 = orig_pack
        coat_mod.unpack_coat_fp8_to_bf16 = orig_unpack


def _inject_special_values(tensor: torch.Tensor, case: str) -> torch.Tensor:
    out = tensor.clone()
    if case == "nan_and_inf":
        out.view(-1)[0] = float("nan")
        out.view(-1)[1] = float("inf")
        out.view(-1)[2] = float("-inf")
    elif case == "neg_zero_and_tiny":
        out.view(-1)[:8] = torch.tensor(
            [-0.0, 0.0, 1e-8, -1e-8, 1e-20, -1e-20, 6e3, -6e3], device=out.device, dtype=out.dtype
        )
    return out


def _tiny_muse_decoder_layer(*, with_lora: bool = True, dropout_p: float = 0.0) -> nn.Module:
    cfg = MuseGlimmerTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["full_attention"],
        layer_rope_theta=[0.0],
        sliding_window=128,
        max_position_embeddings=256,
    )
    cfg._attn_implementation = "eager"
    layer = MuseGlimmerTextDecoderLayer(cfg, layer_idx=0).to(torch.bfloat16)
    if with_lora:
        for param in layer.parameters():
            param.requires_grad_(False)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=dropout_p,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        layer = get_peft_model(layer, lora_cfg)
        layer.config = cfg
        # Avoid patching attention gate_proj with LoRA only on MLP/attn like Muse Glimmer; standard target_modules
        # adapts all named projections and initializes non-zero B so gradients are non-trivial.
        with torch.no_grad():
            for name, param in layer.named_parameters():
                if "lora_B" in name:
                    param.normal_(std=0.02)
    else:
        layer.config = cfg
    apply_muse_glimmer_pointwise(layer)
    layer.train()
    return layer


def test_muse_direct_coat_env_toggle():
    with env_pinned("HALO_MUSE_DIRECT_COAT", ""):
        assert muse_direct_coat_enabled() is True
    for falsy in ("0", "false", "no", "off"):
        with env_pinned("HALO_MUSE_DIRECT_COAT", falsy):
            assert muse_direct_coat_enabled() is False
    for truthy in ("1", "true", "yes", "on"):
        with env_pinned("HALO_MUSE_DIRECT_COAT", truthy):
            assert muse_direct_coat_enabled() is True


@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("weight_trainable", [False, True])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("width", "case"), [(160, "normal"), (144, "normal"), (128, "nan_and_inf"), (128, "neg_zero_and_tiny")]
)
def test_centered_rms_norm_direct_coat_bitwise_parity_and_zero_hook_calls(
    group_size: int, weight_trainable: bool, weight_dtype: torch.dtype, width: int, case: str
):
    if width % group_size != 0:
        pytest.skip(f"width={width} not divisible by group_size={group_size}")
    torch.manual_seed(17)
    x_init = _inject_special_values(torch.randn(2, 6, width, dtype=torch.bfloat16), case)
    w_init = torch.randn(width, dtype=weight_dtype) * 0.1
    g_out = torch.randn(2, 6, width, dtype=torch.bfloat16)

    def _run(direct_flag: str):
        stats = CoatActCompStats()
        x = x_init.clone().requires_grad_(True)
        w = w_init.clone().requires_grad_(weight_trainable)
        with (
            _count_coat_calls() as counts,
            env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag),
            coat_actcomp_context(None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16, stats=stats),
        ):
            out = centered_rms_norm(x, w, 1e-6)
            out.backward(g_out)
        return out.detach(), x.grad, w.grad, counts, stats

    out_off, gx_off, gw_off, counts_off, stats_off = _run("0")
    out_on, gx_on, gw_on, counts_on, stats_on = _run("1")

    assert counts_off == {"pack": 1, "unpack": 1}
    assert counts_on == {"pack": 0, "unpack": 0}
    assert stats_on.packed_count == stats_off.packed_count == 1
    assert stats_on.orig_bytes == stats_off.orig_bytes
    assert stats_on.compressed_bytes == stats_off.compressed_bytes
    _assert_bits_equal(out_on, out_off, "centered_norm out")
    _assert_bits_equal(gx_on, gx_off, "centered_norm dx")
    if weight_trainable:
        assert gw_on is not None and gw_off is not None
        _assert_bits_equal(gw_on, gw_off, "centered_norm dw")


@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("has_rope", [False, True])
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_qk_norm_rope_direct_coat_bitwise_parity_and_zero_hook_calls(
    group_size: int, has_rope: bool, non_contiguous: bool
):
    torch.manual_seed(29)
    head_dim = 128 if group_size == 32 else 96
    q_base = torch.randn(2, 5, 4, head_dim, dtype=torch.bfloat16)
    k_base = torch.randn(2, 5, 2, head_dim, dtype=torch.bfloat16)
    cos = torch.randn(1, 5, head_dim, dtype=torch.bfloat16) if has_rope else None
    sin = torch.randn(1, 5, head_dim, dtype=torch.bfloat16) if has_rope else None
    gq = torch.randn(2, 4, 5, head_dim, dtype=torch.bfloat16)
    gk = torch.randn(2, 2, 5, head_dim, dtype=torch.bfloat16)

    def _run(direct_flag: str):
        stats = CoatActCompStats()
        if non_contiguous:
            q_leaf = q_base.clone().requires_grad_(True)
            k_leaf = k_base.clone().requires_grad_(True)
            q_in = q_leaf.transpose(1, 2)
            k_in = k_leaf.transpose(1, 2)
        else:
            q_leaf = q_base.transpose(1, 2).contiguous().requires_grad_(True)
            k_leaf = k_base.transpose(1, 2).contiguous().requires_grad_(True)
            q_in = q_leaf
            k_in = k_leaf
        # Protect cos/sin storages (buffers in real models) so only Q and K are measured.
        protected = frozenset(
            t.untyped_storage().data_ptr() for t in (cos, sin) if t is not None and t.untyped_storage().data_ptr() != 0
        )
        with (
            _count_coat_calls() as counts,
            env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag),
            coat_actcomp_context(
                None,
                enabled=True,
                group_size=group_size,
                min_numel=1,
                min_last_dim=16,
                protected_storage_ptrs=protected,
                stats=stats,
            ),
        ):
            qo, ko = qk_norm_rope(q_in, k_in, cos, sin, 3.87, 1e-6)
            torch.autograd.backward((qo, ko), (gq, gk))
        return qo.detach(), ko.detach(), q_leaf.grad, k_leaf.grad, counts, stats

    qo_off, ko_off, gq_off, gk_off, counts_off, stats_off = _run("0")
    qo_on, ko_on, gq_on, gk_on, counts_on, stats_on = _run("1")

    assert counts_off == {"pack": 2, "unpack": 2}
    assert counts_on == {"pack": 0, "unpack": 0}
    assert stats_on.packed_count == stats_off.packed_count == 2
    assert stats_on.orig_bytes == stats_off.orig_bytes
    assert stats_on.compressed_bytes == stats_off.compressed_bytes
    _assert_bits_equal(qo_on, qo_off, "qk_norm_rope q_out")
    _assert_bits_equal(ko_on, ko_off, "qk_norm_rope k_out")
    _assert_bits_equal(gq_on, gq_off, "qk_norm_rope dq")
    _assert_bits_equal(gk_on, gk_off, "qk_norm_rope dk")


def test_qk_norm_rope_mixed_gqa_eligibility():
    """When GQA query exceeds min_numel while smaller key stays below min_numel, query uses direct COAT and key
    stays exact BF16, matching generic COAT bitwise."""
    torch.manual_seed(31)
    q_init = torch.randn(1, 8, 8, 128, dtype=torch.bfloat16)  # numel = 8192
    k_init = torch.randn(1, 2, 8, 128, dtype=torch.bfloat16)  # numel = 2048
    gq = torch.randn_like(q_init)
    gk = torch.randn_like(k_init)

    def _run(direct_flag: str):
        q = q_init.clone().requires_grad_(True)
        k = k_init.clone().requires_grad_(True)
        with (
            _count_coat_calls() as counts,
            env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag),
            coat_actcomp_context(None, enabled=True, group_size=32, min_numel=4096, min_last_dim=128),
        ):
            qo, ko = qk_norm_rope(q, k, None, None, 3.87, 1e-6)
            torch.autograd.backward((qo, ko), (gq, gk))
        return qo.detach(), ko.detach(), q.grad, k.grad, counts

    qo_off, ko_off, gq_off, gk_off, counts_off = _run("0")
    qo_on, ko_on, gq_on, gk_on, counts_on = _run("1")

    assert counts_off == {"pack": 1, "unpack": 1}
    assert counts_on == {"pack": 0, "unpack": 0}
    _assert_bits_equal(qo_on, qo_off, "mixed gqa q_out")
    _assert_bits_equal(ko_on, ko_off, "mixed gqa k_out")
    _assert_bits_equal(gq_on, gq_off, "mixed gqa dq")
    _assert_bits_equal(gk_on, gk_off, "mixed gqa dk")


@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("case", ["normal", "nan_and_inf", "neg_zero_and_tiny"])
def test_sigmoid_gate_and_swiglu_direct_coat_bitwise_parity(group_size: int, case: str):
    torch.manual_seed(41)
    width = 128 if group_size == 32 else 144
    a_init = _inject_special_values(torch.randn(2, 6, width, dtype=torch.bfloat16), case)
    b_init = _inject_special_values(torch.randn(2, 6, width, dtype=torch.bfloat16), case)
    g_out = torch.randn(2, 6, width, dtype=torch.bfloat16)

    for op_name, op in (("sigmoid_gate", sigmoid_gate), ("swiglu", swiglu)):

        def _run(direct_flag: str):
            stats = CoatActCompStats()
            a = a_init.clone().requires_grad_(True)
            b = b_init.clone().requires_grad_(True)
            with _count_coat_calls() as counts, env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag):
                with coat_actcomp_context(
                    None, enabled=True, group_size=group_size, min_numel=1, min_last_dim=16, stats=stats
                ):
                    out = op(a, b)
                out.backward(g_out)
            return out.detach(), a.grad, b.grad, counts, stats

        out_off, ga_off, gb_off, counts_off, stats_off = _run("0")
        out_on, ga_on, gb_on, counts_on, stats_on = _run("1")

        assert counts_off == {"pack": 2, "unpack": 2}, op_name
        assert counts_on == {"pack": 0, "unpack": 0}, op_name
        assert stats_on.packed_count == stats_off.packed_count == 2
        assert stats_on.orig_bytes == stats_off.orig_bytes
        assert stats_on.compressed_bytes == stats_off.compressed_bytes
        _assert_bits_equal(out_on, out_off, f"{op_name} out")
        _assert_bits_equal(ga_on, ga_off, f"{op_name} grad_a")
        _assert_bits_equal(gb_on, gb_off, f"{op_name} grad_b")


@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("has_lora", [False, True])
@pytest.mark.parametrize("dropout_p", [0.0, 0.1])
@pytest.mark.parametrize("split_flag", ["0", "1"])
@pytest.mark.parametrize("freeze_inputs", [False, True])
def test_fused_swiglu_down_proj_direct_coat_bitwise_parity(
    group_size: int,
    has_lora: bool,
    dropout_p: float,
    split_flag: str,
    freeze_inputs: bool,
):
    if not has_lora and dropout_p > 0.0:
        pytest.skip("dropout only applies when LoRA is active")
    torch.manual_seed(53)
    width = 256 if group_size == 32 else 144
    hidden = 64
    rank = 16
    gate_init = torch.randn(2, 6, width, dtype=torch.bfloat16)
    up_init = torch.randn(2, 6, width, dtype=torch.bfloat16)
    w_down_init = torch.randn(hidden, width, dtype=torch.bfloat16) * 0.05
    w_a_init = torch.randn(rank, width, dtype=torch.bfloat16) * 0.05 if has_lora else None
    w_b_init = torch.randn(hidden, rank, dtype=torch.bfloat16) * 0.05 if has_lora else None
    g_out = torch.randn(2, 6, hidden, dtype=torch.bfloat16)

    def _run(direct_flag: str):
        torch.manual_seed(1234)
        stats = CoatActCompStats()
        gate = gate_init.clone().requires_grad_(not freeze_inputs)
        up = up_init.clone().requires_grad_(not freeze_inputs)
        w_down = nn.Parameter(w_down_init.clone(), requires_grad=not has_lora)
        w_a = nn.Parameter(w_a_init.clone(), requires_grad=True) if w_a_init is not None else None
        w_b = nn.Parameter(w_b_init.clone(), requires_grad=True) if w_b_init is not None else None
        protected = frozenset(
            p.untyped_storage().data_ptr()
            for p in (w_down, w_a, w_b)
            if p is not None and p.untyped_storage().data_ptr() != 0
        )
        with (
            _count_coat_calls() as counts,
            env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag),
            env_pinned("HALO_SKIP_CKPT_DOWN_PROJ_RECOMPUTE", split_flag),
        ):
            with coat_actcomp_context(
                None,
                enabled=True,
                group_size=group_size,
                min_numel=1,
                min_last_dim=128,
                protected_storage_ptrs=protected,
                stats=stats,
            ):
                out = fused_swiglu_down_proj(
                    gate,
                    up,
                    w_down,
                    None,
                    w_a,
                    w_b,
                    None,
                    2.0 if has_lora else 1.0,
                    dropout_p,
                )
            out.backward(g_out)
        return (
            out.detach(),
            gate.grad,
            up.grad,
            w_down.grad,
            (w_a.grad if w_a is not None else None),
            (w_b.grad if w_b is not None else None),
            counts,
            stats,
        )

    out_off, gg_off, gu_off, gd_off, ga_off, gb_off, counts_off, stats_off = _run("0")
    out_on, gg_on, gu_on, gd_on, ga_on, gb_on, counts_on, stats_on = _run("1")

    assert counts_off == {"pack": 2, "unpack": 2}
    assert counts_on == {"pack": 0, "unpack": 0}
    assert stats_on.packed_count == stats_off.packed_count == 2
    assert stats_on.orig_bytes == stats_off.orig_bytes
    assert stats_on.compressed_bytes == stats_off.compressed_bytes
    _assert_bits_equal(out_on, out_off, "fused_swiglu out")
    if not freeze_inputs:
        _assert_bits_equal(gg_on, gg_off, "fused_swiglu dgate")
        _assert_bits_equal(gu_on, gu_off, "fused_swiglu dup")
    if not has_lora:
        _assert_bits_equal(gd_on, gd_off, "fused_swiglu dw_down")
    else:
        _assert_bits_equal(ga_on, ga_off, "fused_swiglu dw_a")
        _assert_bits_equal(gb_on, gb_off, "fused_swiglu dw_b")


def test_full_muse_glimmer_decoder_layer_direct_coat_parity_and_pack_unpack_reduction():
    """One Muse Glimmer LoRA decoder layer matches generic COAT bitwise while eliminating all 10 pointwise
    _coat_fp8_pack and _coat_fp8_unpack calls (4 centered norms + 2 QK + 2 sigmoid gate + 2 SwiGLU)."""
    torch.manual_seed(61)
    ref_layer = _tiny_muse_decoder_layer(with_lora=True, dropout_p=0.0)
    cand_layer = copy.deepcopy(ref_layer)
    apply_muse_glimmer_pointwise(cand_layer)

    x_init = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    g_out = torch.randn(2, 8, 256, dtype=torch.bfloat16)

    def _run(layer: nn.Module, direct_flag: str):
        x = x_init.clone().requires_grad_(True)
        with _count_coat_calls() as counts, env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag):
            with coat_actcomp_context(layer, enabled=True, group_size=32, min_numel=1, min_last_dim=64):
                out = layer(x)
            out.backward(g_out)
        grads = {name: p.grad.detach().clone() for name, p in layer.named_parameters() if p.requires_grad}
        return out.detach(), x.grad.detach(), grads, counts

    out_off, gx_off, grads_off, counts_off = _run(ref_layer, "0")
    out_on, gx_on, grads_on, counts_on = _run(cand_layer, "1")

    # 4 centered norms + 2 QK-norm + 2 sigmoid_gate + 2 SwiGLU = 10 pack + 10 unpack calls eliminated!
    assert counts_off["pack"] - counts_on["pack"] == 10, (counts_off, counts_on)
    assert counts_off["unpack"] - counts_on["unpack"] == 10, (counts_off, counts_on)
    _assert_bits_equal(out_on, out_off, "decoder layer out")
    _assert_bits_equal(gx_on, gx_off, "decoder layer dx")
    for name in grads_off:
        _assert_bits_equal(grads_on[name], grads_off[name], f"decoder layer grad {name}")


@pytest.mark.parametrize("backward_inside_coat", [True, False])
def test_non_reentrant_checkpoint_and_boundary_bf16_protection_preserved(backward_inside_coat: bool):
    """Non-reentrant activation checkpointing and ``preserve_coat_checkpoint_input`` must keep boundary BF16 inputs
    lossless and avoid CheckpointError, matching generic COAT bitwise."""
    torch.manual_seed(71)
    ref_layer = _tiny_muse_decoder_layer(with_lora=True, dropout_p=0.0)
    cand_layer = copy.deepcopy(ref_layer)
    apply_muse_glimmer_pointwise(cand_layer)

    x_init = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    g_out = torch.randn(2, 8, 256, dtype=torch.bfloat16)

    def _run(layer: nn.Module, direct_flag: str):
        x = x_init.clone().requires_grad_(True)

        def _ckpt_fn(inp: torch.Tensor) -> torch.Tensor:
            assert not is_coat_actcomp_context_active()
            assert resolve_active_coat_group_size(inp) is None
            return layer(inp)

        with env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag):
            if backward_inside_coat:
                with coat_actcomp_context(layer, enabled=True, group_size=32, min_numel=1, min_last_dim=64):
                    assert is_coat_actcomp_context_active()
                    with preserve_coat_checkpoint_input(x):
                        assert not is_coat_actcomp_context_active()
                        out = checkpoint(_ckpt_fn, x, use_reentrant=False)
                    assert is_coat_actcomp_context_active()
                    out.backward(g_out)
            else:
                with coat_actcomp_context(layer, enabled=True, group_size=32, min_numel=1, min_last_dim=64):
                    with preserve_coat_checkpoint_input(x):
                        out = checkpoint(_ckpt_fn, x, use_reentrant=False)
                out.backward(g_out)
        grads = {name: p.grad.detach().clone() for name, p in layer.named_parameters() if p.requires_grad}
        return out.detach(), x.grad.detach(), grads

    out_off, gx_off, grads_off = _run(ref_layer, "0")
    out_on, gx_on, grads_on = _run(cand_layer, "1")

    _assert_bits_equal(out_on, out_off, "ckpt out")
    _assert_bits_equal(gx_on, gx_off, "ckpt dx")
    for name in grads_off:
        _assert_bits_equal(grads_on[name], grads_off[name], f"ckpt grad {name}")


def test_inner_saved_tensors_hook_and_direct_coat_saved_payload():
    """Inner hooks inside COAT receive exact BF16 (direct COAT steps aside), while direct-COAT nodes under COAT save
    compact ``(float8_e4m3fn, float32)`` tensors without invoking generic COAT pack/unpack."""
    torch.manual_seed(79)
    x_init = torch.randn(2, 8, 128, dtype=torch.bfloat16)
    w_init = torch.randn(128, dtype=torch.bfloat16) * 0.1
    g_out = torch.randn(2, 8, 128, dtype=torch.bfloat16)

    # 1. Inner hook nested inside COAT must see exact BF16 and zero FP8.
    inner_seen: list[tuple[torch.dtype, tuple[int, ...]]] = []

    def _inner_pack(t: torch.Tensor):
        inner_seen.append((t.dtype, tuple(t.shape)))
        return t.detach().clone()

    def _inner_unpack(buf: torch.Tensor):
        return buf

    x = x_init.clone().requires_grad_(True)
    w = w_init.clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
        coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16),
        torch.autograd.graph.saved_tensors_hooks(_inner_pack, _inner_unpack),
    ):
        assert not is_coat_actcomp_context_active()
        centered_rms_norm(x, w, 1e-6).backward(g_out)
    assert any(dtype == torch.bfloat16 and shape == (2, 8, 128) for dtype, shape in inner_seen)
    assert not any(dtype == COAT_FP8_DTYPE for dtype, _ in inner_seen)

    # 2. Under active COAT, direct-COAT autograd node stores compact (q_data, scales) and never BF16 x.
    x2 = x_init.clone().requires_grad_(True)
    w2 = w_init.clone().requires_grad_(True)
    with (
        _count_coat_calls() as counts,
        env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
        coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16),
    ):
        assert is_coat_actcomp_context_active()
        out = centered_rms_norm(x2, w2, 1e-6)
        saved_meta = [(t.dtype, tuple(t.shape)) for t in out.grad_fn.saved_tensors if t is not None]
        out.backward(g_out)
    assert counts == {"pack": 0, "unpack": 0}
    assert (COAT_FP8_DTYPE, (64, 32)) in saved_meta, saved_meta
    assert (torch.float32, (64,)) in saved_meta, saved_meta
    assert (torch.bfloat16, (2, 8, 128)) not in saved_meta, saved_meta


def test_inactive_coat_no_grad_protected_and_fp32_fallbacks(monkeypatch):
    """Direct COAT must stay strictly inactive outside COAT, under no_grad, on FP32 inputs, and on protected params."""
    pack_cpu_calls = 0
    orig_cpu_pack = muse_mod._pack_coat_fp8_cpu

    def _counting_cpu_pack(*args, **kwargs):
        nonlocal pack_cpu_calls
        pack_cpu_calls += 1
        return orig_cpu_pack(*args, **kwargs)

    monkeypatch.setattr(muse_mod, "_pack_coat_fp8_cpu", _counting_cpu_pack)

    x_bf16 = torch.randn(2, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    y_bf16 = torch.randn(2, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, dtype=torch.bfloat16)

    with _count_coat_calls() as counts:
        # Inactive COAT
        with env_pinned("HALO_MUSE_DIRECT_COAT", "1"), coat_actcomp_context(None, enabled=False, min_numel=1):
            centered_rms_norm(x_bf16, w, 1e-6).sum().backward()
            sigmoid_gate(x_bf16, y_bf16).sum().backward()
            swiglu(x_bf16, y_bf16).sum().backward()

        # Active COAT under no_grad
        with (
            env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
            coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16),
            torch.no_grad(),
        ):
            centered_rms_norm(x_bf16, w, 1e-6)
            sigmoid_gate(x_bf16, y_bf16)
            swiglu(x_bf16, y_bf16)

        # Active COAT on FP32 inputs
        x_fp32 = torch.randn(2, 8, 128, dtype=torch.float32, requires_grad=True)
        y_fp32 = torch.randn(2, 8, 128, dtype=torch.float32, requires_grad=True)
        w_fp32 = torch.randn(128, dtype=torch.float32)
        with (
            env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
            coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16),
        ):
            centered_rms_norm(x_fp32, w_fp32, 1e-6).sum().backward()
            sigmoid_gate(x_fp32, y_fp32).sum().backward()
            swiglu(x_fp32, y_fp32).sum().backward()

        # Active COAT on protected Parameter input
        p_in = nn.Parameter(torch.randn(2, 8, 128, dtype=torch.bfloat16))
        with (
            env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
            coat_actcomp_context(None, enabled=True, min_numel=1, min_last_dim=16),
        ):
            centered_rms_norm(p_in, w, 1e-6).sum().backward()

    assert counts == {"pack": 0, "unpack": 0}
    assert pack_cpu_calls == 0


def test_fused_swiglu_down_proj_2d_protected_cast_weight_shape_parity(monkeypatch):
    """Direct COAT checks eligibility on flattened 2D gate/up so 3D frozen inputs whose 2D shape matches
    ``protected_cast_weight_shapes`` stay unprotected-free (never FP8-quantized), matching generic COAT bitwise."""
    torch.manual_seed(83)
    gate_3d = torch.randn(2, 8, 128, dtype=torch.bfloat16)  # flattens to (16, 128), frozen (grad_fn=None)
    up_3d = torch.randn(2, 8, 128, dtype=torch.bfloat16)
    w_down_init = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
    g_out = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    protected_cast_shapes = frozenset({(16, 128)})

    pack_cpu_calls = 0
    orig_cpu_pack = muse_mod._pack_coat_fp8_cpu

    def _counting_cpu_pack(*args, **kwargs):
        nonlocal pack_cpu_calls
        pack_cpu_calls += 1
        return orig_cpu_pack(*args, **kwargs)

    monkeypatch.setattr(muse_mod, "_pack_coat_fp8_cpu", _counting_cpu_pack)

    def _run(direct_flag: str, coat_enabled: bool):
        w_down = nn.Parameter(w_down_init.clone(), requires_grad=True)
        protected_ptrs = frozenset({w_down.untyped_storage().data_ptr()})
        with _count_coat_calls() as counts, env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag):
            with coat_actcomp_context(
                None,
                enabled=coat_enabled,
                group_size=32,
                min_numel=1,
                min_last_dim=128,
                protected_storage_ptrs=protected_ptrs,
                protected_cast_weight_shapes=protected_cast_shapes,
            ):
                out = fused_swiglu_down_proj(gate_3d, up_3d, w_down)
            out.backward(g_out)
        return out.detach(), w_down.grad.detach(), counts

    out_ref, gw_ref, _ = _run("0", coat_enabled=False)
    out_off, gw_off, counts_off = _run("0", coat_enabled=True)
    out_on, gw_on, counts_on = _run("1", coat_enabled=True)

    assert counts_off == {"pack": 0, "unpack": 0}
    assert counts_on == {"pack": 0, "unpack": 0}
    assert pack_cpu_calls == 0
    _assert_bits_equal(out_on, out_off, "2d protected out")
    _assert_bits_equal(gw_on, gw_off, "2d protected dw vs generic COAT")
    _assert_bits_equal(gw_on, gw_ref, "2d protected dw vs exact BF16")


def test_cpu_backward_respects_disable_saved_tensors_hooks_and_custom_hooks():
    """CPU backward must not raise under ``disable_saved_tensors_hooks``, must preserve custom hooks when direct COAT
    is inactive, and must still bypass active COAT hooks on the direct-COAT path."""
    torch.manual_seed(89)
    x_init = torch.randn(2, 6, 128, dtype=torch.bfloat16)
    y_init = torch.randn(2, 6, 128, dtype=torch.bfloat16)
    w_norm = torch.randn(128, dtype=torch.bfloat16) * 0.1
    w_down = nn.Parameter(torch.randn(64, 128, dtype=torch.bfloat16) * 0.05)
    q_init = torch.randn(2, 2, 6, 128, dtype=torch.bfloat16)
    k_init = torch.randn(2, 2, 6, 128, dtype=torch.bfloat16)
    g_w = torch.randn_like(x_init)
    g_d = torch.randn(2, 6, 64, dtype=torch.bfloat16)

    # 1. Generic & direct-COAT paths work cleanly under disable_saved_tensors_hooks without raising.
    for direct_flag in ("0", "1"):
        x = x_init.clone().requires_grad_(True)
        y = y_init.clone().requires_grad_(True)
        q = q_init.clone().requires_grad_(True)
        k = k_init.clone().requires_grad_(True)
        with (
            env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag),
            torch.autograd.graph.disable_saved_tensors_hooks("test disabled"),
        ):
            centered_rms_norm(x, w_norm, 1e-6).backward(g_w)
            sigmoid_gate(x, y).backward(g_w)
            swiglu(x, y).backward(g_w)
            fused_swiglu_down_proj(x, y, w_down).backward(g_d)
            qo, ko = qk_norm_rope(q, k, None, None, 3.87, 1e-6)
            torch.autograd.backward((qo, ko), (torch.randn_like(qo), torch.randn_like(ko)))
        assert x.grad is not None and y.grad is not None and q.grad is not None and k.grad is not None

    # 2. Direct-COAT forward inside COAT followed by backward inside disable_saved_tensors_hooks does not raise.
    x2 = x_init.clone().requires_grad_(True)
    y2 = y_init.clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
        coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16),
    ):
        out_dc = sigmoid_gate(x2, y2)
    with torch.autograd.graph.disable_saved_tensors_hooks("test bwd disabled"):
        out_dc.backward(g_w)
    assert x2.grad is not None and y2.grad is not None

    # 3. Custom saved_tensors_hooks during generic CPU backward stay intact; direct-COAT bypasses active COAT only.
    custom_seen = 0

    def _custom_pack(t: torch.Tensor):
        nonlocal custom_seen
        custom_seen += 1
        return t.detach().clone()

    x3 = x_init.clone().requires_grad_(True)
    y3 = y_init.clone().requires_grad_(True)
    with env_pinned("HALO_MUSE_DIRECT_COAT", "0"):
        out_gen = sigmoid_gate(x3, y3)
        with torch.autograd.graph.saved_tensors_hooks(_custom_pack, lambda b: b):
            out_gen.backward(g_w)
    assert custom_seen > 0

    x4 = x_init.clone().requires_grad_(True)
    y4 = y_init.clone().requires_grad_(True)
    with (
        _count_coat_calls() as counts_inside,
        env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
        coat_actcomp_context(None, enabled=True, group_size=32, min_numel=1, min_last_dim=16),
    ):
        sigmoid_gate(x4, y4).backward(g_w)
    assert counts_inside == {"pack": 0, "unpack": 0}


def test_validate_coat_fp8_storage_fails_loud():
    q = torch.empty((4, 32), dtype=COAT_FP8_DTYPE)
    s = torch.empty((4,), dtype=torch.float32)
    assert _validate_coat_fp8_storage(q, s, (2, 64), 32, "probe") == 4

    with pytest.raises(ValueError, match="q_data"):
        _validate_coat_fp8_storage(torch.empty((4, 32), dtype=torch.bfloat16), s, (2, 64), 32, "probe")
    with pytest.raises(ValueError, match="scales"):
        _validate_coat_fp8_storage(q, torch.empty((4,), dtype=torch.bfloat16), (2, 64), 32, "probe")
    with pytest.raises(ValueError, match="power-of-two"):
        _validate_coat_fp8_storage(q, s, (2, 64), 24, "probe")
    with pytest.raises(ValueError, match="storage mismatch"):
        _validate_coat_fp8_storage(q, torch.empty((3,), dtype=torch.float32), (2, 64), 32, "probe")


def test_direct_coat_triton_kernels_static_guardrails():
    """Verify zero forbidden non-constexpr module globals in @triton.jit kernels and zero host syncs in launchers."""
    forbidden_globals = {
        "COAT_FP8_MAX",
        "COAT_SCALE_MIN",
        "COAT_DEFAULT_GROUP_SIZE",
        "COAT_FALLBACK_GROUP_SIZE",
        "COAT_FP8_DTYPE",
    }
    expected_coat_kernels = {
        "_centered_norm_fwd_coat_fp8_kernel",
        "_centered_norm_bwd_coat_fp8_kernel",
        "_centered_norm_weight_bwd_coat_fp8_kernel",
        "_qk_norm_rope_fwd_pack_coat_fp8_kernel",
        "_qk_norm_rope_bwd_coat_fp8_kernel",
        "_sigmoid_gate_fwd_pack_coat_fp8_kernel",
        "_sigmoid_gate_bwd_coat_fp8_kernel",
        "_swiglu_fwd_pack_coat_fp8_kernel",
        "_swiglu_fwd_coat_fp8_kernel",
        "_swiglu_bwd_recompute_coat_fp8_kernel",
    }
    tree = ast.parse(inspect.getsource(muse_mod))
    found_jit: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        is_jit = any(
            (isinstance(d, ast.Attribute) and d.attr == "jit")
            or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
            for d in node.decorator_list
        )
        if is_jit:
            found_jit.add(node.name)
            loaded = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            assert not (loaded & forbidden_globals), (
                f"{node.name} references forbidden globals: {sorted(loaded & forbidden_globals)}"
            )
            if node.name in expected_coat_kernels:
                has_dns = any(
                    isinstance(d, ast.Call) and any(kw.arg == "do_not_specialize" for kw in d.keywords)
                    for d in node.decorator_list
                )
                assert has_dns, f"{node.name} must declare do_not_specialize for shape-invariant CUDA Graph capture"
        elif "coat_fp8" in node.name:
            # Capture-safe launchers must never issue host synchronizations (.item(), .cpu(), synchronize).
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute) and child.attr in ("item", "cpu", "synchronize"):
                    raise AssertionError(f"{node.name} calls capture-unsafe .{child.attr}()")
    assert expected_coat_kernels <= found_jit, sorted(expected_coat_kernels - found_jit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
def test_cuda_direct_coat_bitwise_parity_and_zero_hook_calls(group_size: int):
    """On CUDA, direct-COAT Triton producers & consumers match generic COAT bitwise with zero generic pack/unpack."""
    device = torch.device("cuda")
    torch.manual_seed(97)
    width = 256 if group_size == 32 else 144
    x_init = torch.randn(2, 16, width, device=device, dtype=torch.bfloat16)
    y_init = torch.randn(2, 16, width, device=device, dtype=torch.bfloat16)
    w_norm_init = torch.randn(width, device=device, dtype=torch.bfloat16) * 0.1
    w_down_init = torch.randn(128, width, device=device, dtype=torch.bfloat16) * 0.05
    w_a_init = torch.randn(16, width, device=device, dtype=torch.bfloat16) * 0.05
    w_b_init = torch.randn(128, 16, device=device, dtype=torch.bfloat16) * 0.05
    q_init = torch.randn(2, 16, 4, 128, device=device, dtype=torch.bfloat16)
    k_init = torch.randn(2, 16, 2, 128, device=device, dtype=torch.bfloat16)
    cos = torch.randn(1, 16, 128, device=device, dtype=torch.bfloat16)
    sin = torch.randn(1, 16, 128, device=device, dtype=torch.bfloat16)
    g_w = torch.randn_like(x_init)
    g_down = torch.randn(2, 16, 128, device=device, dtype=torch.bfloat16)
    g_q = torch.randn(2, 4, 16, 128, device=device, dtype=torch.bfloat16)
    g_k = torch.randn(2, 2, 16, 128, device=device, dtype=torch.bfloat16)

    def _run(direct_flag: str, *, sibling_dedup_flag: str):
        x = x_init.clone().requires_grad_(True)
        y = y_init.clone().requires_grad_(True)
        w_norm = w_norm_init.clone().requires_grad_(True)
        w_down = nn.Parameter(w_down_init.clone(), requires_grad=False)
        w_a = nn.Parameter(w_a_init.clone(), requires_grad=True)
        w_b = nn.Parameter(w_b_init.clone(), requires_grad=True)
        q_leaf = q_init.clone().requires_grad_(True)
        k_leaf = k_init.clone().requires_grad_(True)
        protected = frozenset(
            t.untyped_storage().data_ptr() for t in (w_down, w_a, w_b, cos, sin) if t.untyped_storage().data_ptr() != 0
        )
        with (
            _count_coat_calls(record_shapes=True) as counts,
            env_pinned("HALO_MUSE_DIRECT_COAT", direct_flag),
            env_pinned("HALO_COAT_SIBLING_DEDUP", sibling_dedup_flag),
            env_pinned("HALO_COAT_LAZY_NORM", "0"),
            coat_actcomp_context(
                None,
                enabled=True,
                group_size=group_size,
                min_numel=1,
                min_last_dim=16,
                protected_storage_ptrs=protected,
            ),
        ):
            n_out = centered_rms_norm(x, w_norm, 1e-6)
            s_out = sigmoid_gate(x, y)
            f_out = fused_swiglu_down_proj(x, y, w_down, None, w_a, w_b, None, 2.0, 0.0)
            q_out, k_out = qk_norm_rope(q_leaf.transpose(1, 2), k_leaf.transpose(1, 2), cos, sin, 3.87, 1e-6)
            torch.autograd.backward((n_out, s_out, f_out, q_out, k_out), (g_w, g_w, g_down, g_q, g_k))
        torch.cuda.synchronize()
        return (
            (n_out.detach(), s_out.detach(), f_out.detach(), q_out.detach(), k_out.detach()),
            (x.grad, y.grad, w_norm.grad, w_a.grad, w_b.grad, q_leaf.grad, k_leaf.grad),
            counts,
        )

    lora_h_shape = (2 * 16, 16)

    # 1) Isolated WS8 (WS13 sibling COAT dedup disabled): 7 pointwise saves + lowered-min_last_dim LoRA h = 8/8.
    outs_off_nodedup, grads_off_nodedup, counts_off_nodedup = _run("0", sibling_dedup_flag="0")
    outs_on_nodedup, grads_on_nodedup, counts_on_nodedup = _run("1", sibling_dedup_flag="0")

    assert counts_off_nodedup["pack"] == 8 and counts_off_nodedup["unpack"] == 8, counts_off_nodedup
    assert counts_on_nodedup["pack_shapes"] == [lora_h_shape], counts_on_nodedup
    assert counts_on_nodedup["unpack_shapes"] == [lora_h_shape], counts_on_nodedup
    for i, (o_on, o_off) in enumerate(zip(outs_on_nodedup, outs_off_nodedup, strict=True)):
        _assert_bits_equal(o_on, o_off, f"cuda nodedup out[{i}]")
    for i, (g_on, g_off) in enumerate(zip(grads_on_nodedup, grads_off_nodedup, strict=True)):
        _assert_bits_equal(g_on, g_off, f"cuda nodedup grad[{i}]")

    # 2) WS8 + default-on WS13 sibling COAT dedup: deduplicates 1 shared-x sibling pack (7 packs, 8 unpacks).
    outs_off_dedup, grads_off_dedup, counts_off_dedup = _run("0", sibling_dedup_flag="")
    outs_on_dedup, grads_on_dedup, counts_on_dedup = _run("1", sibling_dedup_flag="")

    assert counts_off_dedup["pack"] == 7 and counts_off_dedup["unpack"] == 8, counts_off_dedup
    assert counts_on_dedup["pack_shapes"] == [lora_h_shape], counts_on_dedup
    assert counts_on_dedup["unpack_shapes"] == [lora_h_shape], counts_on_dedup
    for i, (o_on, o_off) in enumerate(zip(outs_on_dedup, outs_off_dedup, strict=True)):
        _assert_bits_equal(o_on, o_off, f"cuda dedup out[{i}]")
        _assert_bits_equal(o_on, outs_on_nodedup[i], f"cuda dedup vs nodedup out[{i}]")
    for i, (g_on, g_off) in enumerate(zip(grads_on_dedup, grads_off_dedup, strict=True)):
        _assert_bits_equal(g_on, g_off, f"cuda dedup grad[{i}]")
        _assert_bits_equal(g_on, grads_on_nodedup[i], f"cuda dedup vs nodedup grad[{i}]")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_direct_coat_cuda_graph_capture_and_replay():
    """Direct-COAT forward+backward captures cleanly into a CUDA Graph and replays bitwise identically to eager."""
    device = torch.device("cuda")
    torch.manual_seed(109)
    layer_eager = _tiny_muse_decoder_layer(with_lora=True, dropout_p=0.0).to(device)
    layer_graph = copy.deepcopy(layer_eager)
    apply_muse_glimmer_pointwise(layer_graph)

    static_x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    static_g = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)

    with (
        env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
        coat_actcomp_context(layer_graph, enabled=True, group_size=32, min_numel=1, min_last_dim=64),
    ):
        # Warmup on side stream before capture.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                layer_graph.zero_grad(set_to_none=False)
                if static_x.grad is not None:
                    static_x.grad.zero_()
                out = layer_graph(static_x)
                out.backward(static_g)
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        layer_graph.zero_grad(set_to_none=False)
        static_x.grad.zero_()
        with torch.cuda.graph(graph):
            static_out = layer_graph(static_x)
            static_out.backward(static_g)

    # Replay on fresh inputs and compare bitwise against eager direct-COAT.
    fresh_x = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    fresh_g = torch.randn(2, 16, 256, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        static_x.copy_(fresh_x)
        static_g.copy_(fresh_g)
        static_x.grad.zero_()
        layer_graph.zero_grad(set_to_none=False)
    graph.replay()
    torch.cuda.synchronize()

    eager_x = fresh_x.clone().requires_grad_(True)
    with (
        env_pinned("HALO_MUSE_DIRECT_COAT", "1"),
        coat_actcomp_context(layer_eager, enabled=True, group_size=32, min_numel=1, min_last_dim=64),
    ):
        eager_out = layer_eager(eager_x)
        eager_out.backward(fresh_g)
    torch.cuda.synchronize()

    _assert_bits_equal(static_out.detach(), eager_out.detach(), "graph replay out")
    _assert_bits_equal(static_x.grad, eager_x.grad, "graph replay dx")
    for (name, p_g), (_, p_e) in zip(layer_graph.named_parameters(), layer_eager.named_parameters(), strict=True):
        if p_e.requires_grad:
            _assert_bits_equal(p_g.grad, p_e.grad, f"graph replay grad {name}")


@pytest.mark.skipif(
    GPUTarget is None or ASTSource is None or not hasattr(muse_mod._centered_norm_fwd_coat_fp8_kernel, "arg_names"),
    reason="Real Triton compiler required",
)
def test_direct_coat_triton_kernels_sm120_no_stack_spills():
    """Compile every Muse-WS8 direct-COAT Triton kernel to SM120 PTX and verify zero local stack spills."""

    def _check_kernel(kernel, constexprs, fp32_ptrs=(), fp8_ptrs=()):
        signature = {}
        for name in kernel.arg_names:
            if name in constexprs:
                signature[name] = "constexpr"
            elif name in fp8_ptrs:
                signature[name] = "*fp8e4nv"
            elif name in fp32_ptrs:
                signature[name] = "*fp32"
            elif name.endswith("_ptr"):
                signature[name] = "*bf16"
            elif name in ("eps", "scale"):
                signature[name] = "fp32"
            else:
                signature[name] = "i32"
        compiled = triton.compile(
            ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=GPUTarget("cuda", 120, 32)
        )
        ptx = compiled.asm["ptx"]
        assert "ld.local" not in ptx and "st.local" not in ptx, kernel.__name__
        assert compiled.metadata.global_scratch_size == 0, kernel.__name__

    for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
        _check_kernel(
            muse_mod._centered_norm_fwd_coat_fp8_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": muse_mod._NORM_COLUMNS // gs, "BLOCK": muse_mod._NORM_COLUMNS},
            fp32_ptrs={"rstd_ptr", "s_ptr"},
            fp8_ptrs={"q_ptr"},
        )
        _check_kernel(
            muse_mod._centered_norm_bwd_coat_fp8_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": muse_mod._NORM_COLUMNS // gs, "BLOCK": muse_mod._NORM_COLUMNS},
            fp32_ptrs={"rstd_ptr", "s_ptr"},
            fp8_ptrs={"q_ptr"},
        )
        _check_kernel(
            muse_mod._centered_norm_weight_bwd_coat_fp8_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": muse_mod._NORM_COLUMNS // gs},
            fp32_ptrs={"rstd_ptr", "s_ptr"},
            fp8_ptrs={"q_ptr"},
        )
        for has_rope, scale_query in ((False, False), (True, True)):
            groups_per_row = 128 // gs
            _check_kernel(
                muse_mod._qk_norm_rope_fwd_pack_coat_fp8_kernel,
                {
                    "HEAD_DIM": 128,
                    "GROUPS_PER_ROW": groups_per_row,
                    "GROUP_SIZE": gs,
                    "BLOCK_GROUPS": groups_per_row,
                    "BLOCK": 128,
                    "HAS_ROPE": has_rope,
                    "SCALE_QUERY": scale_query,
                },
                fp32_ptrs={"rstd_ptr", "s_ptr"},
                fp8_ptrs={"q_ptr"},
            )
            _check_kernel(
                muse_mod._qk_norm_rope_bwd_coat_fp8_kernel,
                {
                    "HEAD_DIM": 128,
                    "GROUPS_PER_ROW": groups_per_row,
                    "GROUP_SIZE": gs,
                    "BLOCK_GROUPS": groups_per_row,
                    "BLOCK": 128,
                    "HAS_ROPE": has_rope,
                    "SCALE_QUERY": scale_query,
                },
                fp32_ptrs={"rstd_ptr", "s_ptr"},
                fp8_ptrs={"q_ptr"},
            )
        block_groups = muse_mod._POINTWISE_BLOCK // gs
        _check_kernel(
            muse_mod._sigmoid_gate_fwd_pack_coat_fp8_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": block_groups},
            fp32_ptrs={"s_attn_ptr", "s_gate_ptr"},
            fp8_ptrs={"q_attn_ptr", "q_gate_ptr"},
        )
        _check_kernel(
            muse_mod._sigmoid_gate_bwd_coat_fp8_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": block_groups},
            fp32_ptrs={"s_attn_ptr", "s_gate_ptr"},
            fp8_ptrs={"q_attn_ptr", "q_gate_ptr"},
        )
        _check_kernel(
            muse_mod._swiglu_fwd_pack_coat_fp8_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": block_groups},
            fp32_ptrs={"s_gate_ptr", "s_up_ptr"},
            fp8_ptrs={"q_gate_ptr", "q_up_ptr"},
        )
        _check_kernel(
            muse_mod._swiglu_fwd_coat_fp8_kernel,
            {"GROUP_SIZE": gs, "BLOCK_GROUPS": block_groups},
            fp32_ptrs={"s_gate_ptr", "s_up_ptr"},
            fp8_ptrs={"q_gate_ptr", "q_up_ptr"},
        )
        for write_act in (False, True):
            _check_kernel(
                muse_mod._swiglu_bwd_recompute_coat_fp8_kernel,
                {"WRITE_ACT": write_act, "GROUP_SIZE": gs, "BLOCK_GROUPS": block_groups},
                fp32_ptrs={"s_gate_ptr", "s_up_ptr"},
                fp8_ptrs={"q_gate_ptr", "q_up_ptr"},
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
