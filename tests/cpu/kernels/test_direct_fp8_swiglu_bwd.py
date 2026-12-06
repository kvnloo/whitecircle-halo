#!/usr/bin/env python
"""CPU unit tests for direct COAT-FP8 consumption in packed SwiGLU backward."""

from __future__ import annotations

import ast
import inspect

import pytest
import torch

import halo.kernels.coat_actcomp as coat_mod
import halo.kernels.fused_transformer as ft_mod
from halo.env import direct_fp8_swiglu_bwd_enabled, env_pinned
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    CoatActCompStats,
    coat_actcomp_context,
    is_coat_actcomp_context_active,
    pack_active_coat_activation,
    pack_bf16_to_coat_fp8,
    unpack_coat_fp8_to_bf16,
)
from halo.kernels.fused_transformer import (
    _swiglu_backward_recompute_2d,
    _swiglu_backward_recompute_coat_fp8_2d,
    fused_packed_swiglu_down_proj,
)


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor, label: str = "") -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if actual.dtype == torch.bfloat16:
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)), f"bf16 bit mismatch ({label})"
    elif actual.dtype == torch.float32:
        assert torch.equal(actual.view(torch.uint32), expected.view(torch.uint32)), f"fp32 bit mismatch ({label})"
    else:
        assert torch.equal(actual, expected), f"tensor mismatch ({label})"


def test_direct_fp8_swiglu_bwd_env_toggle():
    with env_pinned("HALO_DIRECT_FP8_SWIGLU_BWD", ""):
        assert direct_fp8_swiglu_bwd_enabled() is True
    for falsy in ("0", "false", "no", "off"):
        with env_pinned("HALO_DIRECT_FP8_SWIGLU_BWD", falsy):
            assert direct_fp8_swiglu_bwd_enabled() is False
    for truthy in ("1", "true", "yes", "on"):
        with env_pinned("HALO_DIRECT_FP8_SWIGLU_BWD", truthy):
            assert direct_fp8_swiglu_bwd_enabled() is True


def test_fallback_when_coat_inactive(monkeypatch):
    """Outside an enabled COAT scope, direct FP8 packing stays inactive and exact BF16 backward runs."""
    assert not is_coat_actcomp_context_active()

    pack_calls = 0
    orig_pack = coat_mod.pack_bf16_to_coat_fp8

    def _counting_pack(*args, **kwargs):
        nonlocal pack_calls
        pack_calls += 1
        return orig_pack(*args, **kwargs)

    monkeypatch.setattr(coat_mod, "pack_bf16_to_coat_fp8", _counting_pack)
    monkeypatch.setattr(ft_mod, "pack_bf16_to_coat_fp8", _counting_pack)

    torch.manual_seed(11)
    gate_up = torch.randn(4, 16, 256, dtype=torch.bfloat16, requires_grad=True)
    w_down = torch.randn(64, 128, dtype=torch.bfloat16, requires_grad=True)

    assert pack_active_coat_activation(gate_up.detach().view(-1, 256)) is None
    with coat_actcomp_context(enabled=False, min_numel=1, min_last_dim=16):
        assert not is_coat_actcomp_context_active()
        out = fused_packed_swiglu_down_proj(gate_up, w_down)
        out.sum().backward()

    assert pack_calls == 0
    assert gate_up.grad is not None and w_down.grad is not None


@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
@pytest.mark.parametrize("need_act", [False, True])
@pytest.mark.parametrize("emit_amax", [False, True])
@pytest.mark.parametrize(
    ("n_rows", "width", "case"),
    [
        (13, 160, "normal"),
        (7, 128, "nan_and_inf"),
        (4, 96, "neg_zero_and_tiny"),
    ],
)
def test_direct_fp8_kernel_ref_bitwise_matches_unpack_plus_recompute(
    group_size: int,
    need_act: bool,
    emit_amax: bool,
    n_rows: int,
    width: int,
    case: str,
):
    if width % group_size != 0:
        pytest.skip(f"width={width} not divisible by group_size={group_size}")

    torch.manual_seed(23)
    rows_2d = (torch.randn(n_rows, 2 * width, dtype=torch.bfloat16) * 3.0).contiguous()
    d_act = (torch.randn(n_rows, width, dtype=torch.bfloat16) * 1.5).contiguous()

    if case == "nan_and_inf":
        rows_2d[0, 3] = float("nan")
        rows_2d[min(2, n_rows - 1), width + 7] = float("inf")
        rows_2d[min(3, n_rows - 1), width + 11] = float("-inf")
        d_act[min(1, n_rows - 1), 5] = float("nan")
    elif case == "neg_zero_and_tiny":
        rows_2d[0, :group_size] = -0.0
        rows_2d[1, width : width + group_size] = torch.tensor(1e-7, dtype=torch.bfloat16)

    packed = pack_bf16_to_coat_fp8(rows_2d, group_size=group_size)
    unpacked = unpack_coat_fp8_to_bf16(packed)

    d_gu_ref = torch.empty_like(rows_2d)
    act_ref, amax_ref = _swiglu_backward_recompute_2d(
        unpacked[:, :width],
        unpacked[:, width:],
        d_act,
        d_gu_ref[:, :width],
        d_gu_ref[:, width:],
        need_act=need_act,
        emit_amax=emit_amax,
    )

    d_gu_dir = torch.empty_like(rows_2d)
    act_dir, amax_dir = _swiglu_backward_recompute_coat_fp8_2d(
        packed.q_data,
        packed.scales,
        d_act,
        d_gu_dir[:, :width],
        d_gu_dir[:, width:],
        group_size=group_size,
        need_act=need_act,
        emit_amax=emit_amax,
    )

    _assert_bits_equal(d_gu_dir, d_gu_ref, "d_gate_up")
    if need_act:
        assert act_dir is not None and act_ref is not None
        _assert_bits_equal(act_dir, act_ref, "act")
    else:
        assert act_dir is None and act_ref is None
    if emit_amax:
        assert amax_dir is not None and amax_ref is not None
        assert torch.equal(torch.isnan(amax_dir), torch.isnan(amax_ref))
        finite_mask = ~torch.isnan(amax_ref)
        _assert_bits_equal(amax_dir[finite_mask], amax_ref[finite_mask], "amax_partials")
    else:
        assert amax_dir is None and amax_ref is None


def test_direct_fp8_kernel_validation_rejects_bad_dtypes_shapes_and_alignment():
    n_rows, width, gs = 4, 64, 32
    rows_2d = torch.randn(n_rows, 2 * width, dtype=torch.bfloat16)
    packed = pack_bf16_to_coat_fp8(rows_2d, group_size=gs)
    d_act = torch.randn(n_rows, width, dtype=torch.bfloat16)
    d_gu = torch.empty_like(rows_2d)

    with pytest.raises(ValueError, match="COAT FP8 q_data"):
        _swiglu_backward_recompute_coat_fp8_2d(
            rows_2d, packed.scales, d_act, d_gu[:, :width], d_gu[:, width:], group_size=gs, need_act=False
        )
    with pytest.raises(ValueError, match="float32 COAT scales"):
        _swiglu_backward_recompute_coat_fp8_2d(
            packed.q_data,
            packed.scales.to(torch.bfloat16),
            d_act,
            d_gu[:, :width],
            d_gu[:, width:],
            group_size=gs,
            need_act=False,
        )
    with pytest.raises(ValueError, match="bfloat16 dgate/dup"):
        d_gu_f32 = torch.empty(n_rows, 2 * width, dtype=torch.float32)
        _swiglu_backward_recompute_coat_fp8_2d(
            packed.q_data,
            packed.scales,
            d_act,
            d_gu_f32[:, :width],
            d_gu_f32[:, width:],
            group_size=gs,
            need_act=False,
        )
    with pytest.raises(ValueError, match="power-of-two group_size dividing width"):
        _swiglu_backward_recompute_coat_fp8_2d(
            packed.q_data, packed.scales, d_act, d_gu[:, :width], d_gu[:, width:], group_size=24, need_act=False
        )
    with pytest.raises(ValueError, match="packed storage mismatch"):
        _swiglu_backward_recompute_coat_fp8_2d(
            packed.q_data,
            packed.scales[:-1],
            d_act,
            d_gu[:, :width],
            d_gu[:, width:],
            group_size=gs,
            need_act=False,
        )
    with pytest.raises(ValueError, match="matching 2D dgate/dup shapes"):
        _swiglu_backward_recompute_coat_fp8_2d(
            packed.q_data,
            packed.scales,
            d_act,
            d_gu[:, :width],
            d_gu[:-1, width:],
            group_size=gs,
            need_act=False,
        )


@pytest.mark.parametrize("with_lora", [False, True])
@pytest.mark.parametrize("group_size", [COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE])
def test_autograd_direct_fp8_skips_generic_unpack_and_matches_baseline_bitwise(
    monkeypatch, with_lora: bool, group_size: int
):
    """Under active COAT, direct FP8 skips BF16 unpack for ``rows_2d`` and matches generic COAT bit-for-bit."""
    torch.manual_seed(42)
    b, s, width, hidden, rank = 2, 16, 128, 64, 8
    x_init = torch.randn(b, s, 2 * width, dtype=torch.bfloat16)
    w_down_init = torch.randn(hidden, width, dtype=torch.bfloat16) * 0.1
    w_a_init = torch.randn(rank, width, dtype=torch.bfloat16) * 0.1
    w_b_init = torch.randn(hidden, rank, dtype=torch.bfloat16) * 0.1
    g_out = torch.randn(b, s, hidden, dtype=torch.bfloat16)

    unpacked_shapes: list[tuple[int, ...]] = []
    orig_unpack = coat_mod.unpack_coat_fp8_to_bf16

    def _counting_unpack(packed):
        unpacked_shapes.append(packed.orig_shape)
        return orig_unpack(packed)

    monkeypatch.setattr(coat_mod, "unpack_coat_fp8_to_bf16", _counting_unpack)
    monkeypatch.setattr(ft_mod, "unpack_coat_fp8_to_bf16", _counting_unpack)

    def _run(direct_flag: str):
        unpacked_shapes.clear()
        x = x_init.clone().requires_grad_(True)
        w_down = torch.nn.Parameter(w_down_init.clone(), requires_grad=not with_lora)
        w_a = torch.nn.Parameter(w_a_init.clone(), requires_grad=True) if with_lora else None
        w_b = torch.nn.Parameter(w_b_init.clone(), requires_grad=True) if with_lora else None
        stats = CoatActCompStats()
        with (
            env_pinned("HALO_DIRECT_FP8_SWIGLU_BWD", direct_flag),
            coat_actcomp_context(
                enabled=True,
                group_size=group_size,
                min_numel=1,
                min_last_dim=16,
                stats=stats,
            ),
        ):
            out = fused_packed_swiglu_down_proj(
                x,
                w_down,
                lora_a_weight=w_a,
                lora_b_weight=w_b,
                scaling=0.5,
                dropout_p=0.0,
            )
            out.backward(g_out)
        grads = {
            "x": x.grad,
            "w_down": w_down.grad,
            "w_a": w_a.grad if w_a is not None else None,
            "w_b": w_b.grad if w_b is not None else None,
        }
        return out.detach(), grads, list(unpacked_shapes), stats

    out_off, grads_off, unpacks_off, stats_off = _run("0")
    out_on, grads_on, unpacks_on, stats_on = _run("1")

    assert unpacks_off == [(b * s, 2 * width)], f"baseline COAT path must unpack rows_2d: {unpacks_off}"
    assert unpacks_on == [], f"direct FP8 path must not materialize unpacked BF16 rows_2d: {unpacks_on}"
    assert stats_on.packed_count == stats_off.packed_count
    assert stats_on.orig_bytes == stats_off.orig_bytes
    assert stats_on.compressed_bytes == stats_off.compressed_bytes

    _assert_bits_equal(out_on, out_off, "forward out")
    for key in grads_off:
        if grads_off[key] is None:
            assert grads_on[key] is None
        else:
            assert grads_on[key] is not None
            _assert_bits_equal(grads_on[key], grads_off[key], f"grad[{key}]")


def test_unaligned_half_width_falls_back_to_generic_coat_bitwise(monkeypatch):
    """When ``2 * width`` divides ``group_size=32`` (160) but ``width`` does not (80), fall back to generic COAT."""
    torch.manual_seed(55)
    width = 80  # 2*width=160 % 32 == 0, width=80 % 32 != 0
    x_init = torch.randn(4, 8, 2 * width, dtype=torch.bfloat16)
    w_down_init = torch.randn(32, width, dtype=torch.bfloat16) * 0.1
    g_out = torch.randn(4, 8, 32, dtype=torch.bfloat16)

    unpacked_shapes: list[tuple[int, ...]] = []
    orig_unpack = coat_mod.unpack_coat_fp8_to_bf16

    def _counting_unpack(packed):
        unpacked_shapes.append(packed.orig_shape)
        return orig_unpack(packed)

    monkeypatch.setattr(coat_mod, "unpack_coat_fp8_to_bf16", _counting_unpack)

    def _run(direct_flag: str):
        unpacked_shapes.clear()
        x = x_init.clone().requires_grad_(True)
        w_down = torch.nn.Parameter(w_down_init.clone(), requires_grad=True)
        with (
            env_pinned("HALO_DIRECT_FP8_SWIGLU_BWD", direct_flag),
            coat_actcomp_context(enabled=True, group_size=32, min_numel=1, min_last_dim=16),
        ):
            assert pack_active_coat_activation(x.detach().view(-1, 2 * width), align_dim=width) is None
            out = fused_packed_swiglu_down_proj(x, w_down)
            out.backward(g_out)
        return x.grad, w_down.grad, list(unpacked_shapes)

    gx_off, gw_off, unpacks_off = _run("0")
    gx_on, gw_on, unpacks_on = _run("1")

    assert unpacks_off == [(32, 2 * width)] and unpacks_on == [(32, 2 * width)]
    _assert_bits_equal(gx_on, gx_off, "unaligned gx")
    _assert_bits_equal(gw_on, gw_off, "unaligned gw")


def test_need_gate_up_false_with_and_without_need_act_matches_baseline():
    """Frozen ``gate_up`` input (``need_gate_up=False``) still recomputes ``act`` bit-identically when needed."""
    torch.manual_seed(77)
    width = 128
    x_frozen = torch.randn(2, 8, 2 * width, dtype=torch.bfloat16, requires_grad=False)
    w_down_init = torch.randn(32, width, dtype=torch.bfloat16) * 0.1
    g_out = torch.randn(2, 8, 32, dtype=torch.bfloat16)

    def _run(direct_flag: str):
        w_down = w_down_init.clone().requires_grad_(True)
        with (
            env_pinned("HALO_DIRECT_FP8_SWIGLU_BWD", direct_flag),
            coat_actcomp_context(enabled=True, group_size=32, min_numel=1, min_last_dim=16),
        ):
            out = fused_packed_swiglu_down_proj(x_frozen, w_down)
            out.backward(g_out)
        return w_down.grad

    gw_off = _run("0")
    gw_on = _run("1")
    _assert_bits_equal(gw_on, gw_off, "need_gate_up=False grad_w_down")


@pytest.mark.parametrize("backward_inside_coat", [True, False])
def test_non_reentrant_checkpoint_under_coat_avoids_checkpoint_error_and_matches_baseline(
    backward_inside_coat: bool,
):
    """Non-reentrant checkpointing pushes its own saved-tensor hooks; direct FP8 must fall back to BF16 in both
    capture and recompute so no ``CheckpointError`` occurs and gradients match baseline bitwise."""
    torch.manual_seed(83)
    width = 128
    x_init = torch.randn(2, 8, 2 * width, dtype=torch.bfloat16)
    w_down_init = torch.randn(32, width, dtype=torch.bfloat16) * 0.1
    g_out = torch.randn(2, 8, 32, dtype=torch.bfloat16)

    def _run(direct_flag: str):
        x = x_init.clone().requires_grad_(True)
        w_down = torch.nn.Parameter(w_down_init.clone(), requires_grad=True)

        def _ckpt_fn(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            assert not is_coat_actcomp_context_active()
            return fused_packed_swiglu_down_proj(inp, weight)

        with env_pinned("HALO_DIRECT_FP8_SWIGLU_BWD", direct_flag):
            if backward_inside_coat:
                with coat_actcomp_context(enabled=True, group_size=32, min_numel=1, min_last_dim=16):
                    out = torch.utils.checkpoint.checkpoint(_ckpt_fn, x, w_down, use_reentrant=False)
                    out.backward(g_out)
            else:
                with coat_actcomp_context(enabled=True, group_size=32, min_numel=1, min_last_dim=16):
                    out = torch.utils.checkpoint.checkpoint(_ckpt_fn, x, w_down, use_reentrant=False)
                out.backward(g_out)
        return out.detach(), x.grad, w_down.grad

    out_off, gx_off, gw_off = _run("0")
    out_on, gx_on, gw_on = _run("1")

    _assert_bits_equal(out_on, out_off, "ckpt out vs coat off")
    _assert_bits_equal(gx_on, gx_off, "ckpt gx vs coat off")
    _assert_bits_equal(gw_on, gw_off, "ckpt gw vs coat off")


def test_inner_saved_tensors_hook_inside_coat_receives_exact_bf16_and_matches_baseline():
    """An inner ``saved_tensors_hooks`` nested inside COAT owns saved tensors and must receive exact BF16, not FP8."""
    torch.manual_seed(91)
    width = 128
    x_init = torch.randn(2, 8, 2 * width, dtype=torch.bfloat16)
    w_down_init = torch.randn(32, width, dtype=torch.bfloat16) * 0.1
    g_out = torch.randn(2, 8, 32, dtype=torch.bfloat16)

    def _run(direct_flag: str):
        x = x_init.clone().requires_grad_(True)
        w_down = torch.nn.Parameter(w_down_init.clone(), requires_grad=True)
        seen_saved: list[tuple[torch.dtype, tuple[int, ...]]] = []

        def _inner_pack(t: torch.Tensor):
            seen_saved.append((t.dtype, tuple(t.shape)))
            return t.detach().clone()

        def _inner_unpack(buf: torch.Tensor):
            return buf

        with (
            env_pinned("HALO_DIRECT_FP8_SWIGLU_BWD", direct_flag),
            coat_actcomp_context(enabled=True, group_size=32, min_numel=1, min_last_dim=16),
        ):
            assert is_coat_actcomp_context_active()
            with torch.autograd.graph.saved_tensors_hooks(_inner_pack, _inner_unpack):
                assert not is_coat_actcomp_context_active()
                out = fused_packed_swiglu_down_proj(x, w_down)
                out.backward(g_out)
            assert is_coat_actcomp_context_active()
        return out.detach(), x.grad, w_down.grad, seen_saved

    out_off, gx_off, gw_off, saved_off = _run("0")
    out_on, gx_on, gw_on, saved_on = _run("1")

    assert saved_on == saved_off
    assert any(dtype == torch.bfloat16 and shape == (16, 256) for dtype, shape in saved_on), saved_on
    assert not any(dtype == torch.float8_e4m3fn for dtype, _ in saved_on), saved_on
    _assert_bits_equal(out_on, out_off, "inner hook out")
    _assert_bits_equal(gx_on, gx_off, "inner hook gx")
    _assert_bits_equal(gw_on, gw_off, "inner hook gw")


def test_direct_fp8_triton_kernel_static_guardrails():
    """Verify exact IEEE sigmoid, post-cast EMIT_AMAX, no atomics/globals, and ``do_not_specialize=['n_rows']``."""
    tree = ast.parse(inspect.getsource(ft_mod))
    fn = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_swiglu_bwd_recompute_coat_fp8_kernel"
        ),
        None,
    )
    assert fn is not None, "missing _swiglu_bwd_recompute_coat_fp8_kernel"

    src = ast.unparse(fn)
    assert "tl.div_rn(" in src and "tl.sigmoid(" not in src
    assert "do_not_specialize=['n_rows']" in src or 'do_not_specialize=["n_rows"]' in src
    assert src.index("dgate_out = dgate.to(dgate_ptr.dtype.element_ty)") < src.index("if EMIT_AMAX:")
    assert src.index("dup_out = dup.to(dup_ptr.dtype.element_ty)") < src.index("if EMIT_AMAX:")

    forbidden_atomics = {"atomic_add", "atomic_cas", "atomic_xchg", "atomic_max", "atomic_min"}
    called_attrs = {
        node.func.attr for node in ast.walk(fn) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert not (called_attrs & forbidden_atomics)

    forbidden_globals = {
        "COAT_FP8_DTYPE",
        "COAT_FP8_MAX",
        "COAT_SCALE_MIN",
        "COAT_DEFAULT_GROUP_SIZE",
        "COAT_FALLBACK_GROUP_SIZE",
    }
    loaded_names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert not (loaded_names & forbidden_globals)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
