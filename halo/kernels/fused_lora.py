"""Fused cuBLAS fast paths for vanilla PEFT LoRA ``Linear`` layers: single-projection in-place ``addmm_``
when dropout is inactive, and grouped frozen-base projections (QKV, Gate+Up) whose base GEMM stays grouped
with active LoRA dropout while the adapter path applies each projection's exact stock PEFT dropout."""

from __future__ import annotations

import functools
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.env import (
    lm_head_bf16_fwd_mxfp8_bwd_enabled,
    qwen3_fused_lora_dropout_enabled,
    qwen3_fused_ops_enabled,
    qwen3_fused_weights_enabled,
    sm120_dense_lowp_mode,
    zero_sync_ce_mxfp8_lm_head_enabled,
)
from halo.kernels.lora_triton import (
    fused_dropout_lora_a_fwd,
    fused_grouped_lora_b_add,
    fused_grouped_lora_bwd_da,
    fused_grouped_lora_bwd_db,
    fused_grouped_lora_bwd_dh,
    fused_grouped_lora_bwd_dx_add,
    fused_grouped_lora_bwd_dy_dh_db,
    fused_lora_bwd_da_dx,
    resolve_lora_dropout_seed,
    should_save_lora_x_drops,
    supports_fused_lora_triton,
    supports_lorafusion_bwd_da_dx,
    supports_lorafusion_bwd_dy_dh_db,
    warm_fused_lora_triton_kernels,
)
from halo.kernels.sm120_dense_lowp import (
    RESTORE_HOOK_ATTR,
    clear_sm120_mutable_storage_alias,
    compute_storage_refcounts,
    compute_trainable_storage_keys,
    find_verified_amax_partials,
    get_sm120_weight_proj_names,
    has_trainable_storage_alias,
    is_sm120_lm_head_bf16_fwd_mxfp8_bwd_range_active,
    register_sm120_mutable_storage_alias,
    register_sm120_weight_proj_names,
    sm120_dense_linear_bwd_dx,
    sm120_dense_linear_fwd,
    sm120_frozen_linear,
    supports_sm120_dense_lowp,
    warm_sm120_dense_lowp_weights,
)
from halo.kernels.zero_sync_ce import warm_zero_sync_ce_kernels

_GROUP_PROJ_NAMES: dict[str, tuple[str, ...]] = {
    "qkv": ("qkv", "q_proj", "k_proj", "v_proj"),
    "gate_up": ("gate_up", "gate_proj", "up_proj"),
}
# Cached concatenated frozen base weights keyed by parent module -> group name; never touches nn.Module state_dict.
_packed_weight_cache: weakref.WeakKeyDictionary[
    nn.Module, dict[str, tuple[tuple, torch.Tensor, torch.Tensor | None]]
] = weakref.WeakKeyDictionary()


def _has_module_hooks(module: nn.Module) -> bool:
    has_user_pre_hooks = any(
        not getattr(hook, RESTORE_HOOK_ATTR, False) for hook in module._forward_pre_hooks.values()
    )
    return bool(has_user_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks)


def _dropout_is_inactive(dropout: nn.Module, *, training: bool) -> bool:
    if not training or isinstance(dropout, nn.Identity):
        return True
    return getattr(dropout, "p", None) == 0.0


def _active_dropout_p(dropout: nn.Module, *, training: bool) -> float | None:
    """Return ``0.0`` when dropout is inactive, ``float(p)`` for a hook-free plain ``nn.Dropout``, else ``None``."""
    if _dropout_is_inactive(dropout, training=training):
        return 0.0
    if type(dropout) is nn.Dropout and not _has_module_hooks(dropout):
        return float(dropout.p)
    return None


def _is_plain_tensor_param(param: torch.Tensor | None) -> bool:
    return param is None or type(param.data) is torch.Tensor


class _FusedLoraLinearFunction(torch.autograd.Function):
    """``F.linear(x, W, b) + ((dropout(x) @ Aᵀ) @ Bᵀ + b_B) * scaling`` with fused Triton or ``addmm_`` epilogues."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a_weight: torch.Tensor,
        lora_b_weight: torch.Tensor,
        lora_b_bias: torch.Tensor | None,
        scaling: float,
        dropout_p: float = 0.0,
    ) -> torch.Tensor:
        leading_shape = x.shape[:-1]
        in_features = x.shape[-1]
        out_features = base_weight.shape[0]
        x_2d = x.reshape(-1, in_features)

        autocast_enabled = torch.is_autocast_enabled(x.device.type)
        autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
        base_dtype = autocast_dtype if autocast_enabled else base_weight.dtype
        lora_dtype = autocast_dtype if autocast_enabled else lora_a_weight.dtype

        x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
        w_base = base_weight if base_weight.dtype == base_dtype else base_weight.to(base_dtype)
        if w_base is not base_weight:
            proj_names = get_sm120_weight_proj_names(base_weight)
            if proj_names:
                register_sm120_weight_proj_names(w_base, proj_names)
        b_base = (
            None if base_bias is None else (base_bias if base_bias.dtype == base_dtype else base_bias.to(base_dtype))
        )

        base_is_frozen = not base_weight.requires_grad and (base_bias is None or not base_bias.requires_grad)
        use_fused_triton = dropout_p > 0.0 and (
            not x_base.is_cuda
            or supports_fused_lora_triton(
                x_base, (lora_a_weight,), (lora_b_weight,), lora_dtype=lora_dtype, base_dtype=base_dtype
            )
        )

        seed_snap: torch.Tensor | None = None
        saved_x_drops: list[torch.Tensor] | None = None
        packed_wa_out: list[torch.Tensor] | None = None
        packed_wb_runs_out: list[torch.Tensor] | None = None
        if use_fused_triton:
            seed_src, advance_counter = resolve_lora_dropout_seed(x_2d.device, use_dropout=dropout_p > 0.0)
            grad_active = bool(ctx.next_functions)
            need_w_a_fwd = grad_active and bool(ctx.needs_input_grad[3])
            saved_x_drops = (
                []
                if (
                    not base_weight.requires_grad
                    and should_save_lora_x_drops(
                        x_2d.shape[0],
                        grad_enabled=need_w_a_fwd,
                        device=x_2d.device,
                        extra_bytes=x_2d.shape[0] * in_features * lora_dtype.itemsize,
                    )
                )
                else None
            )
            packed_wa_out = [] if (grad_active and bool(ctx.needs_input_grad[0])) else None
            packed_wb_runs_out = [] if (grad_active and (bool(ctx.needs_input_grad[0]) or need_w_a_fwd)) else None
            h, seed_snap = fused_dropout_lora_a_fwd(
                x_base,
                (lora_a_weight,),
                (dropout_p,),
                lora_dtype=lora_dtype,
                seed_source=seed_src,
                save_seed_snap=advance_counter,
                saved_x_drops_out=saved_x_drops,
                packed_wa_out=packed_wa_out,
            )
            out = (
                sm120_dense_linear_fwd(x_base, w_base, b_base) if base_is_frozen else F.linear(x_base, w_base, b_base)
            )
            out = fused_grouped_lora_b_add(
                out,
                h,
                (lora_b_weight,),
                (lora_b_bias,),
                (out_features,),
                (scaling,),
                seed_counter=seed_src,
                advance_seed_counter=advance_counter,
                packed_wb_runs_out=packed_wb_runs_out,
            )
        else:
            x_lora = (
                x_base if base_dtype == lora_dtype else (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype))
            )
            w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
            w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
            b_b = (
                None
                if lora_b_bias is None
                else (lora_b_bias if lora_b_bias.dtype == lora_dtype else lora_b_bias.to(lora_dtype))
            )

            h = torch.mm(x_lora, w_a.t())
            out = (
                sm120_dense_linear_fwd(x_base, w_base, b_base) if base_is_frozen else F.linear(x_base, w_base, b_base)
            )
            if base_dtype == lora_dtype:
                out.addmm_(h, w_b.t(), beta=1.0, alpha=scaling)
                if b_b is not None:
                    out.add_(b_b, alpha=scaling)
            else:
                out_lora = out.to(lora_dtype)
                out_lora.addmm_(h, w_b.t(), beta=1.0, alpha=scaling)
                if b_b is not None:
                    out_lora.add_(b_b, alpha=scaling)
                out = out_lora.to(base_dtype)

        cached_x_drop = saved_x_drops[0] if saved_x_drops else None
        cached_wa = packed_wa_out[0] if packed_wa_out else None
        cached_wb = packed_wb_runs_out[0] if packed_wb_runs_out else None
        saved_x_2d = None if (cached_x_drop is not None and not base_weight.requires_grad) else x_2d
        ctx.save_for_backward(
            saved_x_2d, h, base_weight, lora_a_weight, lora_b_weight, seed_snap, cached_x_drop, cached_wa, cached_wb
        )
        ctx.leading_shape = leading_shape
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.use_fused_triton = use_fused_triton
        ctx.base_dtype = base_dtype
        ctx.lora_dtype = lora_dtype
        ctx.base_is_frozen = base_is_frozen
        ctx.has_base_bias = base_bias is not None
        ctx.has_lora_b_bias = lora_b_bias is not None
        ctx.x_dtype = x.dtype
        ctx.base_weight_dtype = base_weight.dtype
        ctx.base_bias_dtype = base_bias.dtype if base_bias is not None else None
        ctx.lora_a_dtype = lora_a_weight.dtype
        ctx.lora_b_dtype = lora_b_weight.dtype
        ctx.lora_b_bias_dtype = lora_b_bias.dtype if lora_b_bias is not None else None
        return out.view(*leading_shape, out_features)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_weight, lora_a_weight, lora_b_weight, seed_snap, cached_x_drop, cached_wa, cached_wb = (
            ctx.saved_tensors
        )
        need_x, need_w_base, need_b_base, need_w_a, need_w_b, need_b_b, _, _ = ctx.needs_input_grad
        scaling = ctx.scaling
        dropout_p = ctx.dropout_p
        base_dtype = ctx.base_dtype
        lora_dtype = ctx.lora_dtype
        out_features = base_weight.shape[0]

        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        g_base = grad_out_2d if grad_out_2d.dtype == base_dtype else grad_out_2d.to(base_dtype)

        if ctx.use_fused_triton:
            grad_h: torch.Tensor | None = None
            grad_w_b: torch.Tensor | None = None
            need_dh = need_x or need_w_a
            if (
                need_dh
                and need_w_b
                and supports_lorafusion_bwd_dy_dh_db(
                    g_base,
                    h,
                    (lora_b_weight,),
                    (out_features,),
                    (scaling,),
                    (ctx.lora_b_dtype,),
                    (True,),
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                )
            ):
                grad_h, grad_w_b_pair = fused_grouped_lora_bwd_dy_dh_db(
                    g_base,
                    h,
                    (lora_b_weight,),
                    (out_features,),
                    (scaling,),
                    (ctx.lora_b_dtype,),
                    (True,),
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                    packed_wb_runs=(cached_wb,) if cached_wb is not None else None,
                    return_batched_dh=False,
                )
                grad_w_b = grad_w_b_pair[0]
            else:
                if need_dh:
                    grad_h = fused_grouped_lora_bwd_dh(
                        g_base,
                        (lora_b_weight,),
                        (out_features,),
                        (scaling,),
                        lora_dtype=lora_dtype,
                        packed_wb_runs=(cached_wb,) if cached_wb is not None else None,
                    )

                grad_w_b = fused_grouped_lora_bwd_db(
                    g_base, h, (out_features,), (scaling,), (ctx.lora_b_dtype,), (need_w_b,)
                )[0]

            grad_b_b: torch.Tensor | None = None
            if ctx.has_lora_b_bias and need_b_b:
                g_lora = g_base if base_dtype == lora_dtype else grad_out_2d.to(lora_dtype)
                grad_b_b = g_lora.sum(dim=0)
                if scaling != 1.0:
                    grad_b_b = grad_b_b * scaling
                if grad_b_b.dtype != ctx.lora_b_bias_dtype:
                    grad_b_b = grad_b_b.to(ctx.lora_b_bias_dtype)

            grad_w_a: torch.Tensor | None = None
            if need_w_a and grad_h is not None:
                x_bwd = (
                    None
                    if (cached_x_drop is not None or x_2d is None)
                    else (x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype))
                )
                grad_w_a = fused_grouped_lora_bwd_da(
                    grad_h,
                    x_bwd,
                    (dropout_p,),
                    (ctx.lora_a_dtype,),
                    (True,),
                    seed_snap=seed_snap,
                    saved_x_drops=cached_x_drop,
                )[0]

            grad_x: torch.Tensor | None = None
            if need_x:
                w_base = base_weight if base_weight.dtype == base_dtype else base_weight.to(base_dtype)
                if w_base is not base_weight:
                    register_sm120_weight_proj_names(w_base, get_sm120_weight_proj_names(base_weight))
                grad_x_2d = (
                    sm120_dense_linear_bwd_dx(g_base, w_base) if ctx.base_is_frozen else torch.mm(g_base, w_base)
                )
                if grad_h is not None:
                    grad_x_2d = fused_grouped_lora_bwd_dx_add(
                        grad_x_2d, grad_h, (lora_a_weight,), (dropout_p,), seed_snap=seed_snap, packed_wa=cached_wa
                    )
                if grad_x_2d.dtype != ctx.x_dtype:
                    grad_x_2d = grad_x_2d.to(ctx.x_dtype)
                grad_x = grad_x_2d.view(*ctx.leading_shape, -1)
        else:
            g_lora = (
                g_base
                if base_dtype == lora_dtype
                else (grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype))
            )

            w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
            w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)

            grad_h = None
            grad_w_b = None
            need_dh = need_x or need_w_a
            if (
                need_dh
                and need_w_b
                and supports_lorafusion_bwd_dy_dh_db(
                    g_lora,
                    h,
                    (w_b,),
                    (out_features,),
                    (scaling,),
                    (ctx.lora_b_dtype,),
                    (True,),
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                )
            ):
                grad_h, grad_w_b_pair = fused_grouped_lora_bwd_dy_dh_db(
                    g_lora,
                    h,
                    (w_b,),
                    (out_features,),
                    (scaling,),
                    (ctx.lora_b_dtype,),
                    (True,),
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                    packed_wb_runs=(w_b,),
                    return_batched_dh=False,
                )
                grad_w_b = grad_w_b_pair[0]
            else:
                if need_dh:
                    grad_h = torch.mm(g_lora, w_b)
                    if scaling != 1.0:
                        grad_h.mul_(scaling)

                if need_w_b:
                    h_scaled = h if scaling == 1.0 else h * scaling
                    grad_w_b = torch.mm(g_lora.t(), h_scaled)
                    if grad_w_b.dtype != ctx.lora_b_dtype:
                        grad_w_b = grad_w_b.to(ctx.lora_b_dtype)

            grad_b_b = None
            if ctx.has_lora_b_bias and need_b_b:
                grad_b_b = g_lora.sum(dim=0)
                if scaling != 1.0:
                    grad_b_b = grad_b_b * scaling
                if grad_b_b.dtype != ctx.lora_b_bias_dtype:
                    grad_b_b = grad_b_b.to(ctx.lora_b_bias_dtype)

            grad_w_a = None
            grad_x = None
            grad_x_2d: torch.Tensor | None = None
            if need_x:
                w_base = base_weight if base_weight.dtype == base_dtype else base_weight.to(base_dtype)
                if w_base is not base_weight:
                    register_sm120_weight_proj_names(w_base, get_sm120_weight_proj_names(base_weight))
                grad_x_2d = (
                    sm120_dense_linear_bwd_dx(g_base, w_base) if ctx.base_is_frozen else torch.mm(g_base, w_base)
                )

            x_lora = (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)) if need_w_a else None
            if (
                need_w_a
                and need_x
                and x_lora is not None
                and grad_h is not None
                and grad_x_2d is not None
                and base_dtype == lora_dtype
                and supports_lorafusion_bwd_da_dx(x_lora, grad_x_2d, grad_h, w_a, compute_da=True, compute_dx=True)
            ):
                grad_w_a, grad_x_2d = fused_lora_bwd_da_dx(
                    x_lora,
                    grad_x_2d,
                    grad_h,
                    w_a,
                    1.0,
                    inplace=True,
                    compute_da=True,
                    compute_dx=True,
                    da_dtype=ctx.lora_a_dtype,
                )
            else:
                if need_w_a and x_lora is not None and grad_h is not None:
                    grad_w_a = torch.mm(grad_h.t(), x_lora)
                    if grad_w_a.dtype != ctx.lora_a_dtype:
                        grad_w_a = grad_w_a.to(ctx.lora_a_dtype)
                if need_x and grad_x_2d is not None and grad_h is not None:
                    if base_dtype == lora_dtype:
                        grad_x_2d.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
                    else:
                        grad_x_2d = grad_x_2d + torch.mm(grad_h, w_a).to(base_dtype)

            if need_x and grad_x_2d is not None:
                if grad_x_2d.dtype != ctx.x_dtype:
                    grad_x_2d = grad_x_2d.to(ctx.x_dtype)
                grad_x = grad_x_2d.view(*ctx.leading_shape, -1)

        grad_w_base: torch.Tensor | None = None
        if need_w_base:
            x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
            grad_w_base = torch.mm(g_base.t(), x_base)
            if grad_w_base.dtype != ctx.base_weight_dtype:
                grad_w_base = grad_w_base.to(ctx.base_weight_dtype)

        grad_b_base: torch.Tensor | None = None
        if ctx.has_base_bias and need_b_base:
            grad_b_base = g_base.sum(dim=0)
            if grad_b_base.dtype != ctx.base_bias_dtype:
                grad_b_base = grad_b_base.to(ctx.base_bias_dtype)

        return grad_x, grad_w_base, grad_b_base, grad_w_a, grad_w_b, grad_b_b, None, None


def fused_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    lora_b_bias: torch.Tensor | None,
    scaling: float,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Fused vanilla LoRA linear projection matching ``F.linear(x, W, b) + ((dropout(x) @ Aᵀ) @ Bᵀ + b_B) * scaling``."""
    return _FusedLoraLinearFunction.apply(
        x, base_weight, base_bias, lora_a_weight, lora_b_weight, lora_b_bias, scaling, dropout_p
    )


def _validate_vanilla_lora(
    layer: PeftLoraLinear, x: torch.Tensor, args: tuple, kwargs: dict, *, allow_active_dropout: bool = False
) -> bool:
    if (
        args
        or kwargs
        or layer.disable_adapters
        or layer.merged
        or getattr(layer, "fan_in_fan_out", False)
        or not getattr(layer, "cast_input_dtype_enabled", True)
        or x.ndim < 2
        or x.numel() == 0
    ):
        return False
    active = layer.active_adapters
    if len(active) != 1:
        return False
    adapter = active[0]
    if adapter not in layer.lora_A or adapter in layer.lora_variant:
        return False
    base = layer.base_layer
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    if type(base) is not nn.Linear or type(lora_a) is not nn.Linear or type(lora_b) is not nn.Linear:
        return False
    if lora_a.bias is not None:
        return False
    if not allow_active_dropout and not _dropout_is_inactive(layer.lora_dropout[adapter], training=layer.training):
        return False
    if _has_module_hooks(base) or _has_module_hooks(lora_a) or _has_module_hooks(lora_b):
        return False
    return (
        _is_plain_tensor_param(base.weight)
        and _is_plain_tensor_param(base.bias)
        and _is_plain_tensor_param(lora_a.weight)
        and _is_plain_tensor_param(lora_b.weight)
        and _is_plain_tensor_param(lora_b.bias)
    )


def _can_use_fused_lora(layer: PeftLoraLinear, x: torch.Tensor, args: tuple, kwargs: dict) -> bool:
    return _validate_vanilla_lora(layer, x, args, kwargs)


def _fused_single_lora_dropout_projection(layer: PeftLoraLinear, x: torch.Tensor) -> torch.Tensor | None:
    """SM120-accelerated frozen-base projection with exact stock-order LoRA dropout for one ``PeftLoraLinear``.
    Returns ``None`` when the base weight is not SM120-eligible so stock PEFT runs unchanged."""
    adapter = layer.active_adapters[0]
    base = layer.base_layer
    if base.weight.requires_grad or (base.bias is not None and base.bias.requires_grad):
        return None
    leading_shape = x.shape[:-1]
    in_features = x.shape[-1]
    x_2d = x.reshape(-1, in_features)

    autocast_enabled = torch.is_autocast_enabled(x.device.type)
    autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
    base_dtype = autocast_dtype if autocast_enabled else base.weight.dtype
    x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
    w_base = base.weight if base.weight.dtype == base_dtype else base.weight.to(base_dtype)
    if w_base is not base.weight:
        proj_names = get_sm120_weight_proj_names(base.weight)
        if proj_names:
            register_sm120_weight_proj_names(w_base, proj_names)
    b_base = None if base.bias is None else (base.bias if base.bias.dtype == base_dtype else base.bias.to(base_dtype))
    if not supports_sm120_dense_lowp(x_base, w_base, b_base):
        return None

    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    lora_dtype = autocast_dtype if autocast_enabled else lora_a.weight.dtype
    out = sm120_frozen_linear(x_base, w_base, b_base)
    target = out if base_dtype == lora_dtype else out.to(lora_dtype)
    x_lora = layer._cast_input_dtype(x, lora_a.weight.dtype)
    x_dropped = layer.lora_dropout[adapter](x_lora).reshape(-1, in_features)
    if x_dropped.dtype != lora_dtype:
        x_dropped = x_dropped.to(lora_dtype)
    w_a = lora_a.weight if lora_a.weight.dtype == lora_dtype else lora_a.weight.to(lora_dtype)
    w_b = lora_b.weight if lora_b.weight.dtype == lora_dtype else lora_b.weight.to(lora_dtype)
    h = torch.mm(x_dropped, w_a.t())
    scaling = float(layer.scaling[adapter])
    target.addmm_(h, w_b.t(), beta=1.0, alpha=scaling)
    if lora_b.bias is not None:
        b_b = lora_b.bias if lora_b.bias.dtype == lora_dtype else lora_b.bias.to(lora_dtype)
        target.add_(b_b, alpha=scaling)
    if base_dtype != lora_dtype:
        out = target.to(base_dtype)
    return out.view(*leading_shape, base.weight.shape[0])


def _resolved_layer_dtypes(
    x: torch.Tensor, base_weight: torch.Tensor, lora_a_weight: torch.Tensor
) -> tuple[torch.dtype, torch.dtype]:
    autocast_enabled = torch.is_autocast_enabled(x.device.type)
    autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
    base_dtype = autocast_dtype if autocast_enabled else base_weight.dtype
    lora_dtype = autocast_dtype if autocast_enabled else lora_a_weight.dtype
    return base_dtype, lora_dtype


def build_fused_lora_forward(original_forward: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Build the fused forward for vanilla PEFT linears; other inputs run the original forward."""

    @functools.wraps(original_forward)
    def fast_forward(self: PeftLoraLinear, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not _can_use_fused_lora(self, x, args, kwargs):
            if _validate_vanilla_lora(self, x, args, kwargs, allow_active_dropout=True):
                adapter = self.active_adapters[0]
                dropout_p = _active_dropout_p(self.lora_dropout[adapter], training=self.training)
                base = self.base_layer
                lora_a = self.lora_A[adapter]
                lora_b = self.lora_B[adapter]
                if dropout_p is not None and dropout_p > 0.0 and qwen3_fused_lora_dropout_enabled():
                    base_dtype, lora_dtype = _resolved_layer_dtypes(x, base.weight, lora_a.weight)
                    x_2d = x.reshape(-1, x.shape[-1])
                    if supports_fused_lora_triton(
                        x_2d, (lora_a.weight,), (lora_b.weight,), lora_dtype=lora_dtype, base_dtype=base_dtype
                    ):
                        return _FusedLoraLinearFunction.apply(
                            x,
                            base.weight,
                            base.bias,
                            lora_a.weight,
                            lora_b.weight,
                            lora_b.bias,
                            float(self.scaling[adapter]),
                            dropout_p,
                        )
                sm120_out = _fused_single_lora_dropout_projection(self, x)
                if sm120_out is not None:
                    return sm120_out
            return original_forward(self, x, *args, **kwargs)
        adapter = self.active_adapters[0]
        base = self.base_layer
        lora_a = self.lora_A[adapter]
        lora_b = self.lora_B[adapter]
        return _FusedLoraLinearFunction.apply(
            x,
            base.weight,
            base.bias,
            lora_a.weight,
            lora_b.weight,
            lora_b.bias,
            float(self.scaling[adapter]),
            0.0,
        )

    return fast_forward


def extract_vanilla_lora_parts(
    layer: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None, float] | None:
    """Return ``(base_w, base_b, lora_a_w, lora_b_w, lora_b_b, scaling)`` when ``layer`` is an eligible vanilla
    ``PeftLoraLinear`` for ``x``, else ``None``."""
    if not isinstance(layer, PeftLoraLinear) or _has_module_hooks(layer) or not _can_use_fused_lora(layer, x, (), {}):
        return None
    adapter = layer.active_adapters[0]
    base = layer.base_layer
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    return (
        base.weight,
        base.bias,
        lora_a.weight,
        lora_b.weight,
        lora_b.bias,
        float(layer.scaling[adapter]),
    )


def extract_vanilla_lora_parts_with_dropout(
    layer: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None, float, float] | None:
    """Like :func:`extract_vanilla_lora_parts`, also returning ``dropout_p`` when active ``nn.Dropout`` qualifies for
    fused Triton Philox dropout so activation-recomputing ``SwiGLU + down_proj`` stays active under ``lora_dropout > 0``."""
    parts = extract_vanilla_lora_parts(layer, x)
    if parts is not None:
        return (*parts, 0.0)
    if (
        not qwen3_fused_lora_dropout_enabled()
        or not isinstance(layer, PeftLoraLinear)
        or _has_module_hooks(layer)
        or not _validate_vanilla_lora(layer, x, (), {}, allow_active_dropout=True)
    ):
        return None
    adapter = layer.active_adapters[0]
    dropout_p = _active_dropout_p(layer.lora_dropout[adapter], training=layer.training)
    if dropout_p is None:
        return None
    base = layer.base_layer
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    base_dtype, lora_dtype = _resolved_layer_dtypes(x, base.weight, lora_a.weight)
    x_2d = x.reshape(-1, x.shape[-1])
    if dropout_p > 0.0 and not supports_fused_lora_triton(
        x_2d, (lora_a.weight,), (lora_b.weight,), lora_dtype=lora_dtype, base_dtype=base_dtype
    ):
        return None
    return (
        base.weight,
        base.bias,
        lora_a.weight,
        lora_b.weight,
        lora_b.bias,
        float(layer.scaling[adapter]),
        dropout_p,
    )


def _extract_grouped_lora_parts(
    layer: nn.Module, x: torch.Tensor
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        float,
        nn.Module,
        PeftLoraLinear,
    ]
    | None
):
    """Vanilla-LoRA parts plus the dropout module for grouped sibling projections.

    Unlike ``extract_vanilla_lora_parts`` (which serves single-projection and down-projection custom autograd
    paths), active dropout is allowed here: the grouped base GEMM never consumes dropout, while each adapter
    input does so in stock PEFT order outside any custom autograd boundary.
    """
    if (
        not isinstance(layer, PeftLoraLinear)
        or _has_module_hooks(layer)
        or not _validate_vanilla_lora(layer, x, (), {}, allow_active_dropout=True)
    ):
        return None
    adapter = layer.active_adapters[0]
    base = layer.base_layer
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    return (
        base.weight,
        base.bias,
        lora_a.weight,
        lora_b.weight,
        lora_b.bias,
        float(layer.scaling[adapter]),
        layer.lora_dropout[adapter],
        layer,
    )


def _tensor_fingerprint(t: torch.Tensor | None) -> tuple | None:
    if t is None:
        return None
    return (t.data_ptr(), t._version, t.dtype, t.device, tuple(t.shape))


def _cached_packed_weights(
    owner: nn.Module,
    group_key: str,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cached ``cat(weights, dim=0)`` and optional ``cat(biases, dim=0)`` for frozen base projections.
    Invalidates automatically via CPU-only pointer/version checks on device moves, casts, or weight merges.
    When safe, each original weight is rebound as a zero-copy row-slice view of the packed matrix so the
    original per-projection storages are freed: grouped frozen weights allocate exactly 1x, zero duplication."""
    key = tuple((_tensor_fingerprint(w), _tensor_fingerprint(b)) for w, b in zip(weights, biases, strict=True))
    per_owner = _packed_weight_cache.get(owner)
    if per_owner is not None:
        cached = per_owner.get(group_key)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
    else:
        per_owner = {}
        _packed_weight_cache[owner] = per_owner
    with torch.no_grad():
        packed_w = torch.cat([w.detach() for w in weights], dim=0).contiguous()
        packed_b = torch.cat([b.detach() for b in biases], dim=0).contiguous() if biases[0] is not None else None
        register_sm120_weight_proj_names(packed_w, _GROUP_PROJ_NAMES.get(group_key, (group_key,)))
        # Rebind frozen originals into packed row-slices so the duplicate un-grouped storages are freed.
        if _can_rebind_into_packed(weights):
            _rebind_into_packed(packed_w, weights)
        if packed_b is not None and _can_rebind_into_packed(biases):
            _rebind_into_packed(packed_b, biases)
        # Fingerprint AFTER rebinding: the slice views are stable, so later forwards hit this cache entry.
        key = tuple((_tensor_fingerprint(w), _tensor_fingerprint(b)) for w, b in zip(weights, biases, strict=True))
    per_owner[group_key] = (key, packed_w, packed_b)
    return packed_w, packed_b


def _can_rebind_into_packed(tensors: Sequence[torch.Tensor | None]) -> bool:
    """True when every tensor is a plain dense contiguous frozen CPU/GPU tensor whose ``.data`` can be safely
    rebound to a row-slice view of the packed concatenation (no DTensor/quantized/meta/autograd edge cases)."""
    if any(t is not None and t.requires_grad for t in tensors):
        return False
    plain = [t for t in tensors if t is not None]
    if not plain:
        return False
    for t in plain:
        if (
            type(t.data) is not torch.Tensor
            or t.layout != torch.strided
            or getattr(t, "is_quantized", False)
            or t.device.type == "meta"
            or not t.is_contiguous()
        ):
            return False
    return len({t.dtype for t in plain}) == 1 and len({t.device for t in plain}) == 1


def _rebind_into_packed(packed: torch.Tensor, tensors: Sequence[torch.Tensor | None]) -> None:
    """Rebind each tensor's ``.data`` to its exact zero-copy row-slice view of ``packed`` so the original
    storages are garbage-collected. Shapes, dtypes, values and ``state_dict`` keys are unchanged."""
    offset = 0
    for t in tensors:
        if t is None:
            continue
        rows = t.shape[0]
        t.data = packed.narrow(0, offset, rows)
        offset += rows


def clear_packed_weight_cache(owner: nn.Module | None = None) -> None:
    """Drop cached packed frozen base weights for ``owner`` (or all modules when ``owner`` is ``None``)."""
    if owner is None:
        _packed_weight_cache.clear()
    else:
        _packed_weight_cache.pop(owner, None)


def packed_weight_storage_ptrs() -> frozenset[int]:
    """Storage pointers of all cached packed frozen base weights/biases so activation hooks never quantize them."""
    ptrs: set[int] = set()
    for per_owner in _packed_weight_cache.values():
        for _, packed_w, packed_b in per_owner.values():
            if packed_w.device.type != "meta":
                storage = packed_w.untyped_storage()
                if storage.nbytes() > 0:
                    ptrs.add(storage.data_ptr())
            if packed_b is not None and packed_b.device.type != "meta":
                storage_b = packed_b.untyped_storage()
                if storage_b.nbytes() > 0:
                    ptrs.add(storage_b.data_ptr())
    return frozenset(ptrs)


class _FusedGroupedLoraLinearFunction(torch.autograd.Function):
    """Grouped frozen-base projection with one base GEMM and fused Triton (or stacked cuBLAS) LoRA-A/LoRA-B
    forward/backward kernels supporting active Philox dropout without intermediate copies, adds, or split-K."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_base_weight: torch.Tensor,
        packed_base_bias: torch.Tensor | None,
        out_splits: tuple[int, ...],
        rank_splits: tuple[int, ...],
        scalings: tuple[float, ...],
        has_b_biases: tuple[bool, ...],
        dropout_ps: tuple[float, ...],
        *flat_lora: torch.Tensor | None,
    ) -> torch.Tensor:
        count = len(out_splits)
        lora_a_weights = flat_lora[:count]
        lora_b_weights = flat_lora[count : 2 * count]
        lora_b_biases = flat_lora[2 * count : 3 * count]

        leading_shape = x.shape[:-1]
        in_features = x.shape[-1]
        total_out = packed_base_weight.shape[0]
        x_2d = x.reshape(-1, in_features)

        autocast_enabled = torch.is_autocast_enabled(x.device.type)
        autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
        base_dtype = autocast_dtype if autocast_enabled else packed_base_weight.dtype
        lora_dtype = autocast_dtype if autocast_enabled else lora_a_weights[0].dtype

        x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
        w_base = packed_base_weight if packed_base_weight.dtype == base_dtype else packed_base_weight.to(base_dtype)
        if w_base is not packed_base_weight:
            proj_names = get_sm120_weight_proj_names(packed_base_weight)
            if proj_names:
                register_sm120_weight_proj_names(w_base, proj_names)
        b_base = (
            None
            if packed_base_bias is None
            else (packed_base_bias if packed_base_bias.dtype == base_dtype else packed_base_bias.to(base_dtype))
        )

        any_dropout = any(p > 0.0 for p in dropout_ps)
        use_fused_triton = any_dropout and (
            not x_base.is_cuda
            or supports_fused_lora_triton(
                x_base, lora_a_weights, lora_b_weights, lora_dtype=lora_dtype, base_dtype=base_dtype
            )
        )

        seed_snap: torch.Tensor | None = None
        saved_x_drops: list[torch.Tensor] | None = None
        packed_wa_out: list[torch.Tensor] | None = None
        packed_wb_runs_out: list[torch.Tensor] | None = None
        if use_fused_triton:
            seed_src, advance_counter = resolve_lora_dropout_seed(x_2d.device, use_dropout=any_dropout)
            grad_active = bool(ctx.next_functions)
            need_x_fwd = grad_active and bool(ctx.needs_input_grad[0])
            any_need_w_a_fwd = grad_active and any(ctx.needs_input_grad[8 : 8 + count])
            saved_x_drops = (
                []
                if (
                    not packed_base_weight.requires_grad
                    and should_save_lora_x_drops(
                        x_2d.shape[0],
                        grad_enabled=any_need_w_a_fwd,
                        device=x_2d.device,
                        extra_bytes=count * x_2d.shape[0] * in_features * lora_dtype.itemsize,
                    )
                )
                else None
            )
            packed_wa_out = [] if need_x_fwd else None
            packed_wb_runs_out = [] if (need_x_fwd or any_need_w_a_fwd) else None
            h_all, seed_snap = fused_dropout_lora_a_fwd(
                x_base,
                lora_a_weights,
                dropout_ps,
                lora_dtype=lora_dtype,
                seed_source=seed_src,
                save_seed_snap=advance_counter,
                saved_x_drops_out=saved_x_drops,
                packed_wa_out=packed_wa_out,
            )
            out = sm120_dense_linear_fwd(x_base, w_base, b_base)
            out = fused_grouped_lora_b_add(
                out,
                h_all,
                lora_b_weights,
                lora_b_biases,
                out_splits,
                scalings,
                seed_counter=seed_src,
                advance_seed_counter=advance_counter,
                packed_wb_runs_out=packed_wb_runs_out,
            )
        else:
            x_lora = (
                x_base if base_dtype == lora_dtype else (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype))
            )
            w_a_cast = [w if w.dtype == lora_dtype else w.to(lora_dtype) for w in lora_a_weights]
            w_a_cat = torch.cat(w_a_cast, dim=0)
            h_all = torch.mm(x_lora, w_a_cat.t())

            out = sm120_dense_linear_fwd(x_base, w_base, b_base)
            target = out if base_dtype == lora_dtype else out.to(lora_dtype)
            out_offset = 0
            r_offset = 0
            for idx in range(count):
                width = out_splits[idx]
                rank = rank_splits[idx]
                w_b = lora_b_weights[idx]
                w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
                h_slice = h_all[:, r_offset : r_offset + rank]
                out_slice = target[:, out_offset : out_offset + width]
                out_slice.addmm_(h_slice, w_b_cast.t(), beta=1.0, alpha=scalings[idx])
                b_b = lora_b_biases[idx]
                if b_b is not None:
                    b_b_cast = b_b if b_b.dtype == lora_dtype else b_b.to(lora_dtype)
                    out_slice.add_(b_b_cast, alpha=scalings[idx])
                out_offset += width
                r_offset += rank
            if base_dtype != lora_dtype:
                out = target.to(base_dtype)

        cached_x_drops = saved_x_drops[0] if saved_x_drops else None
        cached_wa = packed_wa_out[0] if packed_wa_out else None
        wb_runs = tuple(packed_wb_runs_out) if packed_wb_runs_out else ()
        saved_x_2d = None if cached_x_drops is not None else x_2d
        ctx.save_for_backward(
            saved_x_2d,
            h_all,
            packed_base_weight,
            seed_snap,
            cached_x_drops,
            cached_wa,
            *lora_a_weights,
            *lora_b_weights,
            *wb_runs,
        )
        ctx.num_wb_runs = len(wb_runs)
        ctx.leading_shape = leading_shape
        ctx.out_splits = out_splits
        ctx.rank_splits = rank_splits
        ctx.scalings = scalings
        ctx.has_b_biases = has_b_biases
        ctx.dropout_ps = dropout_ps
        ctx.use_fused_triton = use_fused_triton
        ctx.base_dtype = base_dtype
        ctx.lora_dtype = lora_dtype
        ctx.x_dtype = x.dtype
        ctx.lora_a_dtypes = tuple(w.dtype for w in lora_a_weights)
        ctx.lora_b_dtypes = tuple(w.dtype for w in lora_b_weights)
        ctx.lora_b_bias_dtypes = tuple(b.dtype if b is not None else None for b in lora_b_biases)
        return out.view(*leading_shape, total_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d, h_all, packed_base_weight, seed_snap, cached_x_drops, cached_wa = (
            saved[0],
            saved[1],
            saved[2],
            saved[3],
            saved[4],
            saved[5],
        )
        out_splits = ctx.out_splits
        rank_splits = ctx.rank_splits
        scalings = ctx.scalings
        dropout_ps = ctx.dropout_ps
        count = len(out_splits)
        lora_a_weights = saved[6 : 6 + count]
        lora_b_weights = saved[6 + count : 6 + 2 * count]
        cached_wb_runs = saved[6 + 2 * count : 6 + 2 * count + ctx.num_wb_runs] if ctx.num_wb_runs > 0 else None

        needs = ctx.needs_input_grad
        need_x = needs[0]
        need_w_a = needs[8 : 8 + count]
        need_w_b = needs[8 + count : 8 + 2 * count]
        need_b_b = needs[8 + 2 * count : 8 + 3 * count]
        any_need_w_a = any(need_w_a)

        base_dtype = ctx.base_dtype
        lora_dtype = ctx.lora_dtype
        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        g_base = grad_out_2d if grad_out_2d.dtype == base_dtype else grad_out_2d.to(base_dtype)

        if ctx.use_fused_triton:
            grad_h_all: torch.Tensor | None = None
            need_dh = need_x or any_need_w_a
            if (
                need_dh
                and all(need_w_b)
                and supports_lorafusion_bwd_dy_dh_db(
                    g_base,
                    h_all,
                    lora_b_weights,
                    out_splits,
                    scalings,
                    ctx.lora_b_dtypes,
                    need_w_b,
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                )
            ):
                grad_h_all, grad_w_b_list = fused_grouped_lora_bwd_dy_dh_db(
                    g_base,
                    h_all,
                    lora_b_weights,
                    out_splits,
                    scalings,
                    ctx.lora_b_dtypes,
                    need_w_b,
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                    packed_wb_runs=cached_wb_runs,
                    return_batched_dh=True,
                )
            else:
                if need_dh:
                    grad_h_all = fused_grouped_lora_bwd_dh(
                        g_base,
                        lora_b_weights,
                        out_splits,
                        scalings,
                        lora_dtype=lora_dtype,
                        packed_wb_runs=cached_wb_runs,
                    )

                grad_w_b_list = fused_grouped_lora_bwd_db(
                    g_base, h_all, out_splits, scalings, ctx.lora_b_dtypes, need_w_b
                )

            grad_b_b_list: list[torch.Tensor | None] = [None] * count
            if any(ctx.has_b_biases[i] and need_b_b[i] for i in range(count)):
                g_lora = g_base if base_dtype == lora_dtype else grad_out_2d.to(lora_dtype)
                out_offset = 0
                for idx in range(count):
                    width = out_splits[idx]
                    if ctx.has_b_biases[idx] and need_b_b[idx]:
                        grad_b_b_i = g_lora[:, out_offset : out_offset + width].sum(dim=0)
                        if scalings[idx] != 1.0:
                            grad_b_b_i = grad_b_b_i * scalings[idx]
                        if grad_b_b_i.dtype != ctx.lora_b_bias_dtypes[idx]:
                            grad_b_b_i = grad_b_b_i.to(ctx.lora_b_bias_dtypes[idx])
                        grad_b_b_list[idx] = grad_b_b_i
                    out_offset += width

            grad_w_a_list: list[torch.Tensor | None]
            if any_need_w_a and grad_h_all is not None:
                x_bwd = (
                    None
                    if (cached_x_drops is not None or x_2d is None)
                    else (x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype))
                )
                grad_w_a_list = fused_grouped_lora_bwd_da(
                    grad_h_all,
                    x_bwd,
                    dropout_ps,
                    ctx.lora_a_dtypes,
                    need_w_a,
                    seed_snap=seed_snap,
                    saved_x_drops=cached_x_drops,
                )
            else:
                grad_w_a_list = [None] * count

            grad_x: torch.Tensor | None = None
            if need_x:
                w_base = (
                    packed_base_weight if packed_base_weight.dtype == base_dtype else packed_base_weight.to(base_dtype)
                )
                if w_base is not packed_base_weight:
                    register_sm120_weight_proj_names(w_base, get_sm120_weight_proj_names(packed_base_weight))
                amax_partials = (
                    find_verified_amax_partials(grad_out, expected_dtype=base_dtype)
                    if grad_out_2d.dtype == base_dtype
                    else None
                )
                grad_x_2d = (
                    sm120_dense_linear_bwd_dx(g_base, w_base, amax_partials=amax_partials)
                    if amax_partials is not None
                    else sm120_dense_linear_bwd_dx(g_base, w_base)
                )
                if grad_h_all is not None:
                    grad_x_2d = fused_grouped_lora_bwd_dx_add(
                        grad_x_2d,
                        grad_h_all,
                        lora_a_weights,
                        dropout_ps,
                        seed_snap=seed_snap,
                        packed_wa=cached_wa,
                    )
                if grad_x_2d.dtype != ctx.x_dtype:
                    grad_x_2d = grad_x_2d.to(ctx.x_dtype)
                grad_x = grad_x_2d.view(*ctx.leading_shape, -1)
        else:
            g_lora = (
                g_base
                if base_dtype == lora_dtype
                else (grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype))
            )

            grad_b_b_list = [None] * count
            need_dh = need_x or any_need_w_a
            if (
                need_dh
                and all(need_w_b)
                and supports_lorafusion_bwd_dy_dh_db(
                    g_lora,
                    h_all,
                    lora_b_weights,
                    out_splits,
                    scalings,
                    ctx.lora_b_dtypes,
                    need_w_b,
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                )
            ):
                grad_h_all, grad_w_b_list = fused_grouped_lora_bwd_dy_dh_db(
                    g_lora,
                    h_all,
                    lora_b_weights,
                    out_splits,
                    scalings,
                    ctx.lora_b_dtypes,
                    need_w_b,
                    lora_dtype=lora_dtype,
                    compute_dh=True,
                    return_batched_dh=False,
                )
                if any(ctx.has_b_biases[i] and need_b_b[i] for i in range(count)):
                    out_offset = 0
                    for idx in range(count):
                        width = out_splits[idx]
                        if ctx.has_b_biases[idx] and need_b_b[idx]:
                            grad_b_b_i = g_lora[:, out_offset : out_offset + width].sum(dim=0)
                            if scalings[idx] != 1.0:
                                grad_b_b_i = grad_b_b_i * scalings[idx]
                            if grad_b_b_i.dtype != ctx.lora_b_bias_dtypes[idx]:
                                grad_b_b_i = grad_b_b_i.to(ctx.lora_b_bias_dtypes[idx])
                            grad_b_b_list[idx] = grad_b_b_i
                        out_offset += width
            else:
                grad_h_parts: list[torch.Tensor] = []
                grad_w_b_list = [None] * count
                out_offset = 0
                r_offset = 0
                for idx in range(count):
                    width = out_splits[idx]
                    rank = rank_splits[idx]
                    scaling = scalings[idx]
                    g_slice = g_lora[:, out_offset : out_offset + width]
                    if need_dh:
                        w_b = lora_b_weights[idx]
                        w_b_cast = w_b if w_b.dtype == lora_dtype else w_b.to(lora_dtype)
                        grad_h_i = torch.mm(g_slice, w_b_cast)
                        if scaling != 1.0:
                            grad_h_i.mul_(scaling)
                        grad_h_parts.append(grad_h_i)
                    if need_w_b[idx]:
                        h_slice = h_all[:, r_offset : r_offset + rank]
                        h_scaled = h_slice if scaling == 1.0 else h_slice * scaling
                        grad_w_b_i = torch.mm(g_slice.t(), h_scaled)
                        if grad_w_b_i.dtype != ctx.lora_b_dtypes[idx]:
                            grad_w_b_i = grad_w_b_i.to(ctx.lora_b_dtypes[idx])
                        grad_w_b_list[idx] = grad_w_b_i
                    if ctx.has_b_biases[idx] and need_b_b[idx]:
                        grad_b_b_i = g_slice.sum(dim=0)
                        if scaling != 1.0:
                            grad_b_b_i = grad_b_b_i * scaling
                        if grad_b_b_i.dtype != ctx.lora_b_bias_dtypes[idx]:
                            grad_b_b_i = grad_b_b_i.to(ctx.lora_b_bias_dtypes[idx])
                        grad_b_b_list[idx] = grad_b_b_i
                    out_offset += width
                    r_offset += rank

                grad_h_all = torch.cat(grad_h_parts, dim=1) if grad_h_parts else None

            grad_w_a_list = [None] * count
            grad_x = None
            grad_x_2d = None
            if need_x:
                w_base = (
                    packed_base_weight if packed_base_weight.dtype == base_dtype else packed_base_weight.to(base_dtype)
                )
                if w_base is not packed_base_weight:
                    register_sm120_weight_proj_names(w_base, get_sm120_weight_proj_names(packed_base_weight))
                amax_partials = (
                    find_verified_amax_partials(grad_out, expected_dtype=base_dtype)
                    if grad_out_2d.dtype == base_dtype
                    else None
                )
                grad_x_2d = (
                    sm120_dense_linear_bwd_dx(g_base, w_base, amax_partials=amax_partials)
                    if amax_partials is not None
                    else sm120_dense_linear_bwd_dx(g_base, w_base)
                )

            x_lora = (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)) if any_need_w_a else None
            w_a_cat = (
                torch.cat([w if w.dtype == lora_dtype else w.to(lora_dtype) for w in lora_a_weights], dim=0)
                if (need_x and grad_h_all is not None)
                else None
            )
            if (
                any_need_w_a
                and need_x
                and x_lora is not None
                and grad_h_all is not None
                and grad_x_2d is not None
                and w_a_cat is not None
                and base_dtype == lora_dtype
                and supports_lorafusion_bwd_da_dx(
                    x_lora, grad_x_2d, grad_h_all, w_a_cat, compute_da=True, compute_dx=True
                )
            ):
                uniform_a_dtype = ctx.lora_a_dtypes[0] if len(set(ctx.lora_a_dtypes)) == 1 else lora_dtype
                grad_w_a_all, grad_x_2d = fused_lora_bwd_da_dx(
                    x_lora,
                    grad_x_2d,
                    grad_h_all,
                    w_a_cat,
                    1.0,
                    inplace=True,
                    compute_da=True,
                    compute_dx=True,
                    da_dtype=uniform_a_dtype,
                )
                assert grad_w_a_all is not None
                r_offset = 0
                for idx in range(count):
                    rank = rank_splits[idx]
                    if need_w_a[idx]:
                        g_a = grad_w_a_all[r_offset : r_offset + rank]
                        if g_a.dtype != ctx.lora_a_dtypes[idx]:
                            g_a = g_a.to(ctx.lora_a_dtypes[idx])
                        grad_w_a_list[idx] = g_a.contiguous()
                    r_offset += rank
            else:
                if any_need_w_a and grad_h_all is not None and x_lora is not None:
                    grad_w_a_all = torch.mm(grad_h_all.t(), x_lora)
                    r_offset = 0
                    for idx in range(count):
                        rank = rank_splits[idx]
                        if need_w_a[idx]:
                            g_a = grad_w_a_all[r_offset : r_offset + rank]
                            if g_a.dtype != ctx.lora_a_dtypes[idx]:
                                g_a = g_a.to(ctx.lora_a_dtypes[idx])
                            grad_w_a_list[idx] = g_a.contiguous()
                        r_offset += rank

                if need_x and grad_x_2d is not None and grad_h_all is not None and w_a_cat is not None:
                    if base_dtype == lora_dtype:
                        grad_x_2d.addmm_(grad_h_all, w_a_cat, beta=1.0, alpha=1.0)
                    else:
                        grad_x_2d = grad_x_2d + torch.mm(grad_h_all, w_a_cat).to(base_dtype)

            if need_x and grad_x_2d is not None:
                if grad_x_2d.dtype != ctx.x_dtype:
                    grad_x_2d = grad_x_2d.to(ctx.x_dtype)
                grad_x = grad_x_2d.view(*ctx.leading_shape, -1)

        return (grad_x, None, None, None, None, None, None, None, *grad_w_a_list, *grad_w_b_list, *grad_b_b_list)


def _fused_grouped_lora_dropout_projection(
    x: torch.Tensor,
    packed_base_weight: torch.Tensor,
    packed_base_bias: torch.Tensor | None,
    out_splits: tuple[int, ...],
    lora_parts: Sequence[tuple],
) -> torch.Tensor:
    """Grouped frozen-base GEMM with per-projection stock-order LoRA dropout.

    This intentionally stays in normal autograd (no custom Function) so each ``nn.Dropout`` backward uses the
    exact mask PEFT would use. The expensive frozen base projection remains one grouped GEMM; only the tiny
    low-rank adapter GEMMs are per-projection.
    """
    leading_shape = x.shape[:-1]
    in_features = x.shape[-1]
    total_out = packed_base_weight.shape[0]
    x_2d = x.reshape(-1, in_features)

    autocast_enabled = torch.is_autocast_enabled(x.device.type)
    autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
    base_dtype = autocast_dtype if autocast_enabled else packed_base_weight.dtype
    lora_dtype = autocast_dtype if autocast_enabled else lora_parts[0][2].dtype

    x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
    w_base = packed_base_weight if packed_base_weight.dtype == base_dtype else packed_base_weight.to(base_dtype)
    if w_base is not packed_base_weight:
        proj_names = get_sm120_weight_proj_names(packed_base_weight)
        if proj_names:
            register_sm120_weight_proj_names(w_base, proj_names)
    b_base = (
        None
        if packed_base_bias is None
        else (packed_base_bias if packed_base_bias.dtype == base_dtype else packed_base_bias.to(base_dtype))
    )
    out = sm120_frozen_linear(x_base, w_base, b_base)
    target = out if base_dtype == lora_dtype else out.to(lora_dtype)

    out_offset = 0
    for idx, part in enumerate(lora_parts):
        _, _, lora_a_weight, lora_b_weight, lora_b_bias, scaling, dropout, layer = part
        # Stock PEFT first casts x to the adapter weight dtype, then invokes this projection's dropout module.
        # Keeping those two operations outside a custom autograd boundary preserves both RNG order and masks.
        x_lora = layer._cast_input_dtype(x, lora_a_weight.dtype)
        x_dropped = dropout(x_lora).reshape(-1, in_features)
        if x_dropped.dtype != lora_dtype:
            x_dropped = x_dropped.to(lora_dtype)
        w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
        w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
        h = torch.mm(x_dropped, w_a.t())
        width = out_splits[idx]
        out_slice = target[:, out_offset : out_offset + width]
        out_slice.addmm_(h, w_b.t(), beta=1.0, alpha=scaling)
        if lora_b_bias is not None:
            b_b = lora_b_bias if lora_b_bias.dtype == lora_dtype else lora_b_bias.to(lora_dtype)
            out_slice.add_(b_b, alpha=scaling)
        out_offset += width
    if base_dtype != lora_dtype:
        out = target.to(base_dtype)
    return out.view(*leading_shape, total_out)


def fused_grouped_projection(
    owner: nn.Module,
    group_key: str,
    layers: Sequence[nn.Module],
    x: torch.Tensor,
) -> torch.Tensor | None:
    """Fused grouped projection for sibling frozen-base ``PeftLoraLinear`` or frozen ``nn.Linear`` layers sharing
    input ``x``. Returns ``[... , sum(out_features)]`` when eligible, else ``None`` for unfused fallback."""
    if x.ndim < 2 or x.numel() == 0 or len(layers) < 2:
        return None
    # Path 1: All sibling projections are eligible vanilla LoRA layers with frozen base weights.
    lora_parts = [_extract_grouped_lora_parts(layer, x) for layer in layers]
    if all(part is not None for part in lora_parts):
        base_weights = [part[0] for part in lora_parts]
        base_biases = [part[1] for part in lora_parts]
        lora_a_weights = [part[2] for part in lora_parts]
        lora_b_weights = [part[3] for part in lora_parts]
        lora_b_biases = [part[4] for part in lora_parts]
        scalings = tuple(part[5] for part in lora_parts)
        if (
            any(w.requires_grad for w in base_weights)
            or any(b is not None and b.requires_grad for b in base_biases)
            or len({w.dtype for w in base_weights}) != 1
            or len({w.device for w in base_weights}) != 1
            or len({b is None for b in base_biases}) != 1
            or len({w.dtype for w in lora_a_weights}) != 1
            or len({w.dtype for w in lora_b_weights}) != 1
        ):
            return None
        packed_w, packed_b = _cached_packed_weights(owner, group_key, base_weights, base_biases)
        out_splits = tuple(w.shape[0] for w in base_weights)
        rank_splits = tuple(w.shape[0] for w in lora_a_weights)
        has_b_biases = tuple(b is not None for b in lora_b_biases)
        active_dropout = any(not _dropout_is_inactive(part[6], training=part[7].training) for part in lora_parts)
        if active_dropout:
            raw_ps = [_active_dropout_p(part[6], training=part[7].training) for part in lora_parts]
            base_dtype, lora_dtype = _resolved_layer_dtypes(x, packed_w, lora_a_weights[0])
            x_2d = x.reshape(-1, x.shape[-1])
            if (
                all(p is not None for p in raw_ps)
                and qwen3_fused_lora_dropout_enabled()
                and supports_fused_lora_triton(
                    x_2d, lora_a_weights, lora_b_weights, lora_dtype=lora_dtype, base_dtype=base_dtype
                )
            ):
                dropout_ps = tuple(float(p) for p in raw_ps if p is not None)
                return _FusedGroupedLoraLinearFunction.apply(
                    x,
                    packed_w,
                    packed_b,
                    out_splits,
                    rank_splits,
                    scalings,
                    has_b_biases,
                    dropout_ps,
                    *lora_a_weights,
                    *lora_b_weights,
                    *lora_b_biases,
                )
            return _fused_grouped_lora_dropout_projection(x, packed_w, packed_b, out_splits, lora_parts)
        dropout_ps = tuple(0.0 for _ in lora_parts)
        return _FusedGroupedLoraLinearFunction.apply(
            x,
            packed_w,
            packed_b,
            out_splits,
            rank_splits,
            scalings,
            has_b_biases,
            dropout_ps,
            *lora_a_weights,
            *lora_b_weights,
            *lora_b_biases,
        )

    # Path 2: All sibling projections are frozen plain nn.Linear (e.g. eval or frozen trunk).
    if all(
        type(layer) is nn.Linear
        and not _has_module_hooks(layer)
        and _is_plain_tensor_param(layer.weight)
        and _is_plain_tensor_param(layer.bias)
        and not layer.weight.requires_grad
        and (layer.bias is None or not layer.bias.requires_grad)
        for layer in layers
    ):
        weights = [layer.weight for layer in layers]
        biases = [layer.bias for layer in layers]
        if (
            len({w.dtype for w in weights}) != 1
            or len({w.device for w in weights}) != 1
            or len({b is None for b in biases}) != 1
        ):
            return None
        packed_w, packed_b = _cached_packed_weights(owner, group_key, weights, biases)
        out = sm120_frozen_linear(x.reshape(-1, x.shape[-1]), packed_w, packed_b)
        return out.view(*x.shape[:-1], packed_w.shape[0])

    return None


def _frozen_base_layer(layer: nn.Module) -> nn.Linear | None:
    """Return the plain frozen ``nn.Linear`` base of a ``PeftLoraLinear`` (or ``None`` if ineligible)."""
    if not isinstance(layer, PeftLoraLinear) or _has_module_hooks(layer):
        return None
    if layer.disable_adapters or layer.merged or getattr(layer, "fan_in_fan_out", False):
        return None
    base = layer.base_layer
    if type(base) is not nn.Linear or _has_module_hooks(base):
        return None
    if not _is_plain_tensor_param(base.weight) or not _is_plain_tensor_param(base.bias):
        return None
    if base.weight.requires_grad or (base.bias is not None and base.bias.requires_grad):
        return None
    return base


def _refresh_packed_cache_key(
    owner: nn.Module,
    group_key: str,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    packed_w: torch.Tensor,
    packed_b: torch.Tensor | None,
) -> None:
    """Refresh a packed cache entry's fingerprint after offloading ``packed_w`` (whose ``data_ptr`` becomes ``0``)."""
    per_owner = _packed_weight_cache.get(owner)
    if per_owner is not None:
        key = tuple((_tensor_fingerprint(w), _tensor_fingerprint(b)) for w, b in zip(weights, biases, strict=True))
        per_owner[group_key] = (key, packed_w, packed_b)


def _find_frozen_lm_head_linear(model: nn.Module) -> nn.Linear | None:
    """Locate a plain frozen ``nn.Linear`` ``lm_head`` on ``model`` (if any) for MXFP8 caching."""
    candidates: list[nn.Module | None] = [getattr(model, "lm_head", None)]
    if hasattr(model, "get_output_embeddings"):
        candidates.append(model.get_output_embeddings())
    for candidate in candidates:
        if (
            type(candidate) is nn.Linear
            and not _has_module_hooks(candidate)
            and _is_plain_tensor_param(candidate.weight)
            and _is_plain_tensor_param(candidate.bias)
            and not candidate.weight.requires_grad
            and (candidate.bias is None or not candidate.bias.requires_grad)
        ):
            return candidate
    for module in model.modules():
        candidate = getattr(module, "lm_head", None)
        if (
            type(candidate) is nn.Linear
            and not _has_module_hooks(candidate)
            and _is_plain_tensor_param(candidate.weight)
            and _is_plain_tensor_param(candidate.bias)
            and not candidate.weight.requires_grad
            and (candidate.bias is None or not candidate.bias.requires_grad)
        ):
            return candidate
    return None


def _build_decoder_layer_index_map(model: nn.Module) -> tuple[dict[int, int], int]:
    """Map every submodule ``id`` inside a decoder ``layers`` ModuleList to its 0-based layer index."""
    for mod in model.modules():
        layers = getattr(mod, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            layer_map: dict[int, int] = {}
            for layer_idx, layer in enumerate(layers):
                for sub in layer.modules():
                    layer_map[id(sub)] = layer_idx
            return layer_map, len(layers)
    return {}, 0


def warm_sm120_dense_lora_model(model: nn.Module) -> tuple[int, int]:
    """Pre-pack grouped frozen base weights (QKV, Gate+Up), pre-quantize all eligible frozen dense LoRA base weights
    and frozen ``lm_head`` into ``sm_120`` MXFP8/NVFP4 caches, offload exclusive BF16 base storages to CPU backups,
    and precompile Triton+CuTeDSL kernels before training or CUDA Graph capture.
    Returns ``(cached_projection_count, total_cached_bytes)``."""
    to_warm: list[tuple[torch.Tensor, bool]] = []
    offload_members: dict[int, list[tuple[nn.Linear, int, int]]] = {}
    on_offloaded: dict[int, Callable[[], None]] = {}
    grouped_weight_ids: set[int] = set()
    module_layer_idx, num_decoder_layers = _build_decoder_layer_index_map(model)
    weight_layer_indices: dict[int, int] = {}
    lora_triton_geoms: list[
        tuple[torch.device, torch.dtype, torch.dtype, int, int, int, tuple[int, ...], tuple[bool, ...], bool]
    ] = []

    def _record_lora_geom(children: Sequence[PeftLoraLinear]) -> None:
        if not children or len(children) > 3:
            return
        if any(len(c.active_adapters) != 1 for c in children):
            return
        adapters = [c.active_adapters[0] for c in children]
        if any(a not in c.lora_A or a not in c.lora_B for c, a in zip(children, adapters, strict=True)):
            return
        bases = [c.base_layer for c in children]
        wa = [c.lora_A[a] for c, a in zip(children, adapters, strict=True)]
        wb = [c.lora_B[a] for c, a in zip(children, adapters, strict=True)]
        if not all(type(m) is nn.Linear for m in (*bases, *wa, *wb)):
            return
        ranks = {int(m.weight.shape[0]) for m in wa}
        if len(ranks) != 1 or len({m.weight.dtype for m in wa}) != 1 or len({m.weight.dtype for m in bases}) != 1:
            return
        dev = bases[0].weight.device
        if dev.type != "cuda":
            return
        has_drop = any(
            not _dropout_is_inactive(c.lora_dropout[a], training=True) for c, a in zip(children, adapters, strict=True)
        )
        lora_triton_geoms.append(
            (
                dev,
                bases[0].weight.dtype,
                wa[0].weight.dtype,
                next(iter(ranks)),
                len(children),
                int(bases[0].weight.shape[1]),
                tuple(int(b.weight.shape[0]) for b in bases),
                tuple(m.bias is not None for m in wb),
                has_drop,
            )
        )

    if qwen3_fused_ops_enabled() and qwen3_fused_weights_enabled():
        for module in model.modules():
            if type(module).__name__ != "Qwen3DecoderLayer":
                continue
            attn = getattr(module, "self_attn", None)
            mlp = getattr(module, "mlp", None)
            for owner, group_key, attr_names in (
                (attn, "qkv", ("q_proj", "k_proj", "v_proj")),
                (mlp, "gate_up", ("gate_proj", "up_proj")),
            ):
                if owner is None or _has_module_hooks(owner):
                    continue
                children = [getattr(owner, name, None) for name in attr_names]
                if not all(isinstance(child, PeftLoraLinear) for child in children):
                    continue
                bases = [_frozen_base_layer(child) for child in children]
                if any(b is None for b in bases):
                    continue
                typed_bases = [b for b in bases if b is not None]
                weights = [b.weight for b in typed_bases]
                biases = [b.bias for b in typed_bases]
                if (
                    len({w.dtype for w in weights}) != 1
                    or len({w.device for w in weights}) != 1
                    or len({b is None for b in biases}) != 1
                ):
                    continue
                _record_lora_geom(children)
                packed_w, packed_b = _cached_packed_weights(owner, group_key, weights, biases)
                register_sm120_weight_proj_names(packed_w, (group_key, *attr_names))
                to_warm.append((packed_w, packed_b is not None))
                owner_layer_idx = module_layer_idx.get(id(owner))
                if owner_layer_idx is not None:
                    weight_layer_indices[id(packed_w)] = owner_layer_idx
                slices: list[tuple[nn.Linear, int, int]] = []
                row_offset = 0
                for base_lin in typed_bases:
                    rows = int(base_lin.weight.shape[0])
                    slices.append((base_lin, row_offset, row_offset + rows))
                    row_offset += rows
                    grouped_weight_ids.add(id(base_lin.weight))
                offload_members[id(packed_w)] = slices
                on_offloaded[id(packed_w)] = functools.partial(
                    _refresh_packed_cache_key, owner, group_key, weights, biases, packed_w, packed_b
                )

    for mod_name, module in model.named_modules():
        base = _frozen_base_layer(module)
        if base is None or id(base.weight) in grouped_weight_ids:
            continue
        leaf_name = mod_name.rsplit(".", 1)[-1]
        if leaf_name:
            register_sm120_weight_proj_names(base.weight, leaf_name)
        if isinstance(module, PeftLoraLinear):
            _record_lora_geom((module,))
        to_warm.append((base.weight, base.bias is not None))
        base_layer_idx = module_layer_idx.get(id(base))
        if base_layer_idx is not None:
            weight_layer_indices[id(base.weight)] = base_layer_idx
        offload_members[id(base.weight)] = [(base, 0, int(base.weight.shape[0]))]

    cuda_bf16_supported = bool(torch.cuda.is_bf16_supported())
    for (
        dev,
        base_dtype,
        weight_dtype,
        rank,
        n_branches,
        in_features,
        out_splits,
        has_b_biases,
        has_drop,
    ) in lora_triton_geoms:
        dtype_pairs: list[tuple[torch.dtype, torch.dtype]] = []
        for lora_dtype in dict.fromkeys((base_dtype, weight_dtype)):
            if lora_dtype in (torch.bfloat16, torch.float16, torch.float32):
                dtype_pairs.append((base_dtype, lora_dtype))
        # Always include (bf16, bf16) when CUDA supports bf16 so fp32-stored base+adapter models
        # trained under bf16 autocast precompile before static CUDA Graph capture.
        if cuda_bf16_supported and (torch.bfloat16, torch.bfloat16) not in dtype_pairs:
            dtype_pairs.append((torch.bfloat16, torch.bfloat16))
        for eff_base_dtype, lora_dtype in dtype_pairs:
            for use_drop in (False, True) if has_drop else (False,):
                warm_fused_lora_triton_kernels(
                    device=dev,
                    base_dtype=eff_base_dtype,
                    lora_dtype=lora_dtype,
                    weight_dtype=weight_dtype,
                    rank=rank,
                    n_branches=n_branches,
                    in_features=in_features,
                    out_splits=out_splits,
                    has_b_biases=has_b_biases,
                    use_dropout=use_drop,
                )

    storage_refcounts = compute_storage_refcounts(model)
    trainable_storage_keys = compute_trainable_storage_keys(model)
    safe_to_warm: list[tuple[torch.Tensor, bool]] = []
    for weight, has_bias in to_warm:
        if has_trainable_storage_alias(model, weight, trainable_storage_keys=trainable_storage_keys):
            register_sm120_mutable_storage_alias(weight)
        else:
            clear_sm120_mutable_storage_alias(weight)
            safe_to_warm.append((weight, has_bias))

    cached_count, cached_bytes = warm_sm120_dense_lowp_weights(
        safe_to_warm,
        offload_members=offload_members,
        storage_refcounts=storage_refcounts,
        on_offloaded=on_offloaded,
        weight_layer_indices=weight_layer_indices or None,
        num_layers=num_decoder_layers or None,
    )

    if (
        zero_sync_ce_mxfp8_lm_head_enabled()
        or (lm_head_bf16_fwd_mxfp8_bwd_enabled() and is_sm120_lm_head_bf16_fwd_mxfp8_bwd_range_active())
    ) and sm120_dense_lowp_mode() != "off":
        lm_head = _find_frozen_lm_head_linear(model)
        if lm_head is not None and id(lm_head.weight) not in grouped_weight_ids:
            # Refuse pre-packing if any trainable parameter (e.g. tied embed_tokens) shares lm_head's storage.
            if has_trainable_storage_alias(model, lm_head.weight, trainable_storage_keys=trainable_storage_keys):
                register_sm120_mutable_storage_alias(lm_head.weight)
            else:
                clear_sm120_mutable_storage_alias(lm_head.weight)
                if zero_sync_ce_mxfp8_lm_head_enabled():
                    lm_count, lm_bytes = warm_sm120_dense_lowp_weights(
                        [(lm_head.weight, lm_head.bias is not None)],
                        mode="mxfp8",
                        offload_members={id(lm_head.weight): [(lm_head, 0, int(lm_head.weight.shape[0]))]},
                        storage_refcounts=storage_refcounts,
                    )
                    cached_count += lm_count
                    cached_bytes += lm_bytes
                    if lm_head.weight.is_cuda:
                        warm_zero_sync_ce_kernels(
                            lm_head.weight.device,
                            lm_head.weight.dtype,
                            hidden_size=int(lm_head.weight.shape[1]),
                            vocab_size=int(lm_head.weight.shape[0]),
                            has_bias=lm_head.bias is not None,
                            zero_tail_raw=False,
                            use_mxfp8=True,
                        )
                else:
                    # Pre-cache only transposed W^T MXFP8 (no forward pack, no BF16 offload) so exact BF16 forward stays on GPU.
                    lm_count, lm_bytes = warm_sm120_dense_lowp_weights(
                        [(lm_head.weight, lm_head.bias is not None)],
                        mode="bf16_fwd_mxfp8_bwd",
                    )
                    cached_count += lm_count
                    cached_bytes += lm_bytes
                    if lm_head.weight.is_cuda:
                        warm_zero_sync_ce_kernels(
                            lm_head.weight.device,
                            lm_head.weight.dtype,
                            hidden_size=int(lm_head.weight.shape[1]),
                            vocab_size=int(lm_head.weight.shape[0]),
                            has_bias=lm_head.bias is not None,
                            zero_tail_raw=False,
                            use_mxfp8=False,
                            use_bf16_fwd_mxfp8_bwd=True,
                        )

    return cached_count, cached_bytes
