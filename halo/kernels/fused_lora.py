"""Fused cuBLAS fast path for vanilla PEFT LoRA ``Linear`` layers when dropout is inactive.
Eliminates full-width ``[N, out]`` adapter intermediates, redundant ``* scaling`` and ``+`` kernels,
and wasted fp32 activation casts under bf16 autocast via in-place ``addmm_`` in forward and backward."""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as PeftLoraLinear

_PATCHED_ATTR = "_halo_fused_lora_forward"


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks
    )


def _dropout_is_inactive(dropout: nn.Module, *, training: bool) -> bool:
    if not training or isinstance(dropout, nn.Identity):
        return True
    return getattr(dropout, "p", None) == 0.0


def _is_plain_tensor_param(param: torch.Tensor | None) -> bool:
    return param is None or type(param.data) is torch.Tensor


class _FusedLoraLinearFunction(torch.autograd.Function):
    """``F.linear(x, W, b) + ((x @ Aᵀ) @ Bᵀ + b_B) * scaling`` with fused ``addmm_`` epilogues."""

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
        b_base = (
            None if base_bias is None else (base_bias if base_bias.dtype == base_dtype else base_bias.to(base_dtype))
        )

        x_lora = x_base if base_dtype == lora_dtype else (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype))
        w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
        w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
        b_b = (
            None
            if lora_b_bias is None
            else (lora_b_bias if lora_b_bias.dtype == lora_dtype else lora_b_bias.to(lora_dtype))
        )

        h = torch.mm(x_lora, w_a.t())
        out = F.linear(x_base, w_base, b_base)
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

        ctx.save_for_backward(x_2d, h, base_weight, lora_a_weight, lora_b_weight)
        ctx.leading_shape = leading_shape
        ctx.scaling = scaling
        ctx.base_dtype = base_dtype
        ctx.lora_dtype = lora_dtype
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
        x_2d, h, base_weight, lora_a_weight, lora_b_weight = ctx.saved_tensors
        need_x, need_w_base, need_b_base, need_w_a, need_w_b, need_b_b, _ = ctx.needs_input_grad
        scaling = ctx.scaling
        base_dtype = ctx.base_dtype
        lora_dtype = ctx.lora_dtype

        grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
        g_base = grad_out_2d if grad_out_2d.dtype == base_dtype else grad_out_2d.to(base_dtype)
        g_lora = (
            g_base
            if base_dtype == lora_dtype
            else (grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype))
        )

        w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
        w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)

        grad_h: torch.Tensor | None = None
        if need_x or need_w_a:
            grad_h = torch.mm(g_lora, w_b)
            if scaling != 1.0:
                grad_h.mul_(scaling)

        grad_w_b: torch.Tensor | None = None
        if need_w_b:
            h_scaled = h if scaling == 1.0 else h * scaling
            grad_w_b = torch.mm(g_lora.t(), h_scaled)
            if grad_w_b.dtype != ctx.lora_b_dtype:
                grad_w_b = grad_w_b.to(ctx.lora_b_dtype)

        grad_b_b: torch.Tensor | None = None
        if ctx.has_lora_b_bias and need_b_b:
            grad_b_b = g_lora.sum(dim=0)
            if scaling != 1.0:
                grad_b_b = grad_b_b * scaling
            if grad_b_b.dtype != ctx.lora_b_bias_dtype:
                grad_b_b = grad_b_b.to(ctx.lora_b_bias_dtype)

        grad_w_a: torch.Tensor | None = None
        if need_w_a:
            x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
            grad_w_a = torch.mm(grad_h.t(), x_lora)
            if grad_w_a.dtype != ctx.lora_a_dtype:
                grad_w_a = grad_w_a.to(ctx.lora_a_dtype)

        grad_x: torch.Tensor | None = None
        if need_x:
            w_base = base_weight if base_weight.dtype == base_dtype else base_weight.to(base_dtype)
            grad_x_2d = torch.mm(g_base, w_base)
            if base_dtype == lora_dtype:
                grad_x_2d.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
            else:
                grad_x_2d = grad_x_2d + torch.mm(grad_h, w_a).to(base_dtype)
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

        return grad_x, grad_w_base, grad_b_base, grad_w_a, grad_w_b, grad_b_b, None


def fused_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    lora_b_bias: torch.Tensor | None,
    scaling: float,
) -> torch.Tensor:
    """Fused vanilla LoRA linear projection matching ``F.linear(x, W, b) + ((x @ Aᵀ) @ Bᵀ + b_B) * scaling``."""
    return _FusedLoraLinearFunction.apply(
        x, base_weight, base_bias, lora_a_weight, lora_b_weight, lora_b_bias, scaling
    )


def _can_use_fused_lora(layer: PeftLoraLinear, x: torch.Tensor, args: tuple, kwargs: dict) -> bool:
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
    if not _dropout_is_inactive(layer.lora_dropout[adapter], training=layer.training):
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


def patch_peft_lora_linear() -> None:
    """Install the fused cuBLAS fast path on ``peft.tuners.lora.layer.Linear.forward``. Idempotent; non-vanilla
    layers (DoRA, dropout > 0, QLoRA/quantized base, DTensor, multiple adapters, hooks) run stock PEFT."""
    if getattr(PeftLoraLinear.forward, _PATCHED_ATTR, False):
        return
    original_forward = PeftLoraLinear.forward

    @functools.wraps(original_forward)
    def fast_forward(self: PeftLoraLinear, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not _can_use_fused_lora(self, x, args, kwargs):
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
        )

    setattr(fast_forward, _PATCHED_ATTR, True)
    PeftLoraLinear.forward = fast_forward
