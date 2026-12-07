"""Fused LoRA linear fast path routing frozen dense base GEMMs through SM120 cached MXFP8/NVFP4 Tensor Cores
with in-place ``addmm_`` adapter epilogues and exact stock PEFT parity for dropout and non-vanilla adapters."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.env import sm120_dense_lowp_min_params
from halo.kernels.sm120_dense_lowp import (
    RESTORE_HOOK_ATTR,
    clear_sm120_mutable_storage_alias,
    compute_storage_refcounts,
    compute_trainable_storage_keys,
    get_sm120_weight_proj_names,
    has_trainable_storage_alias,
    is_offloaded_sm120_weight,
    is_sm120_dense_lowp_active,
    is_sm120_eligible_weight_shape,
    register_sm120_mutable_storage_alias,
    register_sm120_weight_proj_names,
    sm120_dense_linear_bwd_dx,
    sm120_dense_linear_fwd,
    sm120_frozen_linear,
    supports_sm120_dense_lowp,
    temporary_offloaded_linear,
    warm_sm120_dense_lowp_weights,
)


def _has_module_hooks(module: nn.Module) -> bool:
    has_user_pre_hooks = any(
        not getattr(hook, RESTORE_HOOK_ATTR, False) for hook in module._forward_pre_hooks.values()
    )
    return bool(has_user_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks)


def _dropout_is_inactive(dropout: nn.Module, *, training: bool) -> bool:
    if not training or isinstance(dropout, nn.Identity):
        return True
    return getattr(dropout, "p", None) == 0.0


def _is_plain_tensor_param(param: torch.Tensor | None) -> bool:
    return param is None or type(param.data) is torch.Tensor


def _cast_base_weight(base_weight: torch.Tensor, base_dtype: torch.dtype) -> torch.Tensor:
    if base_weight.dtype == base_dtype:
        return base_weight
    casted = base_weight.to(base_dtype)
    proj_names = get_sm120_weight_proj_names(base_weight)
    if proj_names:
        register_sm120_weight_proj_names(casted, proj_names)
    return casted


class _FusedLoraLinearFunction(torch.autograd.Function):
    """``F.linear(x, W, b) + ((x @ A^T) @ B^T + b_B) * scaling`` with SM120 frozen-base GEMM and in-place ``addmm_``."""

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
        w_base = _cast_base_weight(base_weight, base_dtype)
        b_base = (
            None if base_bias is None else (base_bias if base_bias.dtype == base_dtype else base_bias.to(base_dtype))
        )

        base_is_frozen = not base_weight.requires_grad and (base_bias is None or not base_bias.requires_grad)
        x_lora = x_base if base_dtype == lora_dtype else (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype))
        w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
        w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
        b_b = (
            None
            if lora_b_bias is None
            else (lora_b_bias if lora_b_bias.dtype == lora_dtype else lora_b_bias.to(lora_dtype))
        )

        h = torch.mm(x_lora, w_a.t())
        out = sm120_dense_linear_fwd(x_base, w_base, b_base) if base_is_frozen else F.linear(x_base, w_base, b_base)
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

        # Preserve the registered frozen owner outside saved_tensors_hooks so outer bypass hooks (e.g. COAT
        # tensor.detach()) never change id(base_weight) and miss the SM120 cache or CPU-offload registry in backward.
        ctx.save_for_backward(x_2d, h, None if base_is_frozen else base_weight, lora_a_weight, lora_b_weight)
        ctx.frozen_base_weight = base_weight if base_is_frozen else None
        ctx.leading_shape = leading_shape
        ctx.scaling = scaling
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

        grad_x_2d: torch.Tensor | None = None
        if need_x:
            raw_base = ctx.frozen_base_weight if ctx.frozen_base_weight is not None else base_weight
            w_base = _cast_base_weight(raw_base, base_dtype)
            grad_x_2d = sm120_dense_linear_bwd_dx(g_base, w_base) if ctx.base_is_frozen else torch.mm(g_base, w_base)

        grad_w_a: torch.Tensor | None = None
        if need_w_a and grad_h is not None:
            x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
            grad_w_a = torch.mm(grad_h.t(), x_lora)
            if grad_w_a.dtype != ctx.lora_a_dtype:
                grad_w_a = grad_w_a.to(ctx.lora_a_dtype)

        grad_x: torch.Tensor | None = None
        if need_x and grad_x_2d is not None:
            if grad_h is not None:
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
    """Fused vanilla LoRA linear projection matching ``F.linear(x, W, b) + ((x @ A^T) @ B^T + b_B) * scaling``."""
    return _FusedLoraLinearFunction.apply(
        x, base_weight, base_bias, lora_a_weight, lora_b_weight, lora_b_bias, scaling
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
    w_base = _cast_base_weight(base.weight, base_dtype)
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


def build_fused_lora_forward(original_forward: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Build the SM120 fused forward for vanilla PEFT linears; when ``HALO_SM120_DENSE_LOWP=off`` or off SM120
    hardware, bypasses the fused epilogue and runs stock PEFT unchanged."""

    @functools.wraps(original_forward)
    def fast_forward(self: PeftLoraLinear, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        base = self.base_layer
        # Disabled-adapter fallback on a CPU-offloaded weight streams a strictly temporary device copy so BF16
        # never permanently double-resides on GPU alongside SM120 low-precision packs.
        if (
            self.disable_adapters
            and not args
            and not kwargs
            and type(base) is nn.Linear
            and not _has_module_hooks(base)
            and is_offloaded_sm120_weight(base.weight)
        ):
            return temporary_offloaded_linear(x, base.weight, base.bias)
        if not is_sm120_dense_lowp_active(x.device):
            return original_forward(self, x, *args, **kwargs)
        if type(base) is nn.Linear and base.weight.numel() < sm120_dense_lowp_min_params():
            return original_forward(self, x, *args, **kwargs)
        if _validate_vanilla_lora(self, x, args, kwargs, allow_active_dropout=False):
            adapter = self.active_adapters[0]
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
        if _validate_vanilla_lora(self, x, args, kwargs, allow_active_dropout=True):
            sm120_out = _fused_single_lora_dropout_projection(self, x)
            if sm120_out is not None:
                return sm120_out
        return original_forward(self, x, *args, **kwargs)

    return fast_forward


def _frozen_base_layer(layer: nn.Module) -> nn.Linear | None:
    """Return the plain frozen ``nn.Linear`` base of an eligible ``PeftLoraLinear`` (or ``None`` if ineligible)."""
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


def discover_sm120_dense_lora_modules(
    model: nn.Module,
    *,
    respect_min_params: bool = True,
) -> list[tuple[str, str, nn.Linear]]:
    """Discover every eligible frozen ``PeftLoraLinear`` base projection on ``model`` in module order.

    Returns ``(module_path, leaf_proj_name, base_linear)`` and registers each base weight's canonical projection name.
    Unadapted plain ``nn.Linear`` modules (such as attention output gates, vision towers, and ``lm_head``) and
    projections below ``HALO_SM120_DENSE_LOWP_MIN_PARAMS`` (when ``respect_min_params`` is True) are skipped.
    """
    discovered: list[tuple[str, str, nn.Linear]] = []
    seen_weight_ids: set[int] = set()
    min_params = sm120_dense_lowp_min_params() if respect_min_params else 0
    for mod_name, module in model.named_modules():
        base = _frozen_base_layer(module)
        if base is None or id(base.weight) in seen_weight_ids:
            continue
        if respect_min_params and not is_sm120_eligible_weight_shape(
            base.weight.shape[0], base.weight.shape[1], min_params=min_params
        ):
            continue
        seen_weight_ids.add(id(base.weight))
        leaf_name = mod_name.rsplit(".", 1)[-1]
        if leaf_name:
            register_sm120_weight_proj_names(base.weight, leaf_name)
        discovered.append((mod_name, leaf_name, base))
    return discovered


def warm_sm120_dense_lora_model(model: nn.Module) -> tuple[int, int]:
    """Stream layer-by-layer SM120 MXFP8/NVFP4 pre-quantization of all eligible frozen dense LoRA base weights on
    ``model``, immediately offload exclusive BF16 base storages to CPU backups, and precompile Triton+CuTeDSL kernels.
    Returns ``(cached_projection_count, total_cached_bytes)``."""
    discovered = discover_sm120_dense_lora_modules(model)
    if not discovered:
        return 0, 0
    storage_refcounts = compute_storage_refcounts(model)
    trainable_storage_keys = compute_trainable_storage_keys(model)
    safe_to_warm: list[tuple[torch.Tensor, bool]] = []
    offload_members: dict[int, list[tuple[nn.Linear, int, int]]] = {}
    for _, _, base in discovered:
        if has_trainable_storage_alias(model, base.weight, trainable_storage_keys=trainable_storage_keys):
            register_sm120_mutable_storage_alias(base.weight)
            continue
        clear_sm120_mutable_storage_alias(base.weight)
        safe_to_warm.append((base.weight, base.bias is not None))
        offload_members[id(base.weight)] = [(base, 0, int(base.weight.shape[0]))]

    return warm_sm120_dense_lowp_weights(
        safe_to_warm,
        offload_members=offload_members,
        storage_refcounts=storage_refcounts,
    )
