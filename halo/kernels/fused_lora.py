"""Fused LoRA linear fast path routing frozen dense base GEMMs through SM120 cached MXFP8/NVFP4 Tensor Cores
with in-place ``addmm_`` adapter epilogues and stateless Philox4x32-7 LoRA dropout for CUDA Graph capture parity."""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import ModulesToSaveWrapper

from halo.env import fused_lora_dropout_enabled, sm120_dense_lowp_min_params, sm120_dense_lowp_plain_linear_enabled
from halo.kernels.lora_dropout import (
    _HAS_TRITON as _HAS_DROPOUT_TRITON,
)
from halo.kernels.lora_dropout import (
    _SUPPORTED_DTYPES as _DROPOUT_SUPPORTED_DTYPES,
)
from halo.kernels.lora_dropout import (
    philox_dropout_lora_a_fwd,
    philox_dropout_lora_bwd_da,
    philox_dropout_lora_bwd_dx_add,
    supports_philox_lora_dropout,
)
from halo.kernels.sm120_dense_lowp import (
    RESTORE_HOOK_ATTR,
    clear_sm120_mutable_storage_alias,
    compute_storage_refcounts,
    compute_trainable_storage_keys,
    find_verified_nvfp4_amax_bits,
    get_sm120_weight_proj_names,
    has_trainable_storage_alias,
    is_offloaded_sm120_weight,
    is_sm120_dense_lowp_active,
    is_sm120_eligible_weight_shape,
    register_sm120_mutable_storage_alias,
    register_sm120_weight_proj_names,
    restore_offloaded_sm120_weight,
    sm120_dense_linear_bwd_dx,
    sm120_dense_linear_fwd,
    sm120_frozen_linear,
    supports_sm120_dense_lowp,
    temporary_offloaded_linear,
    warm_sm120_dense_lowp_weights,
)

_DECODER_LAYER_LIST_ATTRS = ("layers", "h", "layer")
_TEXT_BACKBONE_ATTRS = ("language_model", "thinker", "base_model", "model", "transformer")
_MEDIA_MODULE_NAME = re.compile(r"visual|vision_\w+|\w+_vision|audio_\w+|\w+_audio|multi_modal_projector|mm_projector")
_EXCLUDED_PLAIN_LINEAR_NAMES = frozenset({"lm_head", "embed_tokens", "embed_out", "score", "classifier"})
_PLAIN_LINEAR_FORWARD_ATTR = "_halo_sm120_plain_linear_forward"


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


def _resolved_layer_dtypes(
    x: torch.Tensor, base_weight: torch.Tensor, lora_a_weight: torch.Tensor
) -> tuple[torch.dtype, torch.dtype]:
    autocast_enabled = torch.is_autocast_enabled(x.device.type)
    autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
    base_dtype = autocast_dtype if autocast_enabled else base_weight.dtype
    lora_dtype = autocast_dtype if autocast_enabled else lora_a_weight.dtype
    return base_dtype, lora_dtype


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
    """``F.linear(x, W, b) + ((dropout(x) @ A^T) @ B^T + b_B) * scaling`` with SM120 frozen-base GEMM, stateless
    Philox4x32-7 LoRA dropout, and in-place ``addmm_``."""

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

        base_dtype, lora_dtype = _resolved_layer_dtypes(x, base_weight, lora_a_weight)

        x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
        w_base = _cast_base_weight(base_weight, base_dtype)
        b_base = (
            None if base_bias is None else (base_bias if base_bias.dtype == base_dtype else base_bias.to(base_dtype))
        )

        base_is_frozen = not base_weight.requires_grad and (base_bias is None or not base_bias.requires_grad)
        w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
        w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
        b_b = (
            None
            if lora_b_bias is None
            else (lora_b_bias if lora_b_bias.dtype == lora_dtype else lora_b_bias.to(lora_dtype))
        )

        seed_snap: torch.Tensor | None = None
        use_philox_dropout = dropout_p > 0.0
        # Match stock PEFT: cast the original input directly into lora_dtype rather than rounding through base_dtype.
        x_lora = x_base if base_dtype == lora_dtype else (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype))
        if use_philox_dropout:
            h, seed_snap = philox_dropout_lora_a_fwd(
                x_lora,
                w_a,
                dropout_p,
                lora_dtype=lora_dtype,
                grad_enabled=bool(ctx.next_functions),
            )
        else:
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
        ctx.save_for_backward(
            x_2d, h, None if base_is_frozen else base_weight, lora_a_weight, lora_b_weight, seed_snap
        )
        ctx.frozen_base_weight = base_weight if base_is_frozen else None
        ctx.leading_shape = leading_shape
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.use_philox_dropout = use_philox_dropout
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
        x_2d, h, base_weight, lora_a_weight, lora_b_weight, seed_snap = ctx.saved_tensors
        need_x, need_w_base, need_b_base, need_w_a, need_w_b, need_b_b, _, _ = ctx.needs_input_grad
        scaling = ctx.scaling
        dropout_p = ctx.dropout_p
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
            if ctx.base_is_frozen:
                amax_bits = (
                    find_verified_nvfp4_amax_bits(grad_out, expected_dtype=base_dtype)
                    if grad_out_2d.dtype == base_dtype
                    else None
                )
                grad_x_2d = (
                    sm120_dense_linear_bwd_dx(g_base, w_base, amax_bits=amax_bits)
                    if amax_bits is not None
                    else sm120_dense_linear_bwd_dx(g_base, w_base)
                )
            else:
                grad_x_2d = torch.mm(g_base, w_base)

        grad_w_a: torch.Tensor | None = None
        if need_w_a and grad_h is not None:
            x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
            if ctx.use_philox_dropout:
                assert seed_snap is not None
                grad_w_a = philox_dropout_lora_bwd_da(
                    grad_h,
                    x_lora,
                    dropout_p,
                    lora_dtype=lora_dtype,
                    lora_a_dtype=ctx.lora_a_dtype,
                    seed_snap=seed_snap,
                )
            else:
                grad_w_a = torch.mm(grad_h.t(), x_lora)
                if grad_w_a.dtype != ctx.lora_a_dtype:
                    grad_w_a = grad_w_a.to(ctx.lora_a_dtype)

        grad_x: torch.Tensor | None = None
        if need_x and grad_x_2d is not None:
            if grad_h is not None:
                if base_dtype != lora_dtype and grad_x_2d.dtype != ctx.x_dtype:
                    grad_x_2d = grad_x_2d.to(ctx.x_dtype)
                if ctx.use_philox_dropout:
                    assert seed_snap is not None
                    grad_x_2d = philox_dropout_lora_bwd_dx_add(
                        grad_x_2d,
                        grad_h,
                        w_a,
                        dropout_p,
                        lora_dtype=lora_dtype,
                        seed_snap=seed_snap,
                    )
                elif grad_x_2d.dtype == lora_dtype:
                    grad_x_2d.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
                else:
                    grad_x_2d = grad_x_2d + torch.mm(grad_h, w_a).to(grad_x_2d.dtype)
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
    """Fused vanilla LoRA linear projection matching ``F.linear(x, W, b) + ((dropout(x) @ A^T) @ B^T + b_B) * scaling``."""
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
    """Build the fused forward for vanilla PEFT linears:
    - When active ``lora_dropout > 0`` qualifies for stateless Philox4x32-7 dropout (``HALO_FUSED_LORA_DROPOUT=1``),
      routes every eligible vanilla LoRA projection through :class:`_FusedLoraLinearFunction` (using SM120 lowp for
      eligible frozen bases and exact BF16/FP32 ``F.linear`` otherwise) so checkpointed layers are CUDA-Graph safe.
    - When dropout is inactive, routes SM120-eligible frozen projections through :class:`_FusedLoraLinearFunction` and
      leaves smaller or non-SM120 projections on stock PEFT unchanged."""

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
        if fused_lora_dropout_enabled() and _validate_vanilla_lora(self, x, args, kwargs, allow_active_dropout=True):
            adapter = self.active_adapters[0]
            dropout_p = _active_dropout_p(self.lora_dropout[adapter], training=self.training)
            if dropout_p is not None and dropout_p > 0.0:
                lora_a = self.lora_A[adapter]
                lora_b = self.lora_B[adapter]
                base_dtype, lora_dtype = _resolved_layer_dtypes(x, base.weight, lora_a.weight)
                x_2d = x.reshape(-1, x.shape[-1])
                if supports_philox_lora_dropout(
                    x_2d, lora_a.weight, lora_b.weight, lora_dtype=lora_dtype, base_dtype=base_dtype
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
                0.0,
            )
        if _validate_vanilla_lora(self, x, args, kwargs, allow_active_dropout=True):
            sm120_out = _fused_single_lora_dropout_projection(self, x)
            if sm120_out is not None:
                return sm120_out
        return original_forward(self, x, *args, **kwargs)

    return fast_forward


def is_capture_safe_lora_dropout_module(parent_lora: nn.Module, dropout_module: nn.Module) -> bool:
    """Whether ``dropout_module`` inside ``parent_lora`` is guaranteed to execute on the stateless Philox4x32-7
    ``RecomputeScope`` fast path (never calling PyTorch ``F.dropout``), making it safe inside checkpointed CUDA
    Graphs."""
    if not fused_lora_dropout_enabled():
        return False
    if not getattr(PeftLoraLinear.forward, "_halo_fused_lora_forward", False):
        return False
    if not isinstance(parent_lora, PeftLoraLinear):
        return False
    if (
        parent_lora.disable_adapters
        or parent_lora.merged
        or getattr(parent_lora, "fan_in_fan_out", False)
        or not getattr(parent_lora, "cast_input_dtype_enabled", True)
        or _has_module_hooks(parent_lora)
    ):
        return False
    active = parent_lora.active_adapters
    if len(active) != 1:
        return False
    adapter = active[0]
    if adapter not in parent_lora.lora_A or adapter in parent_lora.lora_variant:
        return False
    if dropout_module is not parent_lora.lora_dropout[adapter]:
        return False
    if type(dropout_module) is not nn.Dropout or _has_module_hooks(dropout_module):
        return False
    base = parent_lora.base_layer
    lora_a = parent_lora.lora_A[adapter]
    lora_b = parent_lora.lora_B[adapter]
    if type(base) is not nn.Linear or type(lora_a) is not nn.Linear or type(lora_b) is not nn.Linear:
        return False
    if lora_a.bias is not None:
        return False
    if _has_module_hooks(base) or _has_module_hooks(lora_a) or _has_module_hooks(lora_b):
        return False
    if not (
        _is_plain_tensor_param(base.weight)
        and _is_plain_tensor_param(base.bias)
        and _is_plain_tensor_param(lora_a.weight)
        and _is_plain_tensor_param(lora_b.weight)
        and _is_plain_tensor_param(lora_b.bias)
    ):
        return False
    if (
        base.weight.dtype not in _DROPOUT_SUPPORTED_DTYPES
        or lora_a.weight.dtype not in _DROPOUT_SUPPORTED_DTYPES
        or lora_b.weight.dtype != lora_a.weight.dtype
    ):
        return False
    if lora_a.weight.is_cuda and not (_HAS_DROPOUT_TRITON and lora_b.weight.is_cuda):
        return False
    return int(lora_a.weight.shape[0]) >= 1


def extract_vanilla_lora_parts_with_dropout(
    layer: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None, float, float] | None:
    """Return ``(base_w, base_b, lora_a_w, lora_b_w, lora_b_b, scaling, dropout_p)`` when ``layer`` is an eligible
    vanilla ``PeftLoraLinear`` for ``x`` (with inactive dropout or capture-safe Philox dropout), else ``None``."""
    if not isinstance(layer, PeftLoraLinear) or _has_module_hooks(layer):
        return None
    if not _validate_vanilla_lora(layer, x, (), {}, allow_active_dropout=True):
        return None
    adapter = layer.active_adapters[0]
    dropout_p = _active_dropout_p(layer.lora_dropout[adapter], training=layer.training)
    if dropout_p is None:
        return None
    base = layer.base_layer
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    if dropout_p > 0.0:
        base_dtype, lora_dtype = _resolved_layer_dtypes(x, base.weight, lora_a.weight)
        x_2d = x.reshape(-1, x.shape[-1])
        if not supports_philox_lora_dropout(
            x_2d, lora_a.weight, lora_b.weight, lora_dtype=lora_dtype, base_dtype=base_dtype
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
    Unadapted plain ``nn.Linear`` modules (handled separately by :func:`discover_sm120_dense_plain_linear_modules`),
    vision towers, ``lm_head``, and projections below ``HALO_SM120_DENSE_LOWP_MIN_PARAMS`` (when ``respect_min_params``
    is True) are skipped.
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


def _sm120_plain_linear_forward(self: nn.Linear, input: torch.Tensor) -> torch.Tensor:
    """SM120-accelerated forward for an unadapted frozen text-decoder ``nn.Linear``, preserving exact fallback
    behavior off SM120, under ``HALO_SM120_DENSE_LOWP=off``, or if parameters are later unfrozen."""
    weight = self.weight
    bias = self.bias
    base_is_frozen = not weight.requires_grad and (bias is None or not bias.requires_grad)
    if not base_is_frozen:
        if is_offloaded_sm120_weight(weight):
            restore_offloaded_sm120_weight(weight, target_device=input.device)
        return F.linear(input, weight, bias)
    if (
        not is_sm120_dense_lowp_active(input.device)
        or not sm120_dense_lowp_plain_linear_enabled()
        or input.ndim < 2
        or input.numel() == 0
        or not _is_plain_tensor_param(weight)
        or not _is_plain_tensor_param(bias)
        or weight.numel() < sm120_dense_lowp_min_params()
    ):
        return temporary_offloaded_linear(input, weight, bias)
    if torch.is_autocast_enabled(input.device.type):
        base_dtype = torch.get_autocast_dtype(input.device.type)
        x_base = input if input.dtype == base_dtype else input.to(base_dtype)
        w_base = _cast_base_weight(weight, base_dtype)
        b_base = None if bias is None else (bias if bias.dtype == base_dtype else bias.to(base_dtype))
    else:
        x_base = input
        w_base = weight
        b_base = bias
    return sm120_frozen_linear(x_base, w_base, b_base)


setattr(_sm120_plain_linear_forward, _PLAIN_LINEAR_FORWARD_ATTR, True)


def _strip_restore_forward_pre_hooks(linear: nn.Linear) -> None:
    """Remove SM120 eager-restore forward pre-hooks from ``linear`` while keeping ``load_state_dict`` hooks intact."""
    stale_keys = [key for key, hook in linear._forward_pre_hooks.items() if getattr(hook, RESTORE_HOOK_ATTR, False)]
    for key in stale_keys:
        del linear._forward_pre_hooks[key]


def is_sm120_plain_linear_wrapped(module: nn.Module) -> bool:
    """Whether ``module`` is an unadapted frozen ``nn.Linear`` approved and wrapped by SM120 plain-linear warmup."""
    return bool(getattr(getattr(module, "forward", None), _PLAIN_LINEAR_FORWARD_ATTR, False))


def install_sm120_plain_linear_forward(linear: nn.Linear) -> None:
    """Idempotently wrap a plain frozen ``nn.Linear`` to run through :func:`sm120_frozen_linear` and remove any
    eager BF16 restore pre-hook so CPU-offloaded weights stay on the SM120 cache path."""
    _strip_restore_forward_pre_hooks(linear)
    if getattr(linear.forward, _PLAIN_LINEAR_FORWARD_ATTR, False):
        return
    linear.forward = MethodType(_sm120_plain_linear_forward, linear)


def _embedding_module_ids(model: nn.Module) -> set[int]:
    """Module IDs of any input/output embedding modules (e.g. ``embed_tokens``, ``lm_head``) reachable from ``model``."""
    excluded: set[int] = set()
    candidates: list[nn.Module] = [model]
    base_model = getattr(model, "base_model", None)
    if isinstance(base_model, nn.Module):
        candidates.append(base_model)
        inner = getattr(base_model, "model", None)
        if isinstance(inner, nn.Module):
            candidates.append(inner)
    for owner in candidates:
        for getter_name in ("get_input_embeddings", "get_output_embeddings"):
            getter = getattr(owner, getter_name, None)
            if not callable(getter):
                continue
            try:
                found = getter()
            except (AttributeError, NotImplementedError):
                continue
            if isinstance(found, nn.Module):
                excluded.add(id(found))
    return excluded


def _resolve_text_decoder_layers(model: nn.Module) -> tuple[str, nn.Module] | None:
    """Resolve ``(prefix, layer_list)`` for the primary text decoder stack, skipping media and speech sub-towers."""
    candidate: nn.Module | None = model
    parts: list[str] = []
    seen: set[int] = set()
    while isinstance(candidate, nn.Module) and id(candidate) not in seen:
        seen.add(id(candidate))
        for layer_attr in _DECODER_LAYER_LIST_ATTRS:
            layer_list = candidate._modules.get(layer_attr)
            if isinstance(layer_list, nn.Module):
                return ".".join([*parts, layer_attr]), layer_list
        next_attr = next(
            (
                attr
                for attr in _TEXT_BACKBONE_ATTRS
                if isinstance((child := candidate._modules.get(attr)), nn.Module) and id(child) not in seen
            ),
            None,
        )
        if next_attr is None:
            return None
        parts.append(next_attr)
        candidate = candidate._modules[next_attr]
    return None


def discover_sm120_dense_plain_linear_modules(
    model: nn.Module,
    *,
    respect_min_params: bool = True,
    exclude_weight_ids: set[int] | None = None,
) -> list[tuple[str, str, nn.Linear]]:
    """Discover eligible unadapted frozen plain ``nn.Linear`` projections inside the resolved text decoder stack.

    Walks only the resolved text decoder layer list (excluding vision/audio/speech sub-towers such as ``talker``),
    skips tuner subtrees (``BaseTunerLayer`` / ``ModulesToSaveWrapper``), embeddings (``lm_head`` / ``embed_tokens``),
    hooked or quantized modules, and projections below ``HALO_SM120_DENSE_LOWP_MIN_PARAMS`` (when
    ``respect_min_params`` is True). Returns ``(module_path, leaf_proj_name, linear)`` and registers each weight's
    canonical projection name.
    """
    if not sm120_dense_lowp_plain_linear_enabled():
        return []
    resolved = _resolve_text_decoder_layers(model)
    if resolved is None:
        return []
    layers_prefix, layer_list = resolved
    discovered: list[tuple[str, str, nn.Linear]] = []
    seen_weight_ids: set[int] = set(exclude_weight_ids) if exclude_weight_ids is not None else set()
    visited_modules: set[int] = set()
    excluded_module_ids = _embedding_module_ids(model)
    min_params = sm120_dense_lowp_min_params() if respect_min_params else 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        for child_name, child in parent.named_children():
            if child is None or id(child) in visited_modules:
                continue
            visited_modules.add(id(child))
            if isinstance(child, (BaseTunerLayer, ModulesToSaveWrapper)) or _MEDIA_MODULE_NAME.fullmatch(child_name):
                continue
            mod_name = f"{prefix}.{child_name}" if prefix else child_name
            if (
                type(child) is nn.Linear
                and id(child) not in excluded_module_ids
                and child_name not in _EXCLUDED_PLAIN_LINEAR_NAMES
                and not _has_module_hooks(child)
                and _is_plain_tensor_param(child.weight)
                and _is_plain_tensor_param(child.bias)
                and not child.weight.requires_grad
                and (child.bias is None or not child.bias.requires_grad)
                and not getattr(child.weight, "is_quantized", False)
                and id(child.weight) not in seen_weight_ids
                and (
                    not respect_min_params
                    or is_sm120_eligible_weight_shape(
                        child.weight.shape[0], child.weight.shape[1], min_params=min_params
                    )
                )
            ):
                seen_weight_ids.add(id(child.weight))
                if child_name:
                    register_sm120_weight_proj_names(child.weight, child_name)
                discovered.append((mod_name, child_name, child))
                continue
            _walk(child, mod_name)

    _walk(layer_list, layers_prefix)
    return discovered


def _install_plain_linear_for_weight(plain_by_weight_id: dict[int, nn.Linear], weight_id: int) -> None:
    linear = plain_by_weight_id.get(weight_id)
    if linear is not None:
        install_sm120_plain_linear_forward(linear)


def warm_sm120_dense_lora_model(model: nn.Module) -> tuple[int, int]:
    """Stream layer-by-layer SM120 MXFP8/NVFP4 pre-quantization of all eligible frozen dense LoRA base weights and
    unadapted frozen text-decoder ``nn.Linear`` projections on ``model``, immediately offload exclusive BF16 base
    storages to CPU backups, wrap eligible plain linears via bound-weight-ID callbacks, and precompile Triton+CuTeDSL
    kernels. Returns ``(cached_projection_count, total_cached_bytes)``."""
    lora_discovered = discover_sm120_dense_lora_modules(model)
    lora_weight_ids = {id(base.weight) for _, _, base in lora_discovered}
    plain_discovered = discover_sm120_dense_plain_linear_modules(model, exclude_weight_ids=lora_weight_ids)
    discovered = [*lora_discovered, *plain_discovered]
    if not discovered:
        return 0, 0
    plain_by_weight_id = {id(linear.weight): linear for _, _, linear in plain_discovered}
    storage_refcounts = compute_storage_refcounts(model)
    trainable_storage_keys = compute_trainable_storage_keys(model)
    safe_to_warm: list[tuple[torch.Tensor, bool]] = []
    offload_members: dict[int, list[tuple[nn.Linear, int, int]]] = {}
    plain_callbacks: dict[int, Callable[[], None]] = {}
    for _, _, base in discovered:
        wid = id(base.weight)
        if has_trainable_storage_alias(model, base.weight, trainable_storage_keys=trainable_storage_keys):
            register_sm120_mutable_storage_alias(base.weight)
            plain_by_weight_id.pop(wid, None)
            continue
        clear_sm120_mutable_storage_alias(base.weight)
        safe_to_warm.append((base.weight, base.bias is not None))
        offload_members[wid] = [(base, 0, int(base.weight.shape[0]))]
        if wid in plain_by_weight_id:
            plain_callbacks[wid] = functools.partial(_install_plain_linear_for_weight, plain_by_weight_id, wid)

    return warm_sm120_dense_lowp_weights(
        safe_to_warm,
        offload_members=offload_members,
        storage_refcounts=storage_refcounts,
        on_offloaded=plain_callbacks or None,
        on_cached=plain_callbacks or None,
    )
