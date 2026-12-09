"""Fused LoRA linear fast path routing frozen dense base GEMMs through SM120 cached MXFP8/NVFP4 Tensor Cores
with in-place ``addmm_`` adapter epilogues and stateless Philox4x32-7 LoRA dropout for CUDA Graph capture parity."""

from __future__ import annotations

import contextlib
import functools
import re
import threading
import weakref
from collections.abc import Callable, Iterator
from types import MethodType
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import ModulesToSaveWrapper

from halo.env import (
    fused_lora_dropout_enabled,
    lora_multibranch_dropout_enabled,
    muse_grouped_philox_fanin_enabled,
    muse_pack_kv_base_enabled,
    sm120_dense_lowp_min_params,
    sm120_dense_lowp_plain_linear_enabled,
)
from halo.kernels.coat_actcomp import (
    has_enclosing_coat_actcomp_scope,
    lookup_active_lazy_centered_norm,
    record_active_coat_lazy_norm_hit,
)
from halo.kernels.lora_bwd_fusion import (
    fused_lora_bwd_dy_dh_db,
    grouped_philox_lora_bwd_dx_fanin,
    warm_muse_lora_bwd_kernels,
)
from halo.kernels.lora_dropout import (
    _HAS_TRITON as _HAS_DROPOUT_TRITON,
)
from halo.kernels.lora_dropout import (
    _SUPPORTED_DTYPES as _DROPOUT_SUPPORTED_DTYPES,
)
from halo.kernels.lora_dropout import (
    lazy_norm_philox_dropout_multibranch_bwd_da,
    philox_dropout_lora_a_fwd,
    philox_dropout_lora_bwd_da,
    philox_dropout_lora_bwd_dx_add,
    philox_dropout_multibranch_lora_a_fwd,
    philox_dropout_multibranch_lora_bwd_da,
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
    is_sm120_w6a8_fwd_weight,
    register_sm120_mutable_storage_alias,
    register_sm120_w6a8_fwd_weight,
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
_PACKED_KV_HOOK_ATTR = "_halo_packed_kv_state_dict_hook"
_PACKED_KV_STORAGE_REF_ATTR = "_halo_packed_kv_storage_ref"
_PACKED_KV_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MUSE_POINTWISE_PATCHED_ATTR = "_halo_muse_glimmer_pointwise"
_MUSE_SUPPORTED_WARMUP_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Reentrant thread-local depth counter gating Muse-only Triton B2 LoRA backward dispatch.
_muse_lorafusion_bwd_local = threading.local()


def is_muse_lorafusion_bwd_scope_active() -> bool:
    """Whether the current thread is executing inside a patched Muse Glimmer forward scope."""
    return getattr(_muse_lorafusion_bwd_local, "depth", 0) > 0


@contextlib.contextmanager
def muse_lorafusion_bwd_scope() -> Iterator[None]:
    """Scope Muse-only LoRAFusion backward dispatch so non-Muse adapters never route into Muse Triton B2."""
    depth = getattr(_muse_lorafusion_bwd_local, "depth", 0)
    _muse_lorafusion_bwd_local.depth = depth + 1
    try:
        yield
    finally:
        _muse_lorafusion_bwd_local.depth = depth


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
    if is_sm120_w6a8_fwd_weight(base_weight):
        register_sm120_w6a8_fwd_weight(casted)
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
        ctx.use_muse_b2 = is_muse_lorafusion_bwd_scope_active()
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
        grad_w_b: torch.Tensor | None = None
        need_dh = need_x or need_w_a
        if ctx.use_muse_b2 and (need_dh or need_w_b):
            grad_h, grad_w_b = fused_lora_bwd_dy_dh_db(
                g_lora,
                h,
                w_b,
                scaling,
                lora_dtype=lora_dtype,
                lora_b_dtype=ctx.lora_b_dtype,
                compute_dh=need_dh,
                compute_db=need_w_b,
            )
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
            grad_x = grad_x_2d.view(*ctx.leading_shape, grad_x_2d.shape[1])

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


class _FusedMultiBranchLoraLinearFunction(torch.autograd.Function):
    """Multi-branch (2-way or 3-way) vanilla LoRA projections sharing one input ``x`` with single-read Philox4x32-7
    forward dropout and direct-unpack lazy centered-RMSNorm COAT backward (zero BF16 ``x_norm`` materialization)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dropout_p: float,
        scalings: tuple[float, ...],
        *branch_tensors: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        n_branches = len(scalings)
        leading_shape = x.shape[:-1]
        in_features = x.shape[-1]
        x_2d = x.reshape(-1, in_features)

        base_weights: list[torch.Tensor] = []
        base_biases: list[torch.Tensor | None] = []
        lora_a_weights: list[torch.Tensor] = []
        lora_b_weights: list[torch.Tensor] = []
        lora_b_biases: list[torch.Tensor | None] = []
        base_is_frozen: list[bool] = []
        for i in range(n_branches):
            off = 5 * i
            bw = branch_tensors[off]
            bb = branch_tensors[off + 1]
            la = branch_tensors[off + 2]
            lb = branch_tensors[off + 3]
            lbb = branch_tensors[off + 4]
            assert bw is not None and la is not None and lb is not None
            base_weights.append(bw)
            base_biases.append(bb)
            lora_a_weights.append(la)
            lora_b_weights.append(lb)
            lora_b_biases.append(lbb)
            base_is_frozen.append(not bw.requires_grad and (bb is None or not bb.requires_grad))

        base_dtype, lora_dtype = _resolved_layer_dtypes(x, base_weights[0], lora_a_weights[0])
        x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
        x_lora = x_base if base_dtype == lora_dtype else (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype))

        hs, seed_snaps = philox_dropout_multibranch_lora_a_fwd(
            x_lora,
            tuple(lora_a_weights),
            dropout_p,
            lora_dtype=lora_dtype,
            grad_enabled=bool(ctx.next_functions),
        )

        outs: list[torch.Tensor] = []
        for i in range(n_branches):
            w_base = _cast_base_weight(base_weights[i], base_dtype)
            bb = base_biases[i]
            b_base = None if bb is None else (bb if bb.dtype == base_dtype else bb.to(base_dtype))
            out = (
                sm120_dense_linear_fwd(x_base, w_base, b_base)
                if base_is_frozen[i]
                else F.linear(x_base, w_base, b_base)
            )
            w_b = lora_b_weights[i] if lora_b_weights[i].dtype == lora_dtype else lora_b_weights[i].to(lora_dtype)
            lbb = lora_b_biases[i]
            b_b = None if lbb is None else (lbb if lbb.dtype == lora_dtype else lbb.to(lora_dtype))
            scaling = scalings[i]
            if base_dtype == lora_dtype:
                out.addmm_(hs[i], w_b.t(), beta=1.0, alpha=scaling)
                if b_b is not None:
                    out.add_(b_b, alpha=scaling)
            else:
                out_lora = out.to(lora_dtype)
                out_lora.addmm_(hs[i], w_b.t(), beta=1.0, alpha=scaling)
                if b_b is not None:
                    out_lora.add_(b_b, alpha=scaling)
                out = out_lora.to(base_dtype)
            outs.append(out.view(*leading_shape, base_weights[i].shape[0]))

        lazy_ref = (
            lookup_active_lazy_centered_norm(x)
            if (
                bool(ctx.next_functions)
                and all(base_is_frozen)
                and x_2d.is_contiguous()
                and x.dtype == torch.bfloat16
                and base_dtype == torch.bfloat16
                and lora_dtype == torch.bfloat16
            )
            else None
        )
        saved_base_weights = tuple(
            None if frozen else bw for bw, frozen in zip(base_weights, base_is_frozen, strict=True)
        )
        if lazy_ref is not None:
            record_active_coat_lazy_norm_hit(x, group_size=lazy_ref.group_size)
            ctx.save_for_backward(
                lazy_ref.q_x,
                lazy_ref.s_x,
                lazy_ref.rstd,
                lazy_ref.weight,
                *hs,
                *saved_base_weights,
                *lora_a_weights,
                *lora_b_weights,
                *seed_snaps,
            )
            ctx.use_lazy_norm = True
            ctx.lazy_group_size = lazy_ref.group_size
            ctx.lazy_weight_version = lazy_ref.weight_version
            ctx.x_2d_shape = (int(x_2d.shape[0]), int(x_2d.shape[1]))
        else:
            ctx.save_for_backward(
                x_2d,
                *hs,
                *saved_base_weights,
                *lora_a_weights,
                *lora_b_weights,
                *seed_snaps,
            )
            ctx.use_lazy_norm = False
            ctx.lazy_group_size = 0
            ctx.lazy_weight_version = 0
            ctx.x_2d_shape = (int(x_2d.shape[0]), int(x_2d.shape[1]))

        ctx.n_branches = n_branches
        ctx.frozen_base_weights = tuple(
            bw if frozen else None for bw, frozen in zip(base_weights, base_is_frozen, strict=True)
        )
        ctx.leading_shape = leading_shape
        ctx.scalings = scalings
        ctx.dropout_p = dropout_p
        ctx.base_dtype = base_dtype
        ctx.lora_dtype = lora_dtype
        ctx.base_is_frozen = tuple(base_is_frozen)
        ctx.has_base_bias = tuple(bb is not None for bb in base_biases)
        ctx.has_lora_b_bias = tuple(lbb is not None for lbb in lora_b_biases)
        ctx.x_dtype = x.dtype
        ctx.base_weight_dtypes = tuple(bw.dtype for bw in base_weights)
        ctx.base_bias_dtypes = tuple(bb.dtype if bb is not None else None for bb in base_biases)
        ctx.lora_a_dtypes = tuple(la.dtype for la in lora_a_weights)
        ctx.lora_b_dtypes = tuple(lb.dtype for lb in lora_b_weights)
        ctx.lora_b_bias_dtypes = tuple(lbb.dtype if lbb is not None else None for lbb in lora_b_biases)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        n = ctx.n_branches
        saved = ctx.saved_tensors
        if ctx.use_lazy_norm:
            q_x, s_x, rstd, norm_weight = saved[0], saved[1], saved[2], saved[3]
            x_2d = None
            offset = 4
        else:
            x_2d = saved[0]
            q_x = s_x = rstd = norm_weight = None
            offset = 1

        hs = saved[offset : offset + n]
        base_weights = saved[offset + n : offset + 2 * n]
        lora_a_weights = saved[offset + 2 * n : offset + 3 * n]
        lora_b_weights = saved[offset + 3 * n : offset + 4 * n]
        seed_snaps = saved[offset + 4 * n : offset + 5 * n]

        need_x = ctx.needs_input_grad[0]
        base_dtype = ctx.base_dtype
        lora_dtype = ctx.lora_dtype
        dropout_p = ctx.dropout_p

        grad_hs: list[torch.Tensor | None] = [None] * n
        da_grad_hs: list[torch.Tensor | None] = [None] * n
        grad_w_bs: list[torch.Tensor | None] = [None] * n
        grad_b_bs: list[torch.Tensor | None] = [None] * n
        grad_w_bases: list[torch.Tensor | None] = [None] * n
        grad_b_bases: list[torch.Tensor | None] = [None] * n
        w_as: list[torch.Tensor | None] = [None] * n
        grad_x_2d: torch.Tensor | None = None

        for i in range(n):
            grad_out = grad_outs[i]
            if grad_out is None:
                continue
            off = 3 + 5 * i
            need_w_base, need_b_base, need_w_a, need_w_b, need_b_b = ctx.needs_input_grad[off : off + 5]
            scaling = ctx.scalings[i]

            grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
            g_base = grad_out_2d if grad_out_2d.dtype == base_dtype else grad_out_2d.to(base_dtype)
            g_lora = (
                g_base
                if base_dtype == lora_dtype
                else (grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype))
            )

            w_a = lora_a_weights[i] if lora_a_weights[i].dtype == lora_dtype else lora_a_weights[i].to(lora_dtype)
            w_b = lora_b_weights[i] if lora_b_weights[i].dtype == lora_dtype else lora_b_weights[i].to(lora_dtype)
            w_as[i] = w_a

            if need_x or need_w_a:
                grad_h = torch.mm(g_lora, w_b)
                if scaling != 1.0:
                    grad_h.mul_(scaling)
                grad_hs[i] = grad_h
                if need_w_a:
                    da_grad_hs[i] = grad_h

            if need_w_b:
                h_scaled = hs[i] if scaling == 1.0 else hs[i] * scaling
                grad_w_b = torch.mm(g_lora.t(), h_scaled)
                if grad_w_b.dtype != ctx.lora_b_dtypes[i]:
                    grad_w_b = grad_w_b.to(ctx.lora_b_dtypes[i])
                grad_w_bs[i] = grad_w_b

            if ctx.has_lora_b_bias[i] and need_b_b:
                grad_b_b = g_lora.sum(dim=0)
                if scaling != 1.0:
                    grad_b_b = grad_b_b * scaling
                if grad_b_b.dtype != ctx.lora_b_bias_dtypes[i]:
                    grad_b_b = grad_b_b.to(ctx.lora_b_bias_dtypes[i])
                grad_b_bs[i] = grad_b_b

            if need_x:
                raw_base = ctx.frozen_base_weights[i] if ctx.frozen_base_weights[i] is not None else base_weights[i]
                w_base = _cast_base_weight(raw_base, base_dtype)
                if ctx.base_is_frozen[i]:
                    amax_bits = (
                        find_verified_nvfp4_amax_bits(grad_out, expected_dtype=base_dtype)
                        if grad_out_2d.dtype == base_dtype
                        else None
                    )
                    gx_i = (
                        sm120_dense_linear_bwd_dx(g_base, w_base, amax_bits=amax_bits)
                        if amax_bits is not None
                        else sm120_dense_linear_bwd_dx(g_base, w_base)
                    )
                else:
                    gx_i = torch.mm(g_base, w_base)
                if grad_x_2d is None:
                    grad_x_2d = gx_i
                else:
                    grad_x_2d.add_(gx_i)

            if need_w_base:
                assert x_2d is not None
                x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
                grad_w_base = torch.mm(g_base.t(), x_base)
                if grad_w_base.dtype != ctx.base_weight_dtypes[i]:
                    grad_w_base = grad_w_base.to(ctx.base_weight_dtypes[i])
                grad_w_bases[i] = grad_w_base

            if ctx.has_base_bias[i] and need_b_base:
                grad_b_base = g_base.sum(dim=0)
                if grad_b_base.dtype != ctx.base_bias_dtypes[i]:
                    grad_b_base = grad_b_base.to(ctx.base_bias_dtypes[i])
                grad_b_bases[i] = grad_b_base

        if any(g is not None for g in da_grad_hs):
            if ctx.use_lazy_norm:
                assert q_x is not None and s_x is not None and rstd is not None and norm_weight is not None
                grad_w_as = lazy_norm_philox_dropout_multibranch_bwd_da(
                    tuple(da_grad_hs),
                    q_x,
                    s_x,
                    rstd,
                    norm_weight,
                    orig_shape=ctx.x_2d_shape,
                    group_size=ctx.lazy_group_size,
                    weight_version=ctx.lazy_weight_version,
                    dropout_p=dropout_p,
                    lora_dtype=lora_dtype,
                    lora_a_dtypes=ctx.lora_a_dtypes,
                    seed_snaps=seed_snaps,
                )
            else:
                assert x_2d is not None
                x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
                grad_w_as = philox_dropout_multibranch_lora_bwd_da(
                    tuple(da_grad_hs),
                    x_lora,
                    dropout_p,
                    lora_dtype=lora_dtype,
                    lora_a_dtypes=ctx.lora_a_dtypes,
                    seed_snaps=seed_snaps,
                )
        else:
            grad_w_as = (None,) * n

        grad_x: torch.Tensor | None = None
        if need_x and grad_x_2d is not None:
            if base_dtype != lora_dtype and grad_x_2d.dtype != ctx.x_dtype:
                grad_x_2d = grad_x_2d.to(ctx.x_dtype)
            for i in range(n):
                grad_h = grad_hs[i]
                w_a = w_as[i]
                if grad_h is not None and w_a is not None:
                    grad_x_2d = philox_dropout_lora_bwd_dx_add(
                        grad_x_2d,
                        grad_h,
                        w_a,
                        dropout_p,
                        lora_dtype=lora_dtype,
                        seed_snap=seed_snaps[i],
                    )
            if grad_x_2d.dtype != ctx.x_dtype:
                grad_x_2d = grad_x_2d.to(ctx.x_dtype)
            grad_x = grad_x_2d.view(*ctx.leading_shape, -1)

        flat_grads: list[torch.Tensor | None] = [grad_x, None, None]
        for i in range(n):
            flat_grads.extend((grad_w_bases[i], grad_b_bases[i], grad_w_as[i], grad_w_bs[i], grad_b_bs[i]))
        return tuple(flat_grads)


def fused_multibranch_lora_linear(
    x: torch.Tensor,
    branches: tuple[
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None, float], ...
    ],
    dropout_p: float,
) -> tuple[torch.Tensor, ...]:
    """Fused 2-way or 3-way vanilla LoRA projections sharing ``x`` with single-read Philox4x32-7 dropout."""
    if len(branches) not in (2, 3):
        raise ValueError(f"fused_multibranch_lora_linear expects 2 or 3 branches, got {len(branches)}.")
    scalings = tuple(float(branch[5]) for branch in branches)
    flat_tensors: list[torch.Tensor | None] = []
    for base_w, base_b, lora_a_w, lora_b_w, lora_b_b, _ in branches:
        flat_tensors.extend((base_w, base_b, lora_a_w, lora_b_w, lora_b_b))
    return _FusedMultiBranchLoraLinearFunction.apply(x, float(dropout_p), scalings, *flat_tensors)


def maybe_fused_multibranch_lora(
    x: torch.Tensor,
    modules: tuple[nn.Module, ...],
) -> tuple[torch.Tensor, ...] | None:
    """Fuse 2 or 3 sibling ``PeftLoraLinear`` projections sharing ``x`` when active Philox dropout matches across all
    branches; returns ``None`` so callers fall back cleanly to individual projections when ineligible."""
    if (
        len(modules) not in (2, 3)
        or not lora_multibranch_dropout_enabled()
        or not fused_lora_dropout_enabled()
        or not torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.ndim < 2
        or x.numel() == 0
    ):
        return None
    extracted = [extract_vanilla_lora_parts_with_dropout(mod, x) for mod in modules]
    if any(part is None for part in extracted):
        return None
    parts = [part for part in extracted if part is not None]
    dropout_p = parts[0][6]
    if dropout_p <= 0.0 or any(part[6] != dropout_p for part in parts[1:]):
        return None
    base_dtype, lora_dtype = _resolved_layer_dtypes(x, parts[0][0], parts[0][2])
    for part in parts[1:]:
        if _resolved_layer_dtypes(x, part[0], part[2]) != (base_dtype, lora_dtype):
            return None
    branches = tuple((p[0], p[1], p[2], p[3], p[4], p[5]) for p in parts)
    return fused_multibranch_lora_linear(x, branches, dropout_p)


def _kv_packed_state_dict_post_hook(
    _module: nn.Module, state_dict: dict[str, Any], prefix: str, _local_metadata: dict[str, Any]
) -> None:
    """Clone sliced packed-KV base weights inside ``state_dict()`` so safetensors and checkpoints see standalone tensors."""
    key = prefix + "weight"
    tensor = state_dict.get(key)
    if isinstance(tensor, torch.Tensor) and tensor.device.type != "meta":
        expected_bytes = tensor.numel() * tensor.element_size()
        if tensor.untyped_storage().nbytes() != expected_bytes:
            state_dict[key] = tensor.clone()


setattr(_kv_packed_state_dict_post_hook, _PACKED_KV_HOOK_ATTR, True)


def _install_kv_packed_state_dict_hook(linear: nn.Linear) -> None:
    if any(getattr(hook, _PACKED_KV_HOOK_ATTR, False) for hook in linear._state_dict_hooks.values()):
        return
    linear.register_state_dict_post_hook(_kv_packed_state_dict_post_hook)


def _reconstruct_packed_kv_if_valid(
    storage_ref: weakref.ReferenceType[torch.UntypedStorage] | None,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
) -> torch.Tensor | None:
    if storage_ref is None:
        return None
    live_storage = storage_ref()
    if live_storage is None:
        return None
    if (
        w_k.ndim != 2
        or w_v.ndim != 2
        or w_k.dtype != w_v.dtype
        or w_k.device != w_v.device
        or not w_k.is_contiguous()
        or not w_v.is_contiguous()
    ):
        return None
    dk, h_k = int(w_k.shape[0]), int(w_k.shape[1])
    dv, h_v = int(w_v.shape[0]), int(w_v.shape[1])
    if h_k != h_v:
        return None
    expected_bytes = (dk + dv) * h_k * w_k.element_size()
    kv_ptr = live_storage.data_ptr()
    if (
        kv_ptr == 0
        or live_storage.nbytes() != expected_bytes
        or w_k.untyped_storage().data_ptr() != kv_ptr
        or w_v.untyped_storage().data_ptr() != kv_ptr
        or w_k.storage_offset() != 0
        or w_v.storage_offset() != dk * h_k
    ):
        return None
    return w_k.detach().as_strided((dk + dv, h_k), (h_k, 1), 0)


def _extract_frozen_proj_for_kv_pack(
    module: nn.Module,
    x: torch.Tensor | None,
) -> tuple[nn.Linear, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, float, float] | None:
    """Extract ``(base_linear, lora_a_w, lora_b_w, lora_b_b, scaling, dropout_p)`` for a frozen projection."""
    if isinstance(module, PeftLoraLinear):
        if (
            _has_module_hooks(module)
            or getattr(module, "fan_in_fan_out", False)
            or not getattr(module, "cast_input_dtype_enabled", True)
        ):
            return None
        base = module.base_layer
        if (
            type(base) is not nn.Linear
            or _has_module_hooks(base)
            or not _is_plain_tensor_param(base.weight)
            or not _is_plain_tensor_param(base.bias)
            or base.weight.requires_grad
            or (base.bias is not None and base.bias.requires_grad)
        ):
            return None
        if module.disable_adapters and module.merged:
            return None
        if module.disable_adapters or module.merged:
            return base, None, None, None, 0.0, 0.0
        if x is None:
            return base, None, None, None, 0.0, 0.0
        parts = extract_vanilla_lora_parts_with_dropout(module, x)
        if parts is None:
            return None
        _, _, lora_a_w, lora_b_w, lora_b_b, scaling, dropout_p = parts
        return base, lora_a_w, lora_b_w, lora_b_b, scaling, dropout_p
    if (
        type(module) is nn.Linear
        and not _has_module_hooks(module)
        and _is_plain_tensor_param(module.weight)
        and _is_plain_tensor_param(module.bias)
        and not module.weight.requires_grad
        and (module.bias is None or not module.bias.requires_grad)
    ):
        return module, None, None, None, 0.0, 0.0
    return None


def _pack_frozen_kv_bases(
    owner: nn.Module,
    k_proj: nn.Module,
    v_proj: nn.Module,
    k_base: nn.Linear,
    v_base: nn.Linear,
) -> torch.Tensor | None:
    w_k = k_base.weight
    w_v = v_base.weight
    if (
        w_k.device.type == "meta"
        or w_v.device.type == "meta"
        or w_k.device != w_v.device
        or w_k.dtype != w_v.dtype
        or w_k.dtype not in _PACKED_KV_DTYPES
        or w_k.ndim != 2
        or w_v.ndim != 2
        or w_k.shape[1] != w_v.shape[1]
        or w_k.numel() == 0
        or w_v.numel() == 0
        or hasattr(w_k, "_local_tensor")
        or hasattr(w_v, "_local_tensor")
        or getattr(w_k, "is_quantized", False)
        or getattr(w_v, "is_quantized", False)
        or is_offloaded_sm120_weight(w_k)
        or is_offloaded_sm120_weight(w_v)
    ):
        return None
    if is_sm120_dense_lowp_active(w_k.device):
        min_params = sm120_dense_lowp_min_params()
        plain_ok = sm120_dense_lowp_plain_linear_enabled()
        k_is_sm120 = (isinstance(k_proj, PeftLoraLinear) or plain_ok) and is_sm120_eligible_weight_shape(
            int(w_k.shape[0]), int(w_k.shape[1]), min_params=min_params
        )
        v_is_sm120 = (isinstance(v_proj, PeftLoraLinear) or plain_ok) and is_sm120_eligible_weight_shape(
            int(w_v.shape[0]), int(w_v.shape[1]), min_params=min_params
        )
        if k_is_sm120 or v_is_sm120:
            return None

    storage_ref = getattr(owner, _PACKED_KV_STORAGE_REF_ATTR, None)
    reconstructed = _reconstruct_packed_kv_if_valid(storage_ref, w_k, w_v)
    if reconstructed is not None:
        return reconstructed

    if (
        (w_k.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        or has_enclosing_coat_actcomp_scope()
        or torch._C._current_graph_task_id() != -1
    ):
        return None

    old_storage = storage_ref() if isinstance(storage_ref, weakref.ReferenceType) else None
    old_ptr = old_storage.data_ptr() if old_storage is not None else 0
    k_storage = w_k.untyped_storage()
    v_storage = w_v.untyped_storage()
    k_ptr = k_storage.data_ptr()
    v_ptr = v_storage.data_ptr()
    if k_ptr == v_ptr and not (old_ptr != 0 and k_ptr == old_ptr):
        return None
    if not (
        (old_ptr != 0 and k_ptr == old_ptr)
        or (w_k.storage_offset() == 0 and k_storage.nbytes() == w_k.numel() * w_k.element_size())
    ):
        return None
    if not (
        (old_ptr != 0 and v_ptr == old_ptr)
        or (w_v.storage_offset() == 0 and v_storage.nbytes() == w_v.numel() * w_v.element_size())
    ):
        return None

    dk = int(w_k.shape[0])
    with torch.no_grad():
        w_kv = torch.cat((w_k.detach(), w_v.detach()), dim=0).contiguous()
        k_base.weight.data = w_kv[:dk]
        v_base.weight.data = w_kv[dk:]
    _install_kv_packed_state_dict_hook(k_base)
    _install_kv_packed_state_dict_hook(v_base)
    setattr(owner, _PACKED_KV_STORAGE_REF_ATTR, weakref.ref(w_kv.untyped_storage()))
    return w_kv


def pack_frozen_kv_base_weights(
    owner: nn.Module,
    k_proj: nn.Module,
    v_proj: nn.Module,
    *,
    x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, nn.Linear, nn.Linear] | None:
    """Pack eligible frozen ``k_proj`` and ``v_proj`` base weights into one shared contiguous ``[Dk + Dv, H]`` tensor
    in place (zero net memory increase) and return ``(w_kv, k_base, v_base)``, or ``None`` if ineligible."""
    k_info = _extract_frozen_proj_for_kv_pack(k_proj, x)
    v_info = _extract_frozen_proj_for_kv_pack(v_proj, x)
    if k_info is None or v_info is None:
        return None
    k_base = k_info[0]
    v_base = v_info[0]
    w_kv = _pack_frozen_kv_bases(owner, k_proj, v_proj, k_base, v_base)
    if w_kv is None:
        return None
    return w_kv, k_base, v_base


def _add_lora_fwd_branch(
    out: torch.Tensor,
    x_2d: torch.Tensor,
    x_base: torch.Tensor,
    base_dtype: torch.dtype,
    lora_dtype: torch.dtype,
    lora_a_weight: torch.Tensor,
    lora_b_weight: torch.Tensor,
    lora_b_bias: torch.Tensor | None,
    scaling: float,
    dropout_p: float,
    *,
    grad_enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
    w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
    b_b = (
        None
        if lora_b_bias is None
        else (lora_b_bias if lora_b_bias.dtype == lora_dtype else lora_b_bias.to(lora_dtype))
    )
    x_lora = x_base if base_dtype == lora_dtype else (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype))
    if dropout_p > 0.0:
        h, seed_snap = philox_dropout_lora_a_fwd(
            x_lora, w_a, dropout_p, lora_dtype=lora_dtype, grad_enabled=grad_enabled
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
    else:
        # Match stock PEFT forward rounding order when dropout is inactive: F.linear(h, B, b_B) * scaling + base.
        h = torch.mm(x_lora, w_a.t())
        seed_snap = None
        lora_out = F.linear(h, w_b, b_b)
        if scaling != 1.0:
            lora_out = lora_out * scaling
        if base_dtype == lora_dtype:
            out.add_(lora_out)
        else:
            out = (out.to(lora_dtype) + lora_out).to(base_dtype)
    return out, h, seed_snap


def _lora_bwd_branch(
    grad_out_2d: torch.Tensor,
    g_base: torch.Tensor,
    x_2d: torch.Tensor | None,
    h: torch.Tensor | None,
    lora_a_weight: torch.Tensor | None,
    lora_b_weight: torch.Tensor | None,
    seed_snap: torch.Tensor | None,
    *,
    base_dtype: torch.dtype,
    lora_dtype: torch.dtype,
    lora_a_dtype: torch.dtype | None,
    lora_b_dtype: torch.dtype | None,
    lora_b_bias_dtype: torch.dtype | None,
    scaling: float,
    dropout_p: float,
    use_philox: bool,
    need_x: bool,
    need_w_a: bool,
    need_w_b: bool,
    need_b_b: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    assert lora_a_weight is not None and lora_b_weight is not None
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
    if need_w_b and h is not None and lora_b_dtype is not None:
        h_scaled = h if scaling == 1.0 else h * scaling
        grad_w_b = torch.mm(g_lora.t(), h_scaled)
        if grad_w_b.dtype != lora_b_dtype:
            grad_w_b = grad_w_b.to(lora_b_dtype)
    grad_b_b: torch.Tensor | None = None
    if need_b_b and lora_b_bias_dtype is not None:
        grad_b_b = g_lora.sum(dim=0)
        if scaling != 1.0:
            grad_b_b = grad_b_b * scaling
        if grad_b_b.dtype != lora_b_bias_dtype:
            grad_b_b = grad_b_b.to(lora_b_bias_dtype)
    grad_w_a: torch.Tensor | None = None
    if need_w_a and grad_h is not None and x_2d is not None and lora_a_dtype is not None:
        x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
        if use_philox:
            assert seed_snap is not None
            grad_w_a = philox_dropout_lora_bwd_da(
                grad_h,
                x_lora,
                dropout_p,
                lora_dtype=lora_dtype,
                lora_a_dtype=lora_a_dtype,
                seed_snap=seed_snap,
            )
        else:
            grad_w_a = torch.mm(grad_h.t(), x_lora)
            if grad_w_a.dtype != lora_a_dtype:
                grad_w_a = grad_w_a.to(lora_a_dtype)
    return grad_h, w_a, grad_w_a, grad_w_b, grad_b_b


def _accum_lora_bwd_dx(
    grad_x_2d: torch.Tensor,
    grad_h: torch.Tensor,
    w_a: torch.Tensor,
    *,
    base_dtype: torch.dtype,
    lora_dtype: torch.dtype,
    x_dtype: torch.dtype,
    dropout_p: float,
    use_philox: bool,
    seed_snap: torch.Tensor | None,
) -> torch.Tensor:
    if base_dtype != lora_dtype and grad_x_2d.dtype != x_dtype:
        grad_x_2d = grad_x_2d.to(x_dtype)
    if use_philox:
        assert seed_snap is not None
        return philox_dropout_lora_bwd_dx_add(
            grad_x_2d,
            grad_h,
            w_a,
            dropout_p,
            lora_dtype=lora_dtype,
            seed_snap=seed_snap,
        )
    if grad_x_2d.dtype == lora_dtype:
        grad_x_2d.addmm_(grad_h, w_a, beta=1.0, alpha=1.0)
        return grad_x_2d
    return grad_x_2d + torch.mm(grad_h, w_a).to(grad_x_2d.dtype)


class _PackedKVLinearFunction(torch.autograd.Function):
    """Combined BF16/FP16/FP32 frozen ``k_proj + v_proj`` base GEMM with independent LoRA branches and dropout seeds."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_kv: torch.Tensor,
        dk: int,
        b_k: torch.Tensor | None,
        b_v: torch.Tensor | None,
        lora_a_k: torch.Tensor | None,
        lora_b_k: torch.Tensor | None,
        lora_b_bias_k: torch.Tensor | None,
        scaling_k: float,
        dropout_p_k: float,
        lora_a_v: torch.Tensor | None,
        lora_b_v: torch.Tensor | None,
        lora_b_bias_v: torch.Tensor | None,
        scaling_v: float,
        dropout_p_v: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        leading_shape = x.shape[:-1]
        in_features = int(x.shape[-1])
        dv = int(w_kv.shape[0]) - dk
        x_2d = x.reshape(-1, in_features)

        autocast_enabled = torch.is_autocast_enabled(x.device.type)
        autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
        base_dtype = autocast_dtype if autocast_enabled else w_kv.dtype
        has_lora_k = lora_a_k is not None and lora_b_k is not None
        has_lora_v = lora_a_v is not None and lora_b_v is not None
        lora_dtype_k = (autocast_dtype if autocast_enabled else lora_a_k.dtype) if has_lora_k else base_dtype
        lora_dtype_v = (autocast_dtype if autocast_enabled else lora_a_v.dtype) if has_lora_v else base_dtype

        x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
        w_kv_base = w_kv if w_kv.dtype == base_dtype else w_kv.to(base_dtype)
        kv_base = torch.mm(x_base, w_kv_base.t())
        # Keep disjoint row-major column slices (stride (dk + dv, 1)) without copying; addmm_ and view handle ldc >= dk.
        k_out = kv_base[:, :dk]
        v_out = kv_base[:, dk:]
        del kv_base
        if b_k is not None:
            k_out.add_(b_k if b_k.dtype == base_dtype else b_k.to(base_dtype))
        if b_v is not None:
            v_out.add_(b_v if b_v.dtype == base_dtype else b_v.to(base_dtype))

        grad_enabled = bool(ctx.next_functions)
        h_k: torch.Tensor | None = None
        seed_snap_k: torch.Tensor | None = None
        if has_lora_k:
            assert lora_a_k is not None and lora_b_k is not None
            k_out, h_k, seed_snap_k = _add_lora_fwd_branch(
                k_out,
                x_2d,
                x_base,
                base_dtype,
                lora_dtype_k,
                lora_a_k,
                lora_b_k,
                lora_b_bias_k,
                scaling_k,
                dropout_p_k,
                grad_enabled=grad_enabled,
            )

        h_v: torch.Tensor | None = None
        seed_snap_v: torch.Tensor | None = None
        if has_lora_v:
            assert lora_a_v is not None and lora_b_v is not None
            v_out, h_v, seed_snap_v = _add_lora_fwd_branch(
                v_out,
                x_2d,
                x_base,
                base_dtype,
                lora_dtype_v,
                lora_a_v,
                lora_b_v,
                lora_b_bias_v,
                scaling_v,
                dropout_p_v,
                grad_enabled=grad_enabled,
            )

        need_saved_x = bool(ctx.needs_input_grad[5] or ctx.needs_input_grad[10])
        ctx.save_for_backward(
            x_2d if need_saved_x else None,
            h_k,
            lora_a_k,
            lora_b_k,
            seed_snap_k,
            h_v,
            lora_a_v,
            lora_b_v,
            seed_snap_v,
        )
        ctx.frozen_w_kv = w_kv
        ctx.dk = dk
        ctx.leading_shape = leading_shape
        ctx.base_dtype = base_dtype
        ctx.x_dtype = x.dtype
        ctx.has_lora_k = has_lora_k
        ctx.has_lora_v = has_lora_v
        ctx.lora_dtype_k = lora_dtype_k
        ctx.lora_dtype_v = lora_dtype_v
        ctx.scaling_k = scaling_k
        ctx.scaling_v = scaling_v
        ctx.dropout_p_k = dropout_p_k
        ctx.dropout_p_v = dropout_p_v
        ctx.use_philox_k = has_lora_k and dropout_p_k > 0.0
        ctx.use_philox_v = has_lora_v and dropout_p_v > 0.0
        ctx.lora_a_k_dtype = lora_a_k.dtype if lora_a_k is not None else None
        ctx.lora_b_k_dtype = lora_b_k.dtype if lora_b_k is not None else None
        ctx.lora_b_bias_k_dtype = lora_b_bias_k.dtype if lora_b_bias_k is not None else None
        ctx.lora_a_v_dtype = lora_a_v.dtype if lora_a_v is not None else None
        ctx.lora_b_v_dtype = lora_b_v.dtype if lora_b_v is not None else None
        ctx.lora_b_bias_v_dtype = lora_b_bias_v.dtype if lora_b_bias_v is not None else None
        return k_out.view(*leading_shape, dk), v_out.view(*leading_shape, dv)

    @staticmethod
    def backward(ctx, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        has_gk = grad_k is not None
        has_gv = grad_v is not None
        if not has_gk and not has_gv:
            return (None,) * 15

        x_2d, h_k, lora_a_k, lora_b_k, seed_snap_k, h_v, lora_a_v, lora_b_v, seed_snap_v = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w_ak, need_w_bk, need_b_bk = ctx.needs_input_grad[5], ctx.needs_input_grad[6], ctx.needs_input_grad[7]
        need_w_av, need_w_bv, need_b_bv = ctx.needs_input_grad[10], ctx.needs_input_grad[11], ctx.needs_input_grad[12]
        base_dtype = ctx.base_dtype

        g_k_2d = grad_k.reshape(-1, grad_k.shape[-1]) if has_gk else None
        g_v_2d = grad_v.reshape(-1, grad_v.shape[-1]) if has_gv else None
        g_k_base = None if g_k_2d is None else (g_k_2d if g_k_2d.dtype == base_dtype else g_k_2d.to(base_dtype))
        g_v_base = None if g_v_2d is None else (g_v_2d if g_v_2d.dtype == base_dtype else g_v_2d.to(base_dtype))

        grad_h_k = w_ak = grad_w_ak = grad_w_bk = grad_b_bk = None
        if ctx.has_lora_k and g_k_2d is not None and g_k_base is not None:
            grad_h_k, w_ak, grad_w_ak, grad_w_bk, grad_b_bk = _lora_bwd_branch(
                g_k_2d,
                g_k_base,
                x_2d,
                h_k,
                lora_a_k,
                lora_b_k,
                seed_snap_k,
                base_dtype=base_dtype,
                lora_dtype=ctx.lora_dtype_k,
                lora_a_dtype=ctx.lora_a_k_dtype,
                lora_b_dtype=ctx.lora_b_k_dtype,
                lora_b_bias_dtype=ctx.lora_b_bias_k_dtype,
                scaling=ctx.scaling_k,
                dropout_p=ctx.dropout_p_k,
                use_philox=ctx.use_philox_k,
                need_x=need_x,
                need_w_a=need_w_ak,
                need_w_b=need_w_bk,
                need_b_b=need_b_bk,
            )

        grad_h_v = w_av = grad_w_av = grad_w_bv = grad_b_bv = None
        if ctx.has_lora_v and g_v_2d is not None and g_v_base is not None:
            grad_h_v, w_av, grad_w_av, grad_w_bv, grad_b_bv = _lora_bwd_branch(
                g_v_2d,
                g_v_base,
                x_2d,
                h_v,
                lora_a_v,
                lora_b_v,
                seed_snap_v,
                base_dtype=base_dtype,
                lora_dtype=ctx.lora_dtype_v,
                lora_a_dtype=ctx.lora_a_v_dtype,
                lora_b_dtype=ctx.lora_b_v_dtype,
                lora_b_bias_dtype=ctx.lora_b_bias_v_dtype,
                scaling=ctx.scaling_v,
                dropout_p=ctx.dropout_p_v,
                use_philox=ctx.use_philox_v,
                need_x=need_x,
                need_w_a=need_w_av,
                need_w_b=need_w_bv,
                need_b_b=need_b_bv,
            )

        grad_x: torch.Tensor | None = None
        if need_x:
            w_kv = ctx.frozen_w_kv
            w_kv_base = w_kv if w_kv.dtype == base_dtype else w_kv.to(base_dtype)
            if g_k_base is not None and g_v_base is not None:
                g_kv = torch.cat((g_k_base, g_v_base), dim=-1)
                grad_x_2d = torch.mm(g_kv, w_kv_base)
            elif g_k_base is not None:
                grad_x_2d = torch.mm(g_k_base, w_kv_base[: ctx.dk])
            else:
                assert g_v_base is not None
                grad_x_2d = torch.mm(g_v_base, w_kv_base[ctx.dk :])

            if grad_h_k is not None and w_ak is not None:
                grad_x_2d = _accum_lora_bwd_dx(
                    grad_x_2d,
                    grad_h_k,
                    w_ak,
                    base_dtype=base_dtype,
                    lora_dtype=ctx.lora_dtype_k,
                    x_dtype=ctx.x_dtype,
                    dropout_p=ctx.dropout_p_k,
                    use_philox=ctx.use_philox_k,
                    seed_snap=seed_snap_k,
                )
            if grad_h_v is not None and w_av is not None:
                grad_x_2d = _accum_lora_bwd_dx(
                    grad_x_2d,
                    grad_h_v,
                    w_av,
                    base_dtype=base_dtype,
                    lora_dtype=ctx.lora_dtype_v,
                    x_dtype=ctx.x_dtype,
                    dropout_p=ctx.dropout_p_v,
                    use_philox=ctx.use_philox_v,
                    seed_snap=seed_snap_v,
                )
            if grad_x_2d.dtype != ctx.x_dtype:
                grad_x_2d = grad_x_2d.to(ctx.x_dtype)
            grad_x = grad_x_2d.view(*ctx.leading_shape, -1)

        return (
            grad_x,
            None,
            None,
            None,
            None,
            grad_w_ak,
            grad_w_bk,
            grad_b_bk,
            None,
            None,
            grad_w_av,
            grad_w_bv,
            grad_b_bv,
            None,
            None,
        )


def packed_kv_linear(
    owner: nn.Module,
    k_proj: nn.Module,
    v_proj: nn.Module,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run ``(k_proj(x), v_proj(x))`` through one packed frozen base GEMM with independent LoRA branches, or return
    ``None`` when the pair is ineligible so the caller falls back to separate projections."""
    if x.ndim < 2 or x.numel() == 0:
        return None
    k_info = _extract_frozen_proj_for_kv_pack(k_proj, x)
    v_info = _extract_frozen_proj_for_kv_pack(v_proj, x)
    if k_info is None or v_info is None:
        return None
    k_base, lora_a_k, lora_b_k, lora_b_bias_k, scaling_k, dropout_p_k = k_info
    v_base, lora_a_v, lora_b_v, lora_b_bias_v, scaling_v, dropout_p_v = v_info
    w_kv = _pack_frozen_kv_bases(owner, k_proj, v_proj, k_base, v_base)
    if w_kv is None or int(w_kv.shape[1]) != int(x.shape[-1]):
        return None
    return _PackedKVLinearFunction.apply(
        x,
        w_kv,
        int(k_base.weight.shape[0]),
        k_base.bias,
        v_base.bias,
        lora_a_k,
        lora_b_k,
        lora_b_bias_k,
        scaling_k,
        dropout_p_k,
        lora_a_v,
        lora_b_v,
        lora_b_bias_v,
        scaling_v,
        dropout_p_v,
    )


class GroupedProjectionSpec(NamedTuple):
    """Validated sibling projection specification for :func:`fused_grouped_lora_linear`."""

    base_weight: torch.Tensor
    base_bias: torch.Tensor | None
    lora_a_weight: torch.Tensor | None
    lora_b_weight: torch.Tensor | None
    lora_b_bias: torch.Tensor | None
    scaling: float
    dropout_p: float
    allow_sm120_base: bool


class _FusedGroupedLoraLinearFunction(torch.autograd.Function):
    """Grouped sibling projections sharing one input ``x``: preserves per-branch base/LoRA forward and exact
    ``RecomputeScope`` Philox4x32-7 seed order while saving ``x`` once, routing backward ``(dH, dW_B)`` through
    single-read wide-``dY`` fusion, and fusing all sibling ``dX_base`` + Philox LoRA ``dX`` into one kernel."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        n_branches: int,
        scalings: tuple[float, ...],
        dropout_ps: tuple[float, ...],
        allow_sm120_flags: tuple[bool, ...],
        has_lora_flags: tuple[bool, ...],
        packed_kv_pair: tuple[int, int, torch.Tensor] | None,
        *tensors: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        leading_shape = x.shape[:-1]
        in_features = int(x.shape[-1])
        x_2d = x.reshape(-1, in_features)
        autocast_enabled = torch.is_autocast_enabled(x.device.type)
        autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
        grad_active = bool(ctx.next_functions)

        active_packed_kv: tuple[int, int, torch.Tensor, int] | None = None
        packed_v_out: torch.Tensor | None = None
        if packed_kv_pair is not None:
            k_idx, v_idx, w_kv = packed_kv_pair
            if 0 <= k_idx < v_idx < n_branches:
                wk_t, bk_t = tensors[k_idx * 5], tensors[k_idx * 5 + 1]
                wv_t, bv_t = tensors[v_idx * 5], tensors[v_idx * 5 + 1]
                if (
                    wk_t is not None
                    and wv_t is not None
                    and not wk_t.requires_grad
                    and not wv_t.requires_grad
                    and (bk_t is None or not bk_t.requires_grad)
                    and (bv_t is None or not bv_t.requires_grad)
                    and not allow_sm120_flags[k_idx]
                    and not allow_sm120_flags[v_idx]
                    and wk_t.dtype == wv_t.dtype
                    and w_kv.device == x_2d.device
                    and int(w_kv.shape[0]) == int(wk_t.shape[0]) + int(wv_t.shape[0])
                    and int(w_kv.shape[1]) == in_features
                ):
                    active_packed_kv = (k_idx, v_idx, w_kv, int(wk_t.shape[0]))

        outputs: list[torch.Tensor] = []
        non_diff_outputs: list[torch.Tensor] = []
        saved_branch_tensors: list[torch.Tensor | None] = []
        frozen_base_weights: list[torch.Tensor | None] = []
        base_dtypes: list[torch.dtype] = []
        lora_dtypes: list[torch.dtype] = []
        base_is_frozen_flags: list[bool] = []
        has_base_bias_flags: list[bool] = []
        has_lora_b_bias_flags: list[bool] = []
        base_weight_dtypes: list[torch.dtype] = []
        base_bias_dtypes: list[torch.dtype | None] = []
        lora_a_dtypes: list[torch.dtype | None] = []
        lora_b_dtypes: list[torch.dtype | None] = []
        lora_b_bias_dtypes: list[torch.dtype | None] = []
        need_save_x = False

        for idx in range(n_branches):
            off = idx * 5
            base_weight = tensors[off]
            base_bias = tensors[off + 1]
            lora_a_weight = tensors[off + 2]
            lora_b_weight = tensors[off + 3]
            lora_b_bias = tensors[off + 4]
            assert base_weight is not None

            has_lora = has_lora_flags[idx]
            base_dtype = autocast_dtype if autocast_enabled else base_weight.dtype
            if has_lora:
                assert lora_a_weight is not None and lora_b_weight is not None
                lora_dtype = autocast_dtype if autocast_enabled else lora_a_weight.dtype
            else:
                lora_dtype = base_dtype

            x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
            w_base = _cast_base_weight(base_weight, base_dtype)
            b_base = (
                None
                if base_bias is None
                else (base_bias if base_bias.dtype == base_dtype else base_bias.to(base_dtype))
            )
            base_is_frozen = not base_weight.requires_grad and (base_bias is None or not base_bias.requires_grad)

            if active_packed_kv is not None and idx == active_packed_kv[0]:
                _, _, w_kv, dk = active_packed_kv
                w_kv_base = w_kv if w_kv.dtype == base_dtype else w_kv.to(base_dtype)
                kv_base = torch.mm(x_base, w_kv_base.t())
                # Keep disjoint row-major column slices (stride (dk + dv, 1)) without copying; addmm_ and view handle ldc >= dk.
                out = kv_base[:, :dk]
                packed_v_out = kv_base[:, dk:]
                del kv_base
                if b_base is not None:
                    out.add_(b_base)
            elif active_packed_kv is not None and idx == active_packed_kv[1]:
                assert packed_v_out is not None
                out = packed_v_out
                packed_v_out = None
                if b_base is not None:
                    out.add_(b_base)
            elif base_is_frozen and allow_sm120_flags[idx]:
                out = sm120_dense_linear_fwd(x_base, w_base, b_base)
            elif w_base.device != x_base.device:
                out = temporary_offloaded_linear(x_base, w_base, b_base)
            else:
                out = F.linear(x_base, w_base, b_base)

            h: torch.Tensor | None = None
            seed_snap: torch.Tensor | None = None
            if has_lora:
                assert lora_a_weight is not None and lora_b_weight is not None
                w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
                w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
                b_b = (
                    None
                    if lora_b_bias is None
                    else (lora_b_bias if lora_b_bias.dtype == lora_dtype else lora_b_bias.to(lora_dtype))
                )
                x_lora = (
                    x_base if base_dtype == lora_dtype else (x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype))
                )
                dropout_p = dropout_ps[idx]
                if dropout_p > 0.0:
                    h, seed_snap = philox_dropout_lora_a_fwd(
                        x_lora,
                        w_a,
                        dropout_p,
                        lora_dtype=lora_dtype,
                        grad_enabled=grad_active,
                    )
                else:
                    h = torch.mm(x_lora, w_a.t())
                scaling = scalings[idx]
                use_fused_addmm = dropout_p > 0.0 or allow_sm120_flags[idx]
                if use_fused_addmm:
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
                else:
                    delta = F.linear(h, w_b, b_b) * scaling
                    out = out + delta if base_dtype == lora_dtype else (out.to(lora_dtype) + delta).to(base_dtype)

            out_view = out.view(*leading_shape, int(base_weight.shape[0]))
            outputs.append(out_view)
            if not x.requires_grad and not has_lora and base_is_frozen:
                non_diff_outputs.append(out_view)

            if (has_lora and lora_a_weight is not None and lora_a_weight.requires_grad) or base_weight.requires_grad:
                need_save_x = True

            # Keep frozen base weights off ctx.saved_tensors so COAT bypass detach() preserves id(weight) for SM120.
            saved_branch_tensors.extend(
                (h, None if base_is_frozen else base_weight, lora_a_weight, lora_b_weight, seed_snap)
            )
            frozen_base_weights.append(base_weight if base_is_frozen else None)
            base_dtypes.append(base_dtype)
            lora_dtypes.append(lora_dtype)
            base_is_frozen_flags.append(base_is_frozen)
            has_base_bias_flags.append(base_bias is not None)
            has_lora_b_bias_flags.append(lora_b_bias is not None)
            base_weight_dtypes.append(base_weight.dtype)
            base_bias_dtypes.append(base_bias.dtype if base_bias is not None else None)
            lora_a_dtypes.append(lora_a_weight.dtype if lora_a_weight is not None else None)
            lora_b_dtypes.append(lora_b_weight.dtype if lora_b_weight is not None else None)
            lora_b_bias_dtypes.append(lora_b_bias.dtype if lora_b_bias is not None else None)

        ctx.save_for_backward(x_2d if need_save_x else None, *saved_branch_tensors)
        ctx.n_branches = n_branches
        ctx.scalings = scalings
        ctx.dropout_ps = dropout_ps
        ctx.allow_sm120_flags = allow_sm120_flags
        ctx.has_lora_flags = has_lora_flags
        ctx.frozen_base_weights = tuple(frozen_base_weights)
        ctx.packed_kv_pair = active_packed_kv
        ctx.leading_shape = leading_shape
        ctx.x_dtype = x.dtype
        ctx.base_dtypes = tuple(base_dtypes)
        ctx.lora_dtypes = tuple(lora_dtypes)
        ctx.base_is_frozen_flags = tuple(base_is_frozen_flags)
        ctx.has_base_bias_flags = tuple(has_base_bias_flags)
        ctx.has_lora_b_bias_flags = tuple(has_lora_b_bias_flags)
        ctx.base_weight_dtypes = tuple(base_weight_dtypes)
        ctx.base_bias_dtypes = tuple(base_bias_dtypes)
        ctx.lora_a_dtypes = tuple(lora_a_dtypes)
        ctx.lora_b_dtypes = tuple(lora_b_dtypes)
        ctx.lora_b_bias_dtypes = tuple(lora_b_bias_dtypes)
        ctx.set_materialize_grads(False)
        if non_diff_outputs:
            ctx.mark_non_differentiable(*non_diff_outputs)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        saved = ctx.saved_tensors
        x_2d = saved[0]
        n_branches: int = ctx.n_branches
        need_x = bool(ctx.needs_input_grad[0])

        param_grads: list[torch.Tensor | None] = [None] * (5 * n_branches)
        dx_bases: list[torch.Tensor] = []
        packed_g_k: torch.Tensor | None = None
        packed_g_v: torch.Tensor | None = None
        lora_dh_list: list[torch.Tensor] = []
        lora_wa_list: list[torch.Tensor] = []
        lora_ps: list[float] = []
        lora_seeds: list[torch.Tensor | None] = []
        lora_branch_dtypes: list[torch.dtype] = []

        for idx in range(n_branches):
            grad_out = grad_outs[idx]
            if grad_out is None:
                continue

            s_off = 1 + idx * 5
            h = saved[s_off]
            saved_base_w = saved[s_off + 1]
            lora_a_weight = saved[s_off + 2]
            lora_b_weight = saved[s_off + 3]
            seed_snap = saved[s_off + 4]

            g_off = 7 + idx * 5
            need_w_base = bool(ctx.needs_input_grad[g_off])
            need_b_base = bool(ctx.needs_input_grad[g_off + 1])
            need_w_a = bool(ctx.needs_input_grad[g_off + 2])
            need_w_b = bool(ctx.needs_input_grad[g_off + 3])
            need_b_b = bool(ctx.needs_input_grad[g_off + 4])

            has_lora = ctx.has_lora_flags[idx]
            base_dtype = ctx.base_dtypes[idx]
            lora_dtype = ctx.lora_dtypes[idx]
            scaling = ctx.scalings[idx]
            dropout_p = ctx.dropout_ps[idx]

            grad_out_2d = grad_out.reshape(-1, grad_out.shape[-1])
            g_base = grad_out_2d if grad_out_2d.dtype == base_dtype else grad_out_2d.to(base_dtype)

            grad_h: torch.Tensor | None = None
            grad_w_b: torch.Tensor | None = None
            grad_b_b: torch.Tensor | None = None
            if has_lora:
                assert lora_a_weight is not None and lora_b_weight is not None
                g_lora = (
                    g_base
                    if base_dtype == lora_dtype
                    else (grad_out_2d if grad_out_2d.dtype == lora_dtype else grad_out_2d.to(lora_dtype))
                )
                w_b = lora_b_weight if lora_b_weight.dtype == lora_dtype else lora_b_weight.to(lora_dtype)
                need_dh = need_x or need_w_a
                if need_dh or need_w_b:
                    lora_b_dtype = ctx.lora_b_dtypes[idx]
                    assert lora_b_dtype is not None
                    grad_h, grad_w_b = fused_lora_bwd_dy_dh_db(
                        g_lora,
                        h,
                        w_b,
                        scaling,
                        lora_dtype=lora_dtype,
                        lora_b_dtype=lora_b_dtype,
                        compute_dh=need_dh,
                        compute_db=need_w_b,
                    )
                if ctx.has_lora_b_bias_flags[idx] and need_b_b:
                    grad_b_b = g_lora.sum(dim=0)
                    if scaling != 1.0:
                        grad_b_b = grad_b_b * scaling
                    b_b_dtype = ctx.lora_b_bias_dtypes[idx]
                    if b_b_dtype is not None and grad_b_b.dtype != b_b_dtype:
                        grad_b_b = grad_b_b.to(b_b_dtype)

            if need_x:
                if ctx.packed_kv_pair is not None and idx == ctx.packed_kv_pair[0]:
                    packed_g_k = g_base
                elif ctx.packed_kv_pair is not None and idx == ctx.packed_kv_pair[1]:
                    packed_g_v = g_base
                else:
                    raw_base = (
                        ctx.frozen_base_weights[idx] if ctx.frozen_base_weights[idx] is not None else saved_base_w
                    )
                    assert raw_base is not None
                    w_base = _cast_base_weight(raw_base, base_dtype)
                    if ctx.base_is_frozen_flags[idx] and ctx.allow_sm120_flags[idx]:
                        amax_bits = (
                            find_verified_nvfp4_amax_bits(grad_out, expected_dtype=base_dtype)
                            if grad_out_2d.dtype == base_dtype
                            else None
                        )
                        dx_base = (
                            sm120_dense_linear_bwd_dx(g_base, w_base, amax_bits=amax_bits)
                            if amax_bits is not None
                            else sm120_dense_linear_bwd_dx(g_base, w_base)
                        )
                    elif w_base.device != g_base.device:
                        w_tmp = w_base.detach().to(device=g_base.device, dtype=g_base.dtype, non_blocking=False)
                        dx_base = torch.mm(g_base, w_tmp)
                        del w_tmp
                    else:
                        dx_base = torch.mm(g_base, w_base)
                    if dx_base.dtype != ctx.x_dtype:
                        dx_base = dx_base.to(ctx.x_dtype)
                    dx_bases.append(dx_base)

            grad_w_a: torch.Tensor | None = None
            if has_lora and need_w_a and grad_h is not None:
                assert x_2d is not None
                lora_a_dtype = ctx.lora_a_dtypes[idx]
                assert lora_a_dtype is not None
                x_lora = x_2d if x_2d.dtype == lora_dtype else x_2d.to(lora_dtype)
                if dropout_p > 0.0:
                    assert seed_snap is not None
                    grad_w_a = philox_dropout_lora_bwd_da(
                        grad_h,
                        x_lora,
                        dropout_p,
                        lora_dtype=lora_dtype,
                        lora_a_dtype=lora_a_dtype,
                        seed_snap=seed_snap,
                    )
                else:
                    grad_w_a = torch.mm(grad_h.t(), x_lora)
                    if grad_w_a.dtype != lora_a_dtype:
                        grad_w_a = grad_w_a.to(lora_a_dtype)

            if has_lora and need_x and grad_h is not None:
                assert lora_a_weight is not None
                w_a = lora_a_weight if lora_a_weight.dtype == lora_dtype else lora_a_weight.to(lora_dtype)
                lora_dh_list.append(grad_h)
                lora_wa_list.append(w_a)
                lora_ps.append(dropout_p)
                lora_seeds.append(seed_snap if dropout_p > 0.0 else None)
                lora_branch_dtypes.append(lora_dtype)

            grad_w_base: torch.Tensor | None = None
            if need_w_base:
                assert x_2d is not None
                x_base = x_2d if x_2d.dtype == base_dtype else x_2d.to(base_dtype)
                grad_w_base = torch.mm(g_base.t(), x_base)
                if grad_w_base.dtype != ctx.base_weight_dtypes[idx]:
                    grad_w_base = grad_w_base.to(ctx.base_weight_dtypes[idx])

            grad_b_base: torch.Tensor | None = None
            if ctx.has_base_bias_flags[idx] and need_b_base:
                grad_b_base = g_base.sum(dim=0)
                b_dtype = ctx.base_bias_dtypes[idx]
                if b_dtype is not None and grad_b_base.dtype != b_dtype:
                    grad_b_base = grad_b_base.to(b_dtype)

            p_off = idx * 5
            param_grads[p_off] = grad_w_base
            param_grads[p_off + 1] = grad_b_base
            param_grads[p_off + 2] = grad_w_a
            param_grads[p_off + 3] = grad_w_b
            param_grads[p_off + 4] = grad_b_b

        if need_x and ctx.packed_kv_pair is not None and (packed_g_k is not None or packed_g_v is not None):
            k_idx, _v_idx, w_kv, dk = ctx.packed_kv_pair
            kv_base_dtype = ctx.base_dtypes[k_idx]
            w_kv_base = w_kv if w_kv.dtype == kv_base_dtype else w_kv.to(kv_base_dtype)
            if packed_g_k is not None and packed_g_v is not None:
                dx_kv = torch.mm(torch.cat((packed_g_k, packed_g_v), dim=-1), w_kv_base)
            elif packed_g_k is not None:
                dx_kv = torch.mm(packed_g_k, w_kv_base[:dk])
            else:
                assert packed_g_v is not None
                dx_kv = torch.mm(packed_g_v, w_kv_base[dk:])
            if dx_kv.dtype != ctx.x_dtype:
                dx_kv = dx_kv.to(ctx.x_dtype)
            dx_bases.append(dx_kv)

        grad_x: torch.Tensor | None = None
        if need_x and dx_bases:
            if not lora_dh_list:
                grad_x_2d = grouped_philox_lora_bwd_dx_fanin(dx_bases, (), (), (), (), lora_dtype=dx_bases[0].dtype)
            elif len(set(lora_branch_dtypes)) == 1:
                grad_x_2d = grouped_philox_lora_bwd_dx_fanin(
                    dx_bases,
                    lora_dh_list,
                    lora_wa_list,
                    lora_ps,
                    lora_seeds,
                    lora_dtype=lora_branch_dtypes[0],
                )
            else:
                grad_x_2d = grouped_philox_lora_bwd_dx_fanin(dx_bases, (), (), (), (), lora_dtype=dx_bases[0].dtype)
                for b_idx in range(len(lora_dh_list)):
                    if lora_ps[b_idx] > 0.0:
                        snap = lora_seeds[b_idx]
                        assert snap is not None
                        grad_x_2d = philox_dropout_lora_bwd_dx_add(
                            grad_x_2d,
                            lora_dh_list[b_idx],
                            lora_wa_list[b_idx],
                            lora_ps[b_idx],
                            lora_dtype=lora_branch_dtypes[b_idx],
                            seed_snap=snap,
                        )
                    elif grad_x_2d.dtype == lora_branch_dtypes[b_idx]:
                        grad_x_2d.addmm_(lora_dh_list[b_idx], lora_wa_list[b_idx], beta=1.0, alpha=1.0)
                    else:
                        grad_x_2d = grad_x_2d + torch.mm(lora_dh_list[b_idx], lora_wa_list[b_idx]).to(grad_x_2d.dtype)
            if grad_x_2d.dtype != ctx.x_dtype:
                grad_x_2d = grad_x_2d.to(ctx.x_dtype)
            grad_x = grad_x_2d.view(*ctx.leading_shape, -1)

        return grad_x, None, None, None, None, None, None, *param_grads


def resolve_packed_kv_for_grouped(
    owner: nn.Module,
    k_proj: nn.Module,
    v_proj: nn.Module,
    x: torch.Tensor,
) -> torch.Tensor | None:
    """Return the shared packed ``[Dk + Dv, H]`` frozen KV base weight for grouped attention projections, or ``None``."""
    if not muse_pack_kv_base_enabled() or x.ndim < 2 or x.numel() == 0:
        return None
    k_info = _extract_frozen_proj_for_kv_pack(k_proj, x)
    v_info = _extract_frozen_proj_for_kv_pack(v_proj, x)
    if k_info is None or v_info is None:
        return None
    w_kv = _pack_frozen_kv_bases(owner, k_proj, v_proj, k_info[0], v_info[0])
    if w_kv is None or int(w_kv.shape[1]) != int(x.shape[-1]):
        return None
    return w_kv


def fused_grouped_lora_linear(
    x: torch.Tensor,
    specs: tuple[GroupedProjectionSpec, ...] | list[GroupedProjectionSpec],
    *,
    packed_kv_pair: tuple[int, int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run 2..4 sibling projections sharing ``x`` through one autograd boundary with single-read ``dH + dB`` and
    fused backward Philox ``dX`` + base fan-in accumulation."""
    n_branches = len(specs)
    scalings = tuple(spec.scaling for spec in specs)
    dropout_ps = tuple(spec.dropout_p for spec in specs)
    allow_sm120_flags = tuple(spec.allow_sm120_base for spec in specs)
    has_lora_flags = tuple(spec.lora_a_weight is not None and spec.lora_b_weight is not None for spec in specs)
    flat_tensors: list[torch.Tensor | None] = []
    for spec in specs:
        flat_tensors.extend(
            (spec.base_weight, spec.base_bias, spec.lora_a_weight, spec.lora_b_weight, spec.lora_b_bias)
        )
    return _FusedGroupedLoraLinearFunction.apply(
        x, n_branches, scalings, dropout_ps, allow_sm120_flags, has_lora_flags, packed_kv_pair, *flat_tensors
    )


def is_fused_lora_patched() -> bool:
    """Whether Halo's fused PEFT ``Linear.forward`` patch has been installed."""
    return bool(getattr(PeftLoraLinear.forward, "_halo_fused_lora_forward", False))


def extract_grouped_projection_specs(
    modules: tuple[nn.Module, ...],
    x: torch.Tensor,
) -> tuple[GroupedProjectionSpec, ...] | None:
    """Extract validated :class:`GroupedProjectionSpec` tuples for 2..4 sibling projections sharing ``x`` (each an
    eligible vanilla ``PeftLoraLinear`` or plain hook-free ``nn.Linear``, with at least one LoRA branch), else
    ``None``."""
    if not muse_grouped_philox_fanin_enabled() or not (2 <= len(modules) <= 4) or x.ndim < 2 or x.numel() == 0:
        return None
    sm120_active = is_sm120_dense_lowp_active(x.device)
    min_params = sm120_dense_lowp_min_params()
    plain_sm120_ok = sm120_dense_lowp_plain_linear_enabled()
    specs: list[GroupedProjectionSpec] = []
    lora_count = 0
    for mod in modules:
        if isinstance(mod, PeftLoraLinear):
            parts = extract_vanilla_lora_parts_with_dropout(mod, x)
            if parts is None:
                return None
            base_w, base_b, lora_a_w, lora_b_w, lora_b_b, scaling, dropout_p = parts
            allow_sm120 = sm120_active and base_w.numel() >= min_params
            specs.append(
                GroupedProjectionSpec(base_w, base_b, lora_a_w, lora_b_w, lora_b_b, scaling, dropout_p, allow_sm120)
            )
            lora_count += 1
        elif (
            type(mod) is nn.Linear
            and not _has_module_hooks(mod)
            and _is_plain_tensor_param(mod.weight)
            and _is_plain_tensor_param(mod.bias)
            and not getattr(mod.weight, "is_quantized", False)
        ):
            allow_sm120 = is_sm120_plain_linear_wrapped(mod) and plain_sm120_ok
            specs.append(GroupedProjectionSpec(mod.weight, mod.bias, None, None, None, 1.0, 0.0, allow_sm120))
        else:
            return None
    if lora_count == 0:
        return None
    return tuple(specs)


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


def _is_muse_glimmer_model(model: nn.Module) -> bool:
    """Whether ``model`` (or its PEFT/wrapper base) is a Muse Glimmer model from config ``model_type``."""
    candidate: object | None = model
    seen: set[int] = set()
    while candidate is not None and id(candidate) not in seen:
        seen.add(id(candidate))
        cfg = getattr(candidate, "config", None)
        if cfg is not None:
            text_cfg = cfg.get_text_config() if callable(getattr(cfg, "get_text_config", None)) else None
            for level in (cfg, text_cfg):
                mt = getattr(level, "model_type", None)
                if isinstance(mt, str) and mt.startswith("muse_glimmer"):
                    return True
        next_candidate = None
        for attr in ("module", "base_model", "model"):
            child = getattr(candidate, attr, None)
            if isinstance(child, nn.Module) and id(child) not in seen:
                next_candidate = child
                break
        candidate = next_candidate
    return False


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
    is_muse = _is_muse_glimmer_model(model)
    muse_text_decoder_ids: set[int] | None = None
    if is_muse:
        resolved_layers = _resolve_text_decoder_layers(model)
        if resolved_layers is not None:
            muse_text_decoder_ids = {id(child) for child in resolved_layers[1].modules()}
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
        if is_muse and muse_text_decoder_ids is not None and id(module) in muse_text_decoder_ids:
            register_sm120_w6a8_fwd_weight(base.weight)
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
    is_muse = _is_muse_glimmer_model(model)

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
                if is_muse:
                    register_sm120_w6a8_fwd_weight(child.weight)
                discovered.append((mod_name, child_name, child))
                continue
            _walk(child, mod_name)

    _walk(layer_list, layers_prefix)
    return discovered


def _install_plain_linear_for_weight(plain_by_weight_id: dict[int, nn.Linear], weight_id: int) -> None:
    linear = plain_by_weight_id.get(weight_id)
    if linear is not None:
        install_sm120_plain_linear_forward(linear)


def _muse_lora_module_meta(
    mod: nn.Module | None,
) -> tuple[torch.device, torch.dtype, torch.dtype, int, int, int, bool] | None:
    if mod is None:
        return None
    active = getattr(mod, "active_adapters", None)
    lora_a_map = getattr(mod, "lora_A", None)
    lora_b_map = getattr(mod, "lora_B", None)
    if not active or not isinstance(lora_a_map, nn.ModuleDict) or not isinstance(lora_b_map, nn.ModuleDict):
        return None
    adapter = active[0]
    if adapter not in lora_a_map or adapter not in lora_b_map:
        return None
    w_a = getattr(lora_a_map[adapter], "weight", None)
    w_b = getattr(lora_b_map[adapter], "weight", None)
    if not isinstance(w_a, torch.Tensor) or not isinstance(w_b, torch.Tensor) or not w_a.is_cuda:
        return None
    base = getattr(mod, "base_layer", None)
    base_w = getattr(base, "weight", None)
    base_dtype = base_w.dtype if isinstance(base_w, torch.Tensor) else w_a.dtype
    drop_map = getattr(mod, "lora_dropout", None)
    drop_mod = drop_map[adapter] if isinstance(drop_map, nn.ModuleDict) and adapter in drop_map else None
    has_drop = float(getattr(drop_mod, "p", 0.0) or 0.0) > 0.0
    return w_a.device, base_dtype, w_b.dtype, int(w_a.shape[0]), int(w_b.shape[0]), int(w_a.shape[1]), has_drop


def warm_muse_lora_bwd_model(model: nn.Module) -> None:
    """Precompile Muse LoRAFusion backward kernels for every live CUDA adapter layout on a patched Muse model."""
    if not torch.cuda.is_available():
        return
    muse_attns: list[nn.Module] = []
    muse_mlps: list[nn.Module] = []
    for mod in model.modules():
        if not getattr(mod, _MUSE_POINTWISE_PATCHED_ATTR, False):
            continue
        name = type(mod).__name__
        if name == "MuseGlimmerTextAttention":
            muse_attns.append(mod)
        elif name == "MuseGlimmerTextMLP":
            muse_mlps.append(mod)
    if not muse_attns and not muse_mlps:
        return

    cfg_dtype = getattr(getattr(model, "config", None), "dtype", None)
    per_bucket: dict[
        tuple[torch.device, torch.dtype, torch.dtype],
        tuple[set[int], set[int], set[int], set[tuple[int, int, bool]]],
    ] = {}

    def _bucket(device: torch.device, compute_dtype: torch.dtype, weight_dtype: torch.dtype):
        key = (device, compute_dtype, weight_dtype)
        entry = per_bucket.get(key)
        if entry is None:
            entry = (set(), set(), set(), set())
            per_bucket[key] = entry
        return entry

    def _record_meta(meta: tuple[torch.device, torch.dtype, torch.dtype, int, int, int, bool]):
        dev, base_dtype, w_dtype, rank, n_out, k_in, _ = meta
        compute_dtype = cfg_dtype if cfg_dtype in _MUSE_SUPPORTED_WARMUP_DTYPES else base_dtype
        ranks, out_widths, in_feats, _ = _bucket(dev, compute_dtype, w_dtype)
        ranks.add(rank)
        out_widths.add(n_out)
        in_feats.add(k_in)
        return compute_dtype

    for attn in muse_attns:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
            meta = _muse_lora_module_meta(getattr(attn, proj_name, None))
            if meta is not None:
                _record_meta(meta)
        metas = [_muse_lora_module_meta(getattr(attn, n, None)) for n in ("q_proj", "k_proj", "v_proj", "gate_proj")]
        present = [m for m in metas if m is not None]
        if present:
            compute_dtype = _record_meta(present[0])
            _, _, _, layouts = _bucket(present[0][0], compute_dtype, present[0][2])
            use_drop = any(m[6] for m in present)
            layouts.add((4, len(present), use_drop))
            if muse_pack_kv_base_enabled():
                layouts.add((3, len(present), use_drop))
            if metas[3] is None:
                layouts.add((3, len(present), use_drop))
                if muse_pack_kv_base_enabled():
                    layouts.add((2, len(present), use_drop))

    for mlp in muse_mlps:
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            meta = _muse_lora_module_meta(getattr(mlp, proj_name, None))
            if meta is not None:
                _record_meta(meta)
        metas = [_muse_lora_module_meta(getattr(mlp, n, None)) for n in ("gate_proj", "up_proj")]
        present = [m for m in metas if m is not None]
        if present:
            compute_dtype = _record_meta(present[0])
            _, _, _, layouts = _bucket(present[0][0], compute_dtype, present[0][2])
            layouts.add((2, len(present), any(m[6] for m in present)))

    for (device, compute_dtype, weight_dtype), (ranks, out_widths, in_feats, layouts) in sorted(
        per_bucket.items(), key=str
    ):
        warm_muse_lora_bwd_kernels(
            device,
            lora_dtype=compute_dtype,
            weight_dtype=weight_dtype,
            ranks=sorted(ranks),
            out_widths=sorted(out_widths),
            in_features_set=sorted(in_feats),
            grouped_layouts=sorted(layouts),
        )


def pack_model_frozen_kv_base_weights(model: nn.Module) -> int:
    """Pack eligible frozen ``k_proj + v_proj`` base weights across every ``MuseGlimmerTextAttention`` in ``model``."""
    if not muse_pack_kv_base_enabled() or has_enclosing_coat_actcomp_scope():
        return 0
    packed_count = 0
    for module in model.modules():
        if type(module).__name__ != "MuseGlimmerTextAttention":
            continue
        k_proj = getattr(module, "k_proj", None)
        v_proj = getattr(module, "v_proj", None)
        if (
            isinstance(k_proj, nn.Module)
            and isinstance(v_proj, nn.Module)
            and pack_frozen_kv_base_weights(module, k_proj, v_proj) is not None
        ):
            packed_count += 1
    return packed_count


def warm_sm120_dense_lora_model(model: nn.Module) -> tuple[int, int]:
    """Stream layer-by-layer SM120 MXFP8/NVFP4 pre-quantization of all eligible frozen dense LoRA base weights and
    unadapted frozen text-decoder ``nn.Linear`` projections on ``model``, immediately offload exclusive BF16 base
    storages to CPU backups, wrap eligible plain linears via bound-weight-ID callbacks, pack eligible frozen KV base
    weights, and precompile Triton+CuTeDSL kernels. Returns ``(cached_projection_count, total_cached_bytes)``."""
    warm_muse_lora_bwd_model(model)
    lora_discovered = discover_sm120_dense_lora_modules(model)
    lora_weight_ids = {id(base.weight) for _, _, base in lora_discovered}
    plain_discovered = discover_sm120_dense_plain_linear_modules(model, exclude_weight_ids=lora_weight_ids)
    discovered = [*lora_discovered, *plain_discovered]
    if not discovered:
        pack_model_frozen_kv_base_weights(model)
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

    result = warm_sm120_dense_lowp_weights(
        safe_to_warm,
        offload_members=offload_members,
        storage_refcounts=storage_refcounts,
        on_offloaded=plain_callbacks or None,
        on_cached=plain_callbacks or None,
    )
    pack_model_frozen_kv_base_weights(model)
    return result
