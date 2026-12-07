"""Muse Glimmer's load-time pointwise patches. The stock attention forward stays intact for caches, compilation and
unsupported calls; training rows fuse normalization, rotary, the output gate and SwiGLU without changing projections."""

from __future__ import annotations

import functools
from types import MethodType

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import muse_glimmer_pointwise_enabled, sm120_dense_lowp_plain_linear_enabled
from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.fused_lora import (
    _has_module_hooks,
    _is_plain_tensor_param,
    extract_vanilla_lora_parts_with_dropout,
    is_sm120_plain_linear_wrapped,
)
from halo.kernels.lora_dropout import warm_lora_dropout_kernels
from halo.kernels.muse_glimmer import (
    _launch_swiglu_backward_recompute,
    centered_rms_norm,
    fused_swiglu_down_proj,
    qk_norm_rope,
    sigmoid_gate,
    swiglu,
)
from halo.models.introspection.config_access import model_type_matches
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_PATCHED_ATTR = "_halo_muse_glimmer_pointwise"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_ATTENTION_PARAMETERS = ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs")


def _uses_kernels(x: torch.Tensor) -> bool:
    return muse_glimmer_pointwise_enabled() and x.numel() > 0 and x.dtype in _SUPPORTED_DTYPES


def _build_centered_norm_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        if not _uses_kernels(x):
            return original(x)
        return centered_rms_norm(x, self.weight, self.eps)

    return forward


def _is_plain_linear(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and not _has_module_hooks(module)
        and _is_plain_tensor_param(module.weight)
        and _is_plain_tensor_param(module.bias)
    )


def _build_mlp_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        if not _uses_kernels(x) or not is_silu_activation(self.act_fn):
            return original(x)
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if not torch.compiler.is_compiling() and self.training and torch.is_grad_enabled():
            down = self.down_proj
            lora_parts = extract_vanilla_lora_parts_with_dropout(down, gate)
            if lora_parts is not None:
                return fused_swiglu_down_proj(gate, up, *lora_parts)
            if _is_plain_linear(down):
                allow_sm120 = is_sm120_plain_linear_wrapped(down) and sm120_dense_lowp_plain_linear_enabled()
                return fused_swiglu_down_proj(gate, up, down.weight, down.bias, allow_sm120_base=allow_sm120)
        return self.down_proj(swiglu(gate, up))

    return forward


def _build_attention_forward(original):
    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
        cache=None,
        **kwargs,
    ):
        if (
            not _uses_kernels(hidden_states)
            or cache is not None
            or kwargs.get("output_attentions", False)
            or torch.compiler.is_compiling()
        ):
            return original(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings if position_embeddings is not None else (None, None)
        query, key = qk_norm_rope(query, key, cos, sin, self.qk_scale_factor, self.qk_norm.eps)

        attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )
        attention_output, attention_weights = attention_interface(
            self,
            query,
            key,
            value,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attention_output = attention_output.reshape(*input_shape, -1).contiguous()
        attention_output = sigmoid_gate(attention_output, self.gate_proj(hidden_states))
        return self.o_proj(attention_output), attention_weights

    return forward


def _patch_instance(module: nn.Module, builder) -> None:
    if getattr(module, _PATCHED_ATTR, False):
        return
    original = module.forward
    replacement = builder(original)
    module.forward = MethodType(replacement, module)
    setattr(module, _PATCHED_ATTR, True)


def apply_muse_glimmer_pointwise(model: nn.Module) -> None:
    """Patch a built composite or text model, including one already wrapped by PEFT. Idempotent."""
    if not model_type_matches(getattr(model, "config", None), "muse_glimmer"):
        return
    verify_upstream_parameters(
        modeling_muse_glimmer.MuseGlimmerTextAttention.forward,
        _ATTENTION_PARAMETERS,
        "apply_muse_glimmer_pointwise",
    )
    for module in model.modules():
        name = type(module).__name__
        if name == "MuseGlimmerTextCenteredRMSNorm":
            _patch_instance(module, _build_centered_norm_forward)
        elif name == "MuseGlimmerTextMLP":
            _patch_instance(module, _build_mlp_forward)
        elif name == "MuseGlimmerTextAttention":
            _patch_instance(module, _build_attention_forward)
    register_kernel_warmup(warm_muse_glimmer_pointwise)


def _cuda_layouts(model: nn.Module, name: str) -> list[nn.Module]:
    return [
        module
        for module in model.modules()
        if type(module).__name__ == name
        and getattr(module, _PATCHED_ATTR, False)
        and any(parameter.is_cuda for parameter in module.parameters())
        and all(parameter.dtype.is_floating_point for parameter in module.parameters())
    ]


def _compute_dtype(model: nn.Module) -> torch.dtype:
    """The run's autocast compute dtype, which FP32 parameter masters do not change."""
    dtype = getattr(model.config, "dtype", None)
    return dtype if dtype in _SUPPORTED_DTYPES else torch.float32


def _warm_centered_norms(model: nn.Module) -> None:
    compute_dtype = _compute_dtype(model)
    layouts = {
        (module.weight.device, module.weight.dtype, module.weight.numel(), module.weight.requires_grad, module.eps)
        for module in _cuda_layouts(model, "MuseGlimmerTextCenteredRMSNorm")
    }
    for device, weight_dtype, width, trainable, eps in sorted(layouts, key=str):
        x = torch.randn(2, width, device=device, dtype=compute_dtype, requires_grad=True)
        weight = torch.zeros(width, device=device, dtype=weight_dtype, requires_grad=trainable)
        centered_rms_norm(x, weight, eps).sum().backward()


def _warm_attention(model: nn.Module) -> None:
    compute_dtype = _compute_dtype(model)
    layouts = {
        (module.q_proj.weight.device, module.head_dim, module.qk_scale_factor, module.qk_norm.eps, has_rope)
        for module in _cuda_layouts(model, "MuseGlimmerTextAttention")
        for has_rope in (False, True)
    }
    for device, head_dim, scale, eps, has_rope in sorted(layouts, key=str):
        query = torch.randn(1, 2, 3, head_dim, device=device, dtype=compute_dtype, requires_grad=True)
        key = torch.randn(1, 1, 3, head_dim, device=device, dtype=compute_dtype, requires_grad=True)
        cos = sin = None
        if has_rope:
            cos = torch.randn(1, 3, head_dim, device=device, dtype=compute_dtype)
            sin = torch.randn(1, 3, head_dim, device=device, dtype=compute_dtype)
        query_out, key_out = qk_norm_rope(query, key, cos, sin, scale, eps)
        (query_out.sum() + key_out.sum()).backward()

        attention = torch.randn(2, head_dim, device=device, dtype=compute_dtype, requires_grad=True)
        gate = torch.randn(2, head_dim, device=device, dtype=compute_dtype, requires_grad=True)
        sigmoid_gate(attention, gate).sum().backward()


def _warm_mlp(model: nn.Module) -> None:
    compute_dtype = _compute_dtype(model)
    layouts = {
        module.gate_proj.weight.device
        for module in _cuda_layouts(model, "MuseGlimmerTextMLP")
        if is_silu_activation(module.act_fn)
    }
    for device in sorted(layouts, key=str):
        gate = torch.randn(2, 128, device=device, dtype=compute_dtype, requires_grad=True)
        up = torch.randn(2, 128, device=device, dtype=compute_dtype, requires_grad=True)
        swiglu(gate, up).sum().backward()
        with torch.no_grad():
            grad = torch.ones_like(gate)
            for need_act in (False, True):
                _launch_swiglu_backward_recompute(grad, gate.detach(), up.detach(), need_act=need_act)
        warm_lora_dropout_kernels(device, dtype=compute_dtype)


def warm_muse_glimmer_pointwise(model: nn.Module) -> None:
    """Compile every enabled kernel layout and its backward before the first training step. Rank-local."""
    if not muse_glimmer_pointwise_enabled() or not torch.cuda.is_available():
        return
    _warm_centered_norms(model)
    _warm_attention(model)
    _warm_mlp(model)
