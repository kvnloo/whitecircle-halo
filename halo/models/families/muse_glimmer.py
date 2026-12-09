"""Muse Glimmer's load-time pointwise patches. The stock attention forward stays intact for caches, compilation and
unsupported calls; training rows fuse normalization, rotary, the output gate and SwiGLU without changing projections."""

from __future__ import annotations

import contextlib
import functools
from types import MethodType

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import (
    coat_lazy_norm_enabled,
    fused_lora_dropout_enabled,
    lora_multibranch_dropout_enabled,
    muse_bwd_residual_add_norm_enabled,
    muse_direct_coat_enabled,
    muse_glimmer_pointwise_enabled,
    muse_grouped_philox_fanin_enabled,
    muse_pack_kv_base_enabled,
    muse_residual_add_norm_enabled,
    muse_sigmoid_gate_fuse_oproj_enabled,
    sm120_bwd_amax_fusion_enabled,
    sm120_dense_lowp_min_params,
    sm120_dense_lowp_mode,
    sm120_dense_lowp_plain_linear_enabled,
    sm120_norm_quant_fusion_enabled,
)
from halo.kernels.coat_actcomp import (
    COAT_DEFAULT_GROUP_SIZE,
    COAT_FALLBACK_GROUP_SIZE,
    coat_actcomp_context,
    warm_coat_actcomp_kernels,
)
from halo.kernels.fused_glu import is_silu_activation
from halo.kernels.fused_lora import (
    _has_module_hooks,
    _is_plain_tensor_param,
    extract_grouped_projection_specs,
    extract_vanilla_lora_parts_with_dropout,
    fused_grouped_lora_linear,
    is_fused_lora_patched,
    is_sm120_plain_linear_wrapped,
    maybe_fused_multibranch_lora,
    muse_lorafusion_bwd_scope,
    pack_frozen_kv_base_weights,
    packed_kv_linear,
    resolve_packed_kv_for_grouped,
    warm_muse_lora_bwd_model,
)
from halo.kernels.lora_dropout import warm_lora_dropout_kernels
from halo.kernels.muse_glimmer import (
    _launch_sigmoid_gate_pack_gate_only_coat_fp8,
    _launch_swiglu_backward_recompute,
    _launch_swiglu_backward_recompute_amax,
    _launch_swiglu_backward_recompute_coat_fp8,
    _launch_swiglu_backward_recompute_coat_fp8_amax,
    _launch_swiglu_forward_coat_fp8,
    _launch_swiglu_pack_coat_fp8,
    centered_rms_norm,
    centered_rms_norm_with_residual,
    fused_sigmoid_gate_o_proj,
    fused_swiglu_down_proj,
    qk_norm_rope,
    sigmoid_gate,
    swiglu,
    warm_muse_mlp_midpass_kernels,
    warm_muse_sigmoid_gate_oproj_kernels,
)
from halo.kernels.sm120_dense_lowp import (
    clear_prequantized_mxfp8,
    get_sm120_weight_proj_names,
    is_sm120_dense_lowp_active,
    is_sm120_eligible_weight_shape,
    resolve_sm120_activation_format,
    resolve_sm120_dense_formats,
    share_mxfp8_input,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_PATCHED_ATTR = "_halo_muse_glimmer_pointwise"
_DECODER_CLASS_PATCHED_ATTR = "_halo_muse_glimmer_decoder_patched"
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_ATTENTION_PARAMETERS = ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs")
_DECODER_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "position_embeddings",
    "attention_mask",
    "position_ids",
    "cache",
    "kwargs",
)


def _uses_kernels(x: torch.Tensor) -> bool:
    return muse_glimmer_pointwise_enabled() and x.numel() > 0 and x.dtype in _SUPPORTED_DTYPES


def _frozen_linear_weight(module: nn.Module | None) -> tuple[torch.Tensor, bool] | None:
    """Return ``(weight, is_tuner_wrapped)`` for a frozen 2-D linear projection, else ``None``."""
    if module is None:
        return None
    is_wrapped = hasattr(module, "base_layer")
    base = getattr(module, "base_layer", module)
    weight = getattr(base, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.requires_grad:
        return None
    bias = getattr(base, "bias", None)
    if isinstance(bias, torch.Tensor) and bias.requires_grad:
        return None
    return weight, is_wrapped


def _should_emit_mxfp8_norm(
    x: torch.Tensor,
    parent: nn.Module | None,
    proj_attrs: tuple[str, ...],
) -> bool:
    if (
        parent is None
        or not sm120_norm_quant_fusion_enabled()
        or torch.is_inference_mode_enabled()
        or x.is_inference()
        or torch.compiler.is_compiling()
        or x.dtype != torch.bfloat16
        or x.ndim < 2
        or int(x.shape[-1]) % 128 != 0
        or not is_sm120_dense_lowp_active(x.device)
        or sm120_dense_lowp_mode() not in ("hybrid", "mxfp8")
    ):
        return False
    plain_ok = sm120_dense_lowp_plain_linear_enabled()
    for attr in proj_attrs:
        resolved = _frozen_linear_weight(getattr(parent, attr, None))
        if resolved is None:
            continue
        weight, is_wrapped = resolved
        if not is_wrapped and not plain_ok:
            continue
        formats = resolve_sm120_dense_formats(
            proj_names=get_sm120_weight_proj_names(weight) or (attr,),
            weight=weight,
        )
        if (
            formats is not None
            and resolve_sm120_activation_format(formats[0]) == "mxfp8"
            and is_sm120_eligible_weight_shape(
                weight.shape[0], weight.shape[1], fwd_fmt=formats[0], bwd_fmt=formats[1]
            )
        ):
            return True
    return False


def _should_emit_bwd_nvfp4_amax(
    x: torch.Tensor,
    parent: nn.Module | None,
    proj_attrs: tuple[str, ...],
) -> bool:
    if (
        parent is None
        or not sm120_bwd_amax_fusion_enabled()
        or torch.compiler.is_compiling()
        or not torch.is_grad_enabled()
        or x.dtype != torch.bfloat16
        or x.ndim < 2
        or x.numel() == 0
        or not is_sm120_dense_lowp_active(x.device)
        or sm120_dense_lowp_mode() not in ("hybrid", "nvfp4")
    ):
        return False
    plain_ok = sm120_dense_lowp_plain_linear_enabled()
    for attr in proj_attrs:
        resolved = _frozen_linear_weight(getattr(parent, attr, None))
        if resolved is None:
            continue
        weight, is_wrapped = resolved
        if not is_wrapped and not plain_ok:
            continue
        formats = resolve_sm120_dense_formats(
            proj_names=get_sm120_weight_proj_names(weight) or (attr,),
            weight=weight,
        )
        if (
            formats is not None
            and formats[1] == "nvfp4"
            and is_sm120_eligible_weight_shape(
                weight.shape[0], weight.shape[1], fwd_fmt=formats[0], bwd_fmt=formats[1]
            )
        ):
            return True
    return False


def _build_centered_norm_forward(
    original,
    *,
    consumer_parent: nn.Module | None = None,
    consumer_attrs: tuple[str, ...] = (),
    allow_fwd_mxfp8: bool = False,
    allow_bwd_amax: bool = False,
):
    @functools.wraps(original)
    def forward(self, x):
        if not _uses_kernels(x):
            return original(x)
        emit_mxfp8 = allow_fwd_mxfp8 and _should_emit_mxfp8_norm(x, consumer_parent, consumer_attrs)
        emit_bwd_amax = allow_bwd_amax and _should_emit_bwd_nvfp4_amax(x, consumer_parent, consumer_attrs)
        return centered_rms_norm(x, self.weight, self.eps, emit_mxfp8=emit_mxfp8, emit_bwd_amax=emit_bwd_amax)

    return forward


def _is_plain_linear(module: nn.Module) -> bool:
    return (
        type(module) is nn.Linear
        and not _has_module_hooks(module)
        and _is_plain_tensor_param(module.weight)
        and _is_plain_tensor_param(module.bias)
    )


def _is_bf16_lora_compute(x: torch.Tensor, base_weight: torch.Tensor, lora_a_weight: torch.Tensor) -> bool:
    autocast_enabled = torch.is_autocast_enabled(x.device.type)
    autocast_dtype = torch.get_autocast_dtype(x.device.type) if autocast_enabled else None
    base_dtype = autocast_dtype if autocast_enabled else base_weight.dtype
    lora_dtype = autocast_dtype if autocast_enabled else lora_a_weight.dtype
    return base_dtype == torch.bfloat16 and lora_dtype == torch.bfloat16


def _projection_eligible_for_fused_lora(x: torch.Tensor, base_weight: torch.Tensor, dropout_p: float) -> bool:
    """Mirror ``build_fused_lora_forward`` eligibility so fused ``o_proj`` never bypasses stock PEFT when SM120 lowp
    is inactive or below its parameter-count floor with ``dropout_p == 0``."""
    if dropout_p > 0.0:
        return fused_lora_dropout_enabled()
    return is_sm120_dense_lowp_active(x.device) and base_weight.numel() >= sm120_dense_lowp_min_params()


def _build_mlp_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        if not _uses_kernels(x) or not is_silu_activation(self.act_fn):
            return original(x)
        use_grouped = (
            self.training
            and muse_grouped_philox_fanin_enabled()
            and is_fused_lora_patched()
            and not torch.compiler.is_compiling()
            and not torch.is_inference_mode_enabled()
        )
        with muse_lorafusion_bwd_scope(), share_mxfp8_input(x):
            gu = maybe_fused_multibranch_lora(x, (self.gate_proj, self.up_proj))
            if gu is not None:
                gate, up = gu
            else:
                specs = extract_grouped_projection_specs((self.gate_proj, self.up_proj), x) if use_grouped else None
                if specs is not None and (x.is_cuda or any(spec.dropout_p > 0.0 for spec in specs)):
                    gate, up = fused_grouped_lora_linear(x, specs)
                else:
                    gate = self.gate_proj(x)
                    up = self.up_proj(x)
        emit_bwd_amax = _should_emit_bwd_nvfp4_amax(gate, self, ("gate_proj", "up_proj"))
        if not torch.compiler.is_compiling() and self.training and torch.is_grad_enabled():
            down = self.down_proj
            lora_parts = extract_vanilla_lora_parts_with_dropout(down, gate)
            if lora_parts is not None:
                return fused_swiglu_down_proj(gate, up, *lora_parts, emit_bwd_amax=emit_bwd_amax)
            if _is_plain_linear(down):
                allow_sm120 = is_sm120_plain_linear_wrapped(down) and sm120_dense_lowp_plain_linear_enabled()
                return fused_swiglu_down_proj(
                    gate, up, down.weight, down.bias, allow_sm120_base=allow_sm120, emit_bwd_amax=emit_bwd_amax
                )
        return self.down_proj(swiglu(gate, up, emit_bwd_amax=emit_bwd_amax))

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
        use_grouped = (
            self.training
            and muse_grouped_philox_fanin_enabled()
            and is_fused_lora_patched()
            and not torch.is_inference_mode_enabled()
        )
        use_multibranch = lora_multibranch_dropout_enabled()
        gate: torch.Tensor | None = None
        q_raw: torch.Tensor | None = None
        k_raw: torch.Tensor | None = None
        v_raw: torch.Tensor | None = None
        specs4 = (
            extract_grouped_projection_specs((self.q_proj, self.k_proj, self.v_proj, self.gate_proj), hidden_states)
            if use_grouped and not use_multibranch
            else None
        )
        if specs4 is not None and (hidden_states.is_cuda or any(spec.dropout_p > 0.0 for spec in specs4)):
            w_kv = resolve_packed_kv_for_grouped(self, self.k_proj, self.v_proj, hidden_states)
            packed_kv_pair = (1, 2, w_kv) if w_kv is not None else None
            with muse_lorafusion_bwd_scope(), share_mxfp8_input(hidden_states):
                q_raw, k_raw, v_raw, gate = fused_grouped_lora_linear(
                    hidden_states, specs4, packed_kv_pair=packed_kv_pair
                )
            mxfp8_ctx = contextlib.nullcontext()
        else:
            mxfp8_ctx = share_mxfp8_input(hidden_states)
        with mxfp8_ctx:
            if q_raw is None:
                qkv = (
                    maybe_fused_multibranch_lora(hidden_states, (self.q_proj, self.k_proj, self.v_proj))
                    if use_multibranch
                    else None
                )
                if qkv is not None:
                    q_raw, k_raw, v_raw = qkv
                else:
                    specs3 = (
                        extract_grouped_projection_specs((self.q_proj, self.k_proj, self.v_proj), hidden_states)
                        if use_grouped
                        else None
                    )
                    with muse_lorafusion_bwd_scope():
                        if specs3 is not None and (
                            hidden_states.is_cuda or any(spec.dropout_p > 0.0 for spec in specs3)
                        ):
                            w_kv = resolve_packed_kv_for_grouped(self, self.k_proj, self.v_proj, hidden_states)
                            packed_kv_pair = (1, 2, w_kv) if w_kv is not None else None
                            q_raw, k_raw, v_raw = fused_grouped_lora_linear(
                                hidden_states, specs3, packed_kv_pair=packed_kv_pair
                            )
                        else:
                            q_raw = self.q_proj(hidden_states)
                            packed_kv = (
                                packed_kv_linear(self, self.k_proj, self.v_proj, hidden_states)
                                if muse_pack_kv_base_enabled()
                                else None
                            )
                            if packed_kv is not None:
                                k_raw, v_raw = packed_kv
                            else:
                                k_raw = self.k_proj(hidden_states)
                                v_raw = self.v_proj(hidden_states)
            assert k_raw is not None and v_raw is not None
            query = q_raw.view(hidden_shape).transpose(1, 2)
            key = k_raw.view(hidden_shape).transpose(1, 2)
            value = v_raw.view(hidden_shape).transpose(1, 2)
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
            if gate is None:
                with muse_lorafusion_bwd_scope():
                    gate = self.gate_proj(hidden_states)
        emit_gate_amax = _should_emit_bwd_nvfp4_amax(gate, self, ("gate_proj",))
        if (
            muse_sigmoid_gate_fuse_oproj_enabled()
            and self.training
            and torch.is_grad_enabled()
            and not attention_output.is_inference()
            and attention_output.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
        ):
            o_parts = extract_vanilla_lora_parts_with_dropout(self.o_proj, attention_output)
            if (
                o_parts is not None
                and (o_parts[6] == 0.0 or int(attention_output.shape[-1]) % 256 == 0)
                and _projection_eligible_for_fused_lora(attention_output, o_parts[0], o_parts[6])
                and _is_bf16_lora_compute(attention_output, o_parts[0], o_parts[2])
            ):
                return (
                    fused_sigmoid_gate_o_proj(
                        attention_output,
                        gate,
                        *o_parts,
                        emit_gate_bwd_amax=emit_gate_amax,
                    ),
                    attention_weights,
                )
            if (
                _is_plain_linear(self.o_proj)
                and is_sm120_plain_linear_wrapped(self.o_proj)
                and not self.o_proj.weight.requires_grad
                and (self.o_proj.bias is None or not self.o_proj.bias.requires_grad)
            ):
                allow_sm120 = sm120_dense_lowp_plain_linear_enabled()
                return (
                    fused_sigmoid_gate_o_proj(
                        attention_output,
                        gate,
                        self.o_proj.weight,
                        self.o_proj.bias,
                        allow_sm120_base=allow_sm120,
                        emit_gate_bwd_amax=emit_gate_amax,
                    ),
                    attention_weights,
                )
        attention_output = sigmoid_gate(attention_output, gate, emit_gate_bwd_amax=emit_gate_amax)
        with muse_lorafusion_bwd_scope():
            return self.o_proj(attention_output), attention_weights

    return forward


def _can_fuse_bwd_residual_add_norm(norm_mod: nn.Module | None, x: torch.Tensor) -> bool:
    return (
        norm_mod is not None
        and muse_bwd_residual_add_norm_enabled()
        and _uses_kernels(x)
        and not torch.compiler.is_compiling()
        and type(norm_mod).__name__ == "MuseGlimmerTextCenteredRMSNorm"
        and getattr(norm_mod, _PATCHED_ATTR, False)
        and not _has_module_hooks(norm_mod)
        and _is_plain_tensor_param(norm_mod.weight)
    )


def _apply_pre_norm_residual(
    norm_mod: nn.Module,
    x: torch.Tensor,
    *,
    consumer_parent: nn.Module | None,
    consumer_attrs: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    if _can_fuse_bwd_residual_add_norm(norm_mod, x):
        emit_mxfp8 = _should_emit_mxfp8_norm(x, consumer_parent, consumer_attrs)
        return centered_rms_norm_with_residual(x, norm_mod.weight, norm_mod.eps, emit_mxfp8=emit_mxfp8)
    return norm_mod(x), x


def _can_fuse_residual_add_norm(norm_mod: nn.Module | None, x: torch.Tensor, residual: torch.Tensor) -> bool:
    return (
        norm_mod is not None
        and muse_residual_add_norm_enabled()
        and _uses_kernels(x)
        and not torch.compiler.is_compiling()
        and type(norm_mod).__name__ == "MuseGlimmerTextCenteredRMSNorm"
        and getattr(norm_mod, _PATCHED_ATTR, False)
        and not _has_module_hooks(norm_mod)
        and _is_plain_tensor_param(norm_mod.weight)
        and residual.shape == x.shape
        and residual.dtype == x.dtype
        and residual.device == x.device
    )


def _apply_post_norm_residual(
    norm_mod: nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    *,
    consumer_parent: nn.Module | None,
    consumer_attrs: tuple[str, ...],
) -> torch.Tensor:
    if _can_fuse_residual_add_norm(norm_mod, x, residual):
        emit_bwd_amax = _should_emit_bwd_nvfp4_amax(x, consumer_parent, consumer_attrs)
        return centered_rms_norm(x, norm_mod.weight, norm_mod.eps, residual=residual, emit_bwd_amax=emit_bwd_amax)
    return residual + norm_mod(x)


def _build_decoder_layer_forward(original):
    @takes_legacy_cache_names
    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        if (
            not getattr(self, _PATCHED_ATTR, False)
            or not muse_glimmer_pointwise_enabled()
            or not (muse_residual_add_norm_enabled() or muse_bwd_residual_add_norm_enabled())
            or not _uses_kernels(hidden_states)
            or torch.compiler.is_compiling()
        ):
            return original(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        hidden_states, residual = _apply_pre_norm_residual(
            self.input_layernorm,
            hidden_states,
            consumer_parent=self.self_attn,
            consumer_attrs=("q_proj", "gate_proj"),
        )

        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = _apply_post_norm_residual(
            self.post_attention_layernorm,
            hidden_states,
            residual,
            consumer_parent=self.self_attn,
            consumer_attrs=("o_proj",),
        )

        hidden_states, residual = _apply_pre_norm_residual(
            self.pre_feedforward_layernorm,
            hidden_states,
            consumer_parent=self.mlp,
            consumer_attrs=("gate_proj", "up_proj"),
        )
        hidden_states = self.mlp(hidden_states)
        hidden_states = _apply_post_norm_residual(
            self.post_feedforward_layernorm,
            hidden_states,
            residual,
            consumer_parent=self.mlp,
            consumer_attrs=("down_proj",),
        )
        return hidden_states

    return forward


def _patch_decoder_layer_class(layer_cls: type[nn.Module]) -> None:
    if getattr(layer_cls.forward, _DECODER_CLASS_PATCHED_ATTR, False):
        return
    original = layer_cls.forward
    verify_upstream_parameters(original, _DECODER_LAYER_PARAMETERS, "apply_muse_glimmer_pointwise")
    replacement = _build_decoder_layer_forward(original)
    setattr(replacement, _DECODER_CLASS_PATCHED_ATTR, True)
    patch_layer_forward(layer_cls, replacement)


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
    norm_roles: dict[int, tuple[nn.Module, tuple[str, ...], bool, bool]] = {}
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer):
            _patch_decoder_layer_class(type(module))
            setattr(module, _PATCHED_ATTR, True)
            attn = getattr(module, "self_attn", None)
            mlp = getattr(module, "mlp", None)
            if isinstance(attn, nn.Module):
                in_norm = getattr(module, "input_layernorm", None)
                if isinstance(in_norm, nn.Module):
                    norm_roles[id(in_norm)] = (attn, ("q_proj", "gate_proj"), True, False)
                post_attn = getattr(module, "post_attention_layernorm", None)
                if isinstance(post_attn, nn.Module):
                    norm_roles[id(post_attn)] = (attn, ("o_proj",), False, True)
            if isinstance(mlp, nn.Module):
                pre_ff = getattr(module, "pre_feedforward_layernorm", None)
                if isinstance(pre_ff, nn.Module):
                    norm_roles[id(pre_ff)] = (mlp, ("gate_proj", "up_proj"), True, False)
                post_ff = getattr(module, "post_feedforward_layernorm", None)
                if isinstance(post_ff, nn.Module):
                    norm_roles[id(post_ff)] = (mlp, ("down_proj",), False, True)
    for module in model.modules():
        name = type(module).__name__
        if name == "MuseGlimmerTextCenteredRMSNorm":
            role = norm_roles.get(id(module))
            if role is None:
                _patch_instance(module, _build_centered_norm_forward)
            else:
                parent, attrs, allow_fwd_mxfp8, allow_bwd_amax = role
                _patch_instance(
                    module,
                    functools.partial(
                        _build_centered_norm_forward,
                        consumer_parent=parent,
                        consumer_attrs=attrs,
                        allow_fwd_mxfp8=allow_fwd_mxfp8,
                        allow_bwd_amax=allow_bwd_amax,
                    ),
                )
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
    direct_coat = compute_dtype == torch.bfloat16 and muse_direct_coat_enabled()
    fuse_residual = muse_residual_add_norm_enabled()
    fuse_bwd_residual = muse_bwd_residual_add_norm_enabled()
    layouts = {
        (module.weight.device, module.weight.dtype, module.weight.numel(), module.weight.requires_grad, module.eps)
        for module in _cuda_layouts(model, "MuseGlimmerTextCenteredRMSNorm")
    }
    for device, weight_dtype, width, trainable, eps in sorted(layouts, key=str):
        x = torch.randn(2, width, device=device, dtype=compute_dtype, requires_grad=True)
        weight = torch.zeros(width, device=device, dtype=weight_dtype, requires_grad=trainable)
        centered_rms_norm(x, weight, eps).sum().backward()
        if fuse_residual:
            centered_rms_norm(x, weight, eps, residual=x.detach()).sum().backward()
        if fuse_bwd_residual:
            y_norm, res_view = centered_rms_norm_with_residual(x, weight, eps)
            (y_norm + res_view).sum().backward()
        if direct_coat:
            for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                if width % gs != 0:
                    continue
                with coat_actcomp_context(None, enabled=True, group_size=gs, min_numel=1, min_last_dim=16):
                    centered_rms_norm(x, weight, eps).sum().backward()
                    if fuse_residual:
                        centered_rms_norm(x, weight, eps, residual=x.detach()).sum().backward()
                    if fuse_bwd_residual:
                        y_norm, res_view = centered_rms_norm_with_residual(x, weight, eps)
                        (y_norm + res_view).sum().backward()
        if compute_dtype == torch.bfloat16 and is_sm120_dense_lowp_active(device):
            emit_mxfp8 = sm120_norm_quant_fusion_enabled() and width % 128 == 0
            emit_bwd_amax = sm120_bwd_amax_fusion_enabled()
            if emit_mxfp8 or emit_bwd_amax:
                x2 = torch.randn(2, width, device=device, dtype=compute_dtype, requires_grad=True)
                w2 = torch.zeros(width, device=device, dtype=weight_dtype, requires_grad=trainable)
                centered_rms_norm(x2, w2, eps, emit_mxfp8=emit_mxfp8, emit_bwd_amax=emit_bwd_amax).sum().backward()
                clear_prequantized_mxfp8()
                if fuse_residual and emit_bwd_amax:
                    centered_rms_norm(x2, w2, eps, residual=x2.detach(), emit_bwd_amax=True).sum().backward()
                if fuse_bwd_residual:
                    y_norm, res_view = centered_rms_norm_with_residual(
                        x2, w2, eps, emit_mxfp8=emit_mxfp8, emit_bwd_amax=emit_bwd_amax
                    )
                    (y_norm + res_view).sum().backward()
                    clear_prequantized_mxfp8()
                if direct_coat:
                    for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                        if width % gs != 0:
                            continue
                        with coat_actcomp_context(None, enabled=True, group_size=gs, min_numel=1, min_last_dim=16):
                            centered_rms_norm(
                                x2, w2, eps, emit_mxfp8=emit_mxfp8, emit_bwd_amax=emit_bwd_amax
                            ).sum().backward()
                            clear_prequantized_mxfp8()
                            if fuse_residual and emit_bwd_amax:
                                centered_rms_norm(
                                    x2, w2, eps, residual=x2.detach(), emit_bwd_amax=True
                                ).sum().backward()
                            if fuse_bwd_residual:
                                y_norm, res_view = centered_rms_norm_with_residual(
                                    x2, w2, eps, emit_mxfp8=emit_mxfp8, emit_bwd_amax=emit_bwd_amax
                                )
                                (y_norm + res_view).sum().backward()
                                clear_prequantized_mxfp8()


def _warm_attention(model: nn.Module) -> None:
    compute_dtype = _compute_dtype(model)
    direct_coat = compute_dtype == torch.bfloat16 and muse_direct_coat_enabled()
    attn_modules = _cuda_layouts(model, "MuseGlimmerTextAttention")
    if muse_pack_kv_base_enabled():
        for module in attn_modules:
            pack_frozen_kv_base_weights(module, module.k_proj, module.v_proj)
    layouts = {
        (
            getattr(module.q_proj, "base_layer", module.q_proj).weight.device,
            module.head_dim,
            module.qk_scale_factor,
            module.qk_norm.eps,
            has_rope,
        )
        for module in attn_modules
        for has_rope in (False, True)
    }
    for device, head_dim, scale, eps, has_rope in sorted(layouts, key=str):
        query = torch.randn(1, 3, 4, head_dim, device=device, dtype=compute_dtype).transpose(1, 2).requires_grad_(True)
        key = torch.randn(1, 3, 2, head_dim, device=device, dtype=compute_dtype).transpose(1, 2).requires_grad_(True)
        cos = sin = None
        if has_rope:
            cos = torch.randn(1, 3, head_dim, device=device, dtype=compute_dtype)
            sin = torch.randn(1, 3, head_dim, device=device, dtype=compute_dtype)
        query_out, key_out = qk_norm_rope(query, key, cos, sin, scale, eps)
        grad_q = torch.ones_like(query_out)
        grad_k = torch.ones_like(key_out)
        torch.autograd.backward((query_out, key_out), (grad_q, grad_k))

        attention = torch.randn(2, head_dim, device=device, dtype=compute_dtype, requires_grad=True)
        gate = torch.randn(2, head_dim, device=device, dtype=compute_dtype, requires_grad=True)
        sigmoid_gate(attention, gate).sum().backward()

        bwd_amax_active = (
            compute_dtype == torch.bfloat16 and sm120_bwd_amax_fusion_enabled() and is_sm120_dense_lowp_active(device)
        )
        if bwd_amax_active:
            a2 = torch.randn(2, head_dim, device=device, dtype=compute_dtype, requires_grad=True)
            g2 = torch.randn(2, head_dim, device=device, dtype=compute_dtype, requires_grad=True)
            sigmoid_gate(a2, g2, emit_gate_bwd_amax=True).sum().backward()

        if direct_coat:
            for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                if head_dim % gs != 0:
                    continue
                with coat_actcomp_context(None, enabled=True, group_size=gs, min_numel=1, min_last_dim=16):
                    query_out, key_out = qk_norm_rope(query, key, cos, sin, scale, eps)
                    torch.autograd.backward((query_out, key_out), (grad_q, grad_k))
                    sigmoid_gate(attention, gate).sum().backward()
                    if bwd_amax_active:
                        sigmoid_gate(attention, gate, emit_gate_bwd_amax=True).sum().backward()
                    if coat_lazy_norm_enabled() and attention.is_cuda:
                        with torch.no_grad():
                            _launch_sigmoid_gate_pack_gate_only_coat_fp8(attention.detach(), gate.detach(), gs)
                if query.numel() > key.numel():
                    with coat_actcomp_context(
                        None, enabled=True, group_size=gs, min_numel=key.numel() + 1, min_last_dim=16
                    ):
                        query_out, key_out = qk_norm_rope(query, key, cos, sin, scale, eps)
                        torch.autograd.backward((query_out, key_out), (grad_q, grad_k))
                warm_coat_actcomp_kernels(device, group_size=gs)
        if compute_dtype == torch.bfloat16:
            warm_muse_sigmoid_gate_oproj_kernels(device, direct_coat=direct_coat, bwd_amax_active=bwd_amax_active)


def _warm_mlp(model: nn.Module) -> None:
    compute_dtype = _compute_dtype(model)
    direct_coat = compute_dtype == torch.bfloat16 and muse_direct_coat_enabled()
    layouts = {
        getattr(module.gate_proj, "base_layer", module.gate_proj).weight.device
        for module in _cuda_layouts(model, "MuseGlimmerTextMLP")
        if is_silu_activation(module.act_fn)
    }
    for device in sorted(layouts, key=str):
        gate = torch.randn(2, 128, device=device, dtype=compute_dtype, requires_grad=True)
        up = torch.randn(2, 128, device=device, dtype=compute_dtype, requires_grad=True)
        swiglu(gate, up).sum().backward()
        bwd_amax_active = (
            compute_dtype == torch.bfloat16 and sm120_bwd_amax_fusion_enabled() and is_sm120_dense_lowp_active(device)
        )
        with torch.no_grad():
            grad = torch.ones_like(gate)
            for need_act in (False, True):
                _launch_swiglu_backward_recompute(grad, gate.detach(), up.detach(), need_act=need_act)
            if direct_coat:
                for gs in (COAT_DEFAULT_GROUP_SIZE, COAT_FALLBACK_GROUP_SIZE):
                    _, packed_g, packed_u = _launch_swiglu_pack_coat_fp8(gate.detach(), up.detach(), gs)
                    _launch_swiglu_forward_coat_fp8(
                        packed_g.q_data,
                        packed_g.scales,
                        packed_u.q_data,
                        packed_u.scales,
                        packed_g.orig_shape,
                        gs,
                    )
                    for need_act in (False, True):
                        _launch_swiglu_backward_recompute_coat_fp8(
                            grad,
                            packed_g.q_data,
                            packed_g.scales,
                            packed_u.q_data,
                            packed_u.scales,
                            packed_g.orig_shape,
                            gs,
                            need_act=need_act,
                        )
                        if bwd_amax_active:
                            _launch_swiglu_backward_recompute_coat_fp8_amax(
                                grad,
                                packed_g.q_data,
                                packed_g.scales,
                                packed_u.q_data,
                                packed_u.scales,
                                packed_g.orig_shape,
                                gs,
                                need_act=need_act,
                            )
        if bwd_amax_active:
            g2 = torch.randn(2, 128, device=device, dtype=compute_dtype, requires_grad=True)
            u2 = torch.randn(2, 128, device=device, dtype=compute_dtype, requires_grad=True)
            swiglu(g2, u2, emit_bwd_amax=True).sum().backward()
            with torch.no_grad():
                grad = torch.ones_like(g2)
                for need_act in (False, True):
                    _launch_swiglu_backward_recompute_amax(grad, g2.detach(), u2.detach(), need_act=need_act)
        if compute_dtype == torch.bfloat16:
            warm_muse_mlp_midpass_kernels(device, direct_coat=direct_coat, bwd_amax_active=bwd_amax_active)
        warm_lora_dropout_kernels(device, dtype=compute_dtype)


def warm_muse_glimmer_pointwise(model: nn.Module) -> None:
    """Compile every enabled kernel layout and its backward before the first training step. Rank-local."""
    if not muse_glimmer_pointwise_enabled() or not torch.cuda.is_available():
        return
    _warm_centered_norms(model)
    _warm_attention(model)
    _warm_mlp(model)
    warm_muse_lora_bwd_model(model)
