"""Fused transformer forwards for dense Qwen3 (``Qwen3DecoderLayer``, ``Qwen3Attention``): single-kernel RMSNorm,
Residual-Add+RMSNorm, QK/QKV-RMSNorm+RoPE+Transpose, grouped frozen-base+LoRA projections, and activation-recomputing
SwiGLU+``down_proj`` with load-time kernel warmup."""

from __future__ import annotations

import contextlib
import functools
import logging
import weakref
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import (
    qwen3_fused_ops_enabled,
    qwen3_fused_weights_enabled,
    sm120_cudnn_sdpa_enabled,
    zero_sync_ce_mxfp8_lm_head_enabled,
)
from halo.hardware import is_workstation_blackwell_gpu
from halo.kernels.fused_lora import (
    extract_vanilla_lora_parts_with_dropout,
    fused_grouped_projection,
    warm_sm120_dense_lora_model,
)
from halo.kernels.fused_transformer import (
    fused_add_rms_norm,
    fused_packed_swiglu_down_proj,
    fused_qk_norm_rope,
    fused_qkv_norm_rope,
    fused_rms_norm,
    fused_swiglu_down_proj,
    warm_fused_transformer_kernels,
)
from halo.kernels.lora_triton import lora_dropout_checkpoint_rng_context
from halo.kernels.sm120_dense_lowp import RESTORE_HOOK_ATTR
from halo.kernels.zero_sync_ce import warm_zero_sync_ce_kernels
from halo.models.attention.selection import (
    CUDNN_SDPA_MAX_HEAD_DIM,
    effective_attn_implementation,
    flash_attention_deterministic,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_qwen3_fused_ops"
_SILU_PROBE_VALUES = (-8.0, -1.0, -0.5, 0.0, 0.5, 1.0, 8.0)
_SM120_CUDNN_SDPA_PRIORITY = (
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
)

# Latched per-MLP activation verdict so hot forwards and CUDA Graph captures never allocate a CPU probe tensor.
_silu_mlp_cache: weakref.WeakKeyDictionary[nn.Module, bool] = weakref.WeakKeyDictionary()
_logged_sm120_cudnn_sdpa = False


def _has_hooks(module: nn.Module) -> bool:
    has_user_pre_hooks = any(not getattr(hook, RESTORE_HOOK_ATTR, False) for hook in module._forward_pre_hooks.values())
    return bool(
        has_user_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks
    )


def _is_plain_tensor(param: torch.Tensor | None) -> bool:
    return param is None or type(param.data) is torch.Tensor


def _is_fusable_rms_norm(norm: nn.Module) -> bool:
    if _has_hooks(norm):
        return False
    weight = getattr(norm, "weight", None)
    if weight is None or not _is_plain_tensor(weight):
        return False
    if getattr(norm, "variance_epsilon", None) is None:
        return False
    if getattr(norm, "offset", 0.0) != 0.0:
        return False
    if (
        getattr(norm, "casting_mode", "llama") != "llama"
        or getattr(norm, "native_rms_casting_mode", "llama") != "llama"
    ):
        return False
    return bool(getattr(norm, "with_scale", True))


def _is_silu_mlp(mlp: nn.Module) -> bool:
    cached = _silu_mlp_cache.get(mlp)
    if cached is not None:
        return cached
    if not (hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj")):
        _silu_mlp_cache[mlp] = False
        return False
    if type(mlp).__name__ == "LigerSwiGLUMLP":
        _silu_mlp_cache[mlp] = True
        return True
    act_fn = getattr(mlp, "act_fn", None)
    verdict = False
    if callable(act_fn):
        try:
            probe = torch.tensor(_SILU_PROBE_VALUES, dtype=torch.float32, device="cpu")
            with torch.no_grad():
                out = act_fn(probe)
            verdict = isinstance(out, torch.Tensor) and torch.equal(out, F.silu(probe))
        except Exception:
            verdict = False
    _silu_mlp_cache[mlp] = verdict
    return verdict


def _extract_down_proj_parts(
    down_proj: nn.Module, probe_x: torch.Tensor
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        float,
        float,
    ]
    | None
):
    """Return ``(w, b, lora_a, lora_b, lora_b_bias, scaling, dropout_p)`` for plain ``nn.Linear`` or vanilla LoRA."""
    lora = extract_vanilla_lora_parts_with_dropout(down_proj, probe_x)
    if lora is not None:
        return lora
    if (
        type(down_proj) is nn.Linear
        and not _has_hooks(down_proj)
        and _is_plain_tensor(down_proj.weight)
        and _is_plain_tensor(down_proj.bias)
    ):
        return (down_proj.weight, down_proj.bias, None, None, None, 1.0, 0.0)
    return None


def _should_prioritize_sm120_cudnn_sdpa(
    attn: nn.Module,
    query_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    kwargs: dict,
) -> bool:
    """Whether a Qwen3 SDPA call on workstation Blackwell (``sm_120``) should prioritize ``CUDNN_ATTENTION`` over
    PyTorch's default ``FLASH_ATTENTION``-first order without risking packed-document mask or determinism violations."""
    if not sm120_cudnn_sdpa_enabled():
        return False
    if getattr(attn.config, "_attn_implementation", None) != "sdpa":
        return False
    if not query_states.is_cuda or query_states.dtype not in (torch.bfloat16, torch.float16):
        return False
    if not is_workstation_blackwell_gpu() or not torch.backends.cuda.cudnn_sdp_enabled():
        return False
    if torch.are_deterministic_algorithms_enabled() or flash_attention_deterministic():
        return False
    if attention_mask is not None or kwargs.get("cu_seq_lens_q") is not None or kwargs.get("cu_seq_lens_k") is not None:
        return False
    if getattr(attn, "sliding_window", None) is not None or int(attn.head_dim) > CUDNN_SDPA_MAX_HEAD_DIM:
        return False
    return query_states.shape[-2] > 1


def _warm_sm120_cudnn_sdpa(
    *, device: torch.device, dtype: torch.dtype, num_q_heads: int, num_kv_heads: int, head_dim: int
) -> None:
    """Initialize cuDNN SDPA handles on ``sm_120`` at load time before training or static CUDA Graph capture."""
    if (
        not sm120_cudnn_sdpa_enabled()
        or device.type != "cuda"
        or dtype not in (torch.bfloat16, torch.float16)
        or not is_workstation_blackwell_gpu()
        or not torch.backends.cuda.cudnn_sdp_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or flash_attention_deterministic()
        or head_dim > CUDNN_SDPA_MAX_HEAD_DIM
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    q = torch.randn((1, num_q_heads, 64, head_dim), device=device, dtype=dtype, requires_grad=True)
    k = torch.randn((1, num_kv_heads, 64, head_dim), device=device, dtype=dtype, requires_grad=True)
    v = torch.randn((1, num_kv_heads, 64, head_dim), device=device, dtype=dtype, requires_grad=True)
    with sdpa_kernel(list(_SM120_CUDNN_SDPA_PRIORITY), set_priority=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=num_q_heads != num_kv_heads)
    out.sum().backward()


def _can_use_fused_attention(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
) -> bool:
    if not qwen3_fused_ops_enabled():
        return False
    if hidden_states.ndim != 3 or hidden_states.numel() == 0 or position_embeddings is None:
        return False
    if attn.head_dim % 2 != 0:
        return False
    cos, sin = position_embeddings
    if cos.ndim not in (2, 3) or sin.shape != cos.shape or cos.shape[-1] != attn.head_dim:
        return False
    if not (_is_fusable_rms_norm(attn.q_norm) and _is_fusable_rms_norm(attn.k_norm)):
        return False
    return float(attn.q_norm.variance_epsilon) == float(attn.k_norm.variance_epsilon)


def _fused_qwen3_mlp_forward(mlp: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    if _has_hooks(mlp) or hidden_states.ndim < 2 or hidden_states.numel() == 0 or not _is_silu_mlp(mlp):
        return mlp(hidden_states)

    gate_up = (
        fused_grouped_projection(mlp, "gate_up", (mlp.gate_proj, mlp.up_proj), hidden_states)
        if qwen3_fused_weights_enabled()
        else None
    )
    down_parts = _extract_down_proj_parts(mlp.down_proj, hidden_states)
    if down_parts is not None:
        if gate_up is not None:
            return fused_packed_swiglu_down_proj(gate_up, *down_parts)
        gate = mlp.gate_proj(hidden_states)
        up = mlp.up_proj(hidden_states)
        return fused_swiglu_down_proj(gate, up, *down_parts)
    if gate_up is not None:
        gate, up = gate_up.chunk(2, dim=-1)
        return mlp.down_proj(F.silu(gate) * up)
    return mlp(hidden_states)


def warm_qwen3_kernels(model: nn.Module) -> None:
    """Precompile dense Qwen3 fused Triton kernels once per distinct geometry and prime MLP activation verdicts."""
    if not qwen3_fused_ops_enabled():
        return
    warmed: set[tuple[torch.device, torch.dtype, int, int, int, int, int]] = set()
    for module in model.modules():
        if not isinstance(module, qwen3_modeling.Qwen3DecoderLayer):
            continue
        _is_silu_mlp(module.mlp)
        weight = getattr(module.input_layernorm, "weight", None)
        if weight is None or not weight.is_cuda or type(weight.data) is not torch.Tensor:
            continue
        attn = module.self_attn
        if not isinstance(attn, qwen3_modeling.Qwen3Attention):
            continue
        config = attn.config
        hidden_size = int(config.hidden_size)
        intermediate_size = int(config.intermediate_size)
        head_dim = int(attn.head_dim)
        q_out = getattr(attn.q_proj, "out_features", None) or (int(config.num_attention_heads) * head_dim)
        k_out = getattr(attn.k_proj, "out_features", None) or (int(config.num_key_value_heads) * head_dim)
        num_q_heads = q_out // head_dim
        num_kv_heads = k_out // head_dim
        if head_dim % 2 != 0 or num_q_heads < 1 or num_kv_heads < 1:
            continue
        key = (weight.device, weight.dtype, hidden_size, intermediate_size, num_q_heads, num_kv_heads, head_dim)
        if key in warmed:
            continue
        warmed.add(key)
        warm_fused_transformer_kernels(
            device=weight.device,
            dtype=weight.dtype,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            eps=float(module.input_layernorm.variance_epsilon),
        )
        if effective_attn_implementation(config) == "sdpa" and getattr(attn, "sliding_window", None) is None:
            _warm_sm120_cudnn_sdpa(
                device=weight.device,
                dtype=weight.dtype,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
    warm_sm120_dense_lora_model(model)
    lm_head = getattr(model, "lm_head", None)
    if not isinstance(lm_head, nn.Linear) and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    if isinstance(lm_head, nn.Linear) and lm_head.weight.is_cuda:
        head_trainable = lm_head.weight.requires_grad or (lm_head.bias is not None and lm_head.bias.requires_grad)
        warm_zero_sync_ce_kernels(
            lm_head.weight.device,
            lm_head.weight.dtype,
            hidden_size=int(lm_head.weight.shape[1]),
            vocab_size=int(lm_head.weight.shape[0]),
            has_bias=lm_head.bias is not None,
            zero_tail_raw=head_trainable,
            use_mxfp8=not lm_head.weight.requires_grad and zero_sync_ce_mxfp8_lm_head_enabled(),
        )


def patch_qwen3_fused_forwards() -> None:
    """Idempotent. Install fused forwards on ``Qwen3Attention`` and ``Qwen3DecoderLayer`` via
    :func:`patch_layer_forward` so gradient checkpointing remains active."""
    attn_cls = qwen3_modeling.Qwen3Attention
    layer_cls = qwen3_modeling.Qwen3DecoderLayer
    if getattr(layer_cls.forward, _PATCHED_ATTR, False):
        return
    patch_name = "patch_qwen3_fused_forwards"
    verify_upstream_parameters(
        attn_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        patch_name,
    )
    verify_upstream_parameters(
        layer_cls.forward,
        (
            "self",
            "hidden_states",
            "attention_mask",
            "position_ids",
            "cache",
            "use_cache",
            "position_embeddings",
            "kwargs",
        ),
        patch_name,
    )
    original_attn_forward = attn_cls.forward
    original_layer_forward = layer_cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_attn_forward)
    def attention_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not _can_use_fused_attention(self, hidden_states, position_embeddings):
            return original_attn_forward(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings
        eps = float(self.q_norm.variance_epsilon)
        qkv = (
            fused_grouped_projection(self, "qkv", (self.q_proj, self.k_proj, self.v_proj), hidden_states)
            if qwen3_fused_weights_enabled()
            else None
        )
        if qkv is not None:
            q_out_dim = getattr(self.q_proj, "out_features", None) or self.q_proj.base_layer.out_features
            k_out_dim = getattr(self.k_proj, "out_features", None) or self.k_proj.base_layer.out_features
            num_q_heads = q_out_dim // self.head_dim
            num_kv_heads = k_out_dim // self.head_dim
            query_states, key_states, value_states = fused_qkv_norm_rope(
                qkv, self.q_norm.weight, self.k_norm.weight, cos, sin, eps, num_q_heads, num_kv_heads
            )
        else:
            q_raw = self.q_proj(hidden_states).view(hidden_shape)
            k_raw = self.k_proj(hidden_states).view(hidden_shape)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            query_states, key_states = fused_qk_norm_rope(
                q_raw, k_raw, self.q_norm.weight, self.k_norm.weight, cos, sin, eps
            )

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, qwen3_modeling.eager_attention_forward
        )
        if _should_prioritize_sm120_cudnn_sdpa(self, query_states, attention_mask, kwargs):
            global _logged_sm120_cudnn_sdpa
            if not _logged_sm120_cudnn_sdpa and is_global_main_process():
                _logged_sm120_cudnn_sdpa = True
                logger.info(
                    "Prioritizing SDPBackend.CUDNN_ATTENTION on sm_120 for Qwen3 single-document causal SDPA "
                    "(HALO_SM120_CUDNN_SDPA=0 restores PyTorch default priority)"
                )
            sdpa_ctx = sdpa_kernel(list(_SM120_CUDNN_SDPA_PRIORITY), set_priority=True)
        else:
            sdpa_ctx = contextlib.nullcontext()
        with sdpa_ctx:
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    @takes_legacy_cache_names
    @functools.wraps(original_layer_forward)
    def layer_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not qwen3_fused_ops_enabled():
            return original_layer_forward(
                self,
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        rng_ctx = (
            lora_dropout_checkpoint_rng_context() if active_recompute_scope() is not None else contextlib.nullcontext()
        )
        with rng_ctx:
            residual = hidden_states
            if _is_fusable_rms_norm(self.input_layernorm):
                hidden_states = fused_rms_norm(
                    hidden_states, self.input_layernorm.weight, float(self.input_layernorm.variance_epsilon)
                )
            else:
                hidden_states = self.input_layernorm(hidden_states)

            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )

            if _is_fusable_rms_norm(self.post_attention_layernorm):
                hidden_states, residual = fused_add_rms_norm(
                    residual,
                    hidden_states,
                    self.post_attention_layernorm.weight,
                    float(self.post_attention_layernorm.variance_epsilon),
                )
            else:
                hidden_states = residual + hidden_states
                residual = hidden_states
                hidden_states = self.post_attention_layernorm(hidden_states)

            hidden_states = _fused_qwen3_mlp_forward(self.mlp, hidden_states)
            return residual + hidden_states

    setattr(attention_forward, _PATCHED_ATTR, True)
    setattr(layer_forward, _PATCHED_ATTR, True)
    patch_layer_forward(attn_cls, attention_forward)
    patch_layer_forward(layer_cls, layer_forward)
    if is_global_main_process():
        logger.info("Patched dense Qwen3 attention and decoder-layer forwards with fused transformer ops")


def apply_qwen3_patches() -> None:
    """Install dense Qwen3 fused forwards and register load-time Triton kernel warmup."""
    patch_qwen3_fused_forwards()
    register_kernel_warmup(warm_qwen3_kernels)
