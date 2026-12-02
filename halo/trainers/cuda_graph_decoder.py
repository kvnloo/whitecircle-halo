"""Static-shape CUDA Graph capture & replay (uncheckpointed, partial, and full checkpointing)
+ Regional ``torch.compile`` + Fused ``addmm`` LoRA for Inkling-2-Mini's 48-effective-layer text
decoder stack (``Inkling2LoopTextModel``).

Two orthogonal optimizations that compose cleanly:
  1. **Regional stateless ``torch.compile`` + Fused ``addmm`` LoRA** (``HALO_REGIONAL_COMPILE=1``,
     ``HALO_FUSED_LORA_ADDMM=1``): collapses ~7,500+ unfused ``aten`` pointwise/cast/norm/gate/LoRA
     nodes inside the 48L decoder down to ~1,000 fused Inductor Triton + cuBLAS epilogue nodes.
     Every compiled helper is stateless and compiled ONCE per unique shape (never 24x per layer),
     with ``options={"triton.cudagraphs": False}`` so it captures seamlessly inside the outer
     static CUDA Graph with zero ``cudagraph_trees`` conflict. Supports ALL ``B >= 1`` (including
     padded ``1024x8``, ``2048x5``, ``4096x2``) with zero D2H syncs.
  2. **Full 48L Decoder Static CUDA Graph (0..48 Checkpointed Layers Ready)**
     (``HALO_DECODER_CUDA_GRAPHS=1``, ``HALO_DECODER_CUDA_GRAPHS_CKPT=1``): captures the entire
     24-physical / 48-effective-layer forward + backward pass (including checkpoint recomputation
     when ``1..48`` layers are checkpointed via graph-safe non-reentrant ``preserve_rng_state=False``
     checkpointing sharing ONE graph memory pool!) into TWO ``cudaGraphLaunch`` calls, keeping
     ``embed_tokens``, compacted FP32 ``lm_head`` CE, and ``causal_mask_mapping`` cleanly OUTSIDE
     the graph.

Safety guarantees:
  - Single-GPU SM120 training only (skips FSDP/EP/TP/CP/PP and eval/no_grad/cache/router_logits).
  - Reads exact per-layer ``layer.gradient_checkpointing`` flags (compatible with Tier 3's
    ``DynamicCheckpointingControllerCallback`` and ``StepMemoryProbe``); skips capture/replay while
    ``StepMemoryProbe`` is measuring Step 2, keys the graph cache on ``ckpt_mask``, and immediately
    releases any cached graph pool whenever ``ckpt_mask`` changes.
  - Only enables checkpointed graph capture when zero active dropout exists (so ``preserve_rng_state=False``
    is bit-exact) and verifies post-capture reserved VRAM headroom (``<= 94%`` of device memory) so
    long-context ``16k``/``32k`` points never OOM.
  - Calls ``torch.cuda.synchronize() + torch.cuda.empty_cache()`` BOTH before and after side-stream
    warmup so neither side-stream warmup nor the private graph pool double-reserves activation VRAM.
  - Detaches frozen leaf ``inputs_embeds`` (``is_leaf and grad_fn is None``) on graph capture/replay
    so Layer 0 skips wasted input-grad backprop (mathematically identical for LoRA; full fine-tune
    has ``grad_fn is not None`` and is untouched; eager fallback preserves original ``inputs_embeds``).
  - Zero-sync ``B > 1`` path: passes 2D ``attention_mask`` directly without ``attention_mask.all()``
    D2H syncs and computes batched ``seq_idx`` / dynamic-conv masks purely on GPU (zero
    ``positions_restart`` host syncs, single captured graph for padded & unpadded batches).
  - Graceful try/except fallback (with ``gc.collect() + empty_cache()``) on any OOM/capture error.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import logging
import math
import os
import types
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.hardware import is_sm120_gpu
from halo.models.attention.inkling2_relative_triton import clear_capture_bounds_cache

logger = logging.getLogger(__name__)

_MIN_FREE_VRAM_BYTES = 4 * (1024**3)
_MAX_POST_CAPTURE_RESERVED_FRACTION = 0.94
_MAX_CACHED_SHAPES = 2
_FAILED = object()
_TOPK_WEIGHT_NORM_EPS = 1e-20
_L2_CLIP_EPS = 1e-6

# Zero-sync batched (B >= 1) document seq_idx and dynamic-conv window-mask caches.
_BATCH_CACHE_MAX = 8
_BATCH_SEQ_IDX_CACHE: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}
_CAPTURE_BATCH_SEQ_IDX_CACHE: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}
_BATCH_CONV_WMASK_CACHE: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}
_CAPTURE_BATCH_CONV_WMASK_CACHE: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}


def _batched_document_seq_idx(position_ids: torch.Tensor, batch: int) -> torch.Tensor:
    """Compute ``[B, S]`` contiguous int32 document indices for any ``B >= 1`` with ZERO D2H syncs."""
    capturing = position_ids.is_cuda and torch.cuda.is_current_stream_capturing()
    cache = _CAPTURE_BATCH_SEQ_IDX_CACHE if capturing else _BATCH_SEQ_IDX_CACHE
    key = (id(position_ids), position_ids.data_ptr(), position_ids._version, batch, position_ids.shape[-1])
    entry = cache.get(key)
    if entry is not None and entry[0]() is position_ids:
        return entry[1]

    pos = position_ids.expand(batch, -1)
    seq_len = pos.shape[1]
    if seq_len <= 1:
        seq_idx = torch.zeros((batch, seq_len), dtype=torch.int32, device=pos.device)
    else:
        restarts = F.pad((pos[:, 1:] <= pos[:, :-1]).to(torch.int32), (1, 0))
        seq_idx = restarts.cumsum(dim=1, dtype=torch.int32).contiguous()

    if len(cache) >= _BATCH_CACHE_MAX:
        cache.clear()
    cache[key] = (weakref.ref(position_ids), seq_idx)
    return seq_idx


def _batched_conv_window_mask(position_ids: torch.Tensor, batch: int, kernel_size: int) -> torch.Tensor:
    """Compute ``[B, S, 1, 1, K]`` bool dynamic-conv window mask for any ``B >= 1`` with ZERO D2H syncs."""
    capturing = position_ids.is_cuda and torch.cuda.is_current_stream_capturing()
    cache = _CAPTURE_BATCH_CONV_WMASK_CACHE if capturing else _BATCH_CONV_WMASK_CACHE
    key = (id(position_ids), position_ids.data_ptr(), position_ids._version, batch, position_ids.shape[-1], kernel_size)
    entry = cache.get(key)
    if entry is not None and entry[0]() is position_ids:
        return entry[1]

    seq_idx = _batched_document_seq_idx(position_ids, batch)
    context_seq_idx = torch.cat([seq_idx[:, :1].expand(-1, kernel_size - 1), seq_idx], dim=1)
    window_seq_idx = context_seq_idx.unfold(-1, kernel_size, 1).flip(-1)
    wmask = (window_seq_idx == seq_idx[..., None])[:, :, None, None, :]

    if len(cache) >= _BATCH_CACHE_MAX:
        cache.clear()
    cache[key] = (weakref.ref(position_ids), wmask)
    return wmask


def _clear_capture_batch_caches() -> None:
    _CAPTURE_BATCH_SEQ_IDX_CACHE.clear()
    _CAPTURE_BATCH_CONV_WMASK_CACHE.clear()


# ---------------------------------------------------------------------------
# 1. Zero-compile Fused `addmm` Epilogue LoRA Linear (eliminates 960+ full-width pointwise nodes)
# ---------------------------------------------------------------------------


class _FusedLoraLinearFn(torch.autograd.Function):
    """Exact fused cuBLAS ``addmm`` epilogue for frozen-base, bias-free, zero-dropout PEFT LoRA:
      - Forward:  ``out = addmm(x @ W_base^T, x @ A^T, B^T, beta=1, alpha=scaling)`` (0 pointwise kernels)
      - Backward: ``dB = addmm(0, dY^T, h, beta=0, alpha=scaling)``,
                  ``dA = addmm(0, dH^T, x, beta=0, alpha=scaling)``,
                  ``dX = addmm(dY @ W_base, dH, A, beta=1, alpha=scaling)`` (0 pointwise kernels!)
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        base_out = torch.mm(x_2d, base_w.t())
        h = torch.mm(x_2d, lora_a_w.t())
        out = torch.addmm(base_out, h, lora_b_w.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, h, base_w, lora_a_w, lora_b_w)
        ctx.x_shape = x_shape
        ctx.scaling = scaling
        return out.reshape(*x_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        scaling = ctx.scaling
        dy = grad_out.reshape(-1, grad_out.shape[-1])
        # Zero-allocation, zero-memset stride-0 dummy view for beta=0.0 cuBLAS epilogue scaling.
        z1 = dy[:1, :1]

        d_lora_b = None
        if ctx.needs_input_grad[3]:
            d_lora_b = torch.addmm(z1.expand(lora_b_w.shape), dy.t(), h, beta=0.0, alpha=scaling)

        need_da = ctx.needs_input_grad[2]
        need_dx = ctx.needs_input_grad[0]
        d_lora_a = None
        dx = None
        if need_da or need_dx:
            d_h = torch.mm(dy, lora_b_w)
            if need_da:
                d_lora_a = torch.addmm(z1.expand(lora_a_w.shape), d_h.t(), x_2d, beta=0.0, alpha=scaling)
            if need_dx:
                dx_base = torch.mm(dy, base_w)
                dx = torch.addmm(dx_base, d_h, lora_a_w, beta=1.0, alpha=scaling).reshape(ctx.x_shape)
        return dx, None, d_lora_a, d_lora_b, None


def _wrap_lora_linear_fused(mod: nn.Module) -> bool:
    """Wrap a PEFT ``LoraLinear`` instance with ``_FusedLoraLinearFn`` when safe, else fall back."""
    if getattr(mod, "_halo_fused_lora_installed", False):
        return False
    base = getattr(mod, "base_layer", None)
    if type(base) is not nn.Linear or base.bias is not None:
        return False
    orig_forward = mod.forward

    def fused_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if (
            not args
            and not kwargs
            and x.is_cuda
            and x.numel() > 0
            and not self.disable_adapters
            and not self.merged
            and len(self.active_adapters) == 1
            and not torch.compiler.is_compiling()
        ):
            adapter = self.active_adapters[0]
            if adapter in self.lora_A and adapter not in getattr(self, "lora_variant", ()):
                dropout = self.lora_dropout[adapter]
                drop_p = getattr(dropout, "p", 0.0)
                lora_a = self.lora_A[adapter]
                lora_b = self.lora_B[adapter]
                base_w = self.base_layer.weight
                if (
                    (drop_p == 0.0 or not self.training)
                    and not base_w.requires_grad
                    and self.base_layer.bias is None
                    and getattr(lora_a, "bias", None) is None
                    and getattr(lora_b, "bias", None) is None
                    and not hasattr(base_w, "_local_tensor")
                    and not hasattr(lora_a.weight, "_local_tensor")
                    and not hasattr(lora_b.weight, "_local_tensor")
                    and x.dtype == base_w.dtype == lora_a.weight.dtype == lora_b.weight.dtype
                ):
                    return _FusedLoraLinearFn.apply(
                        x, base_w, lora_a.weight, lora_b.weight, float(self.scaling[adapter])
                    )
        return orig_forward(x, *args, **kwargs)

    mod.forward = types.MethodType(fused_forward, mod)
    mod._halo_fused_lora_installed = True
    return True


# ---------------------------------------------------------------------------
# 2. Stateless Regional `torch.compile` Helpers (compiled ONCE per unique shape, NO cudagraphs)
# ---------------------------------------------------------------------------

_INDUCTOR_OPTS = {"triton.cudagraphs": False}
_COMPILED_OPS: dict[str, Any] = {}


def _get_compiled_ops() -> dict[str, Any]:
    """Lazily build the shared stateless ``torch.compile`` kernels (no compile cost when disabled)."""
    if _COMPILED_OPS:
        return _COMPILED_OPS

    # Shared stateless functions are called across 48 effective layers with varying shapes,
    # dtypes (bf16/fp32), requires_grad (Layer 0 / checkpoint recompute), and block counts K.
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(
            torch._dynamo.config.accumulated_cache_size_limit, 256
        )

    def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
        x_f = x.float()
        norm = torch.linalg.vector_norm(x_f, dim=-1, keepdim=True)
        return (x_f * (threshold / (norm + _L2_CLIP_EPS)).clamp(max=1.0)).to(x.dtype)

    def _softcap(x: torch.Tensor, softcap: float) -> torch.Tensor:
        return torch.tanh(x / softcap) * softcap

    def _sigmoid_gate_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)

    def _sconv_mask_bsd(hidden_states: torch.Tensor, conv_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states.float()
        masked = residual * conv_mask[:, :, None].to(residual.dtype)
        return residual, masked

    def _sconv_post(out_bds: torch.Tensor, residual: torch.Tensor, denom: float, out_dtype: torch.dtype) -> torch.Tensor:
        return ((out_bds.transpose(1, 2) + residual) / denom).to(out_dtype)

    def _mlp_message_gate(
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        w_down: torch.Tensor,
        w_fg: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        h_f = hidden_states.float()
        m_f = message.float()
        h_dim = h_f.shape[-1]
        gate_in = torch.cat(
            [F.rms_norm(h_f, (h_dim,), None, eps), F.rms_norm(m_f, (h_dim,), None, eps)], dim=-1
        ).to(w_down.dtype)
        gate_h = F.linear(gate_in, w_down)
        if gate_h.dtype != w_fg.dtype:
            gate_h = gate_h.to(w_fg.dtype)
        fg_mg = F.linear(gate_h, w_fg).float()
        forget_gate, message_gate = fg_mg.chunk(2, dim=-1)
        return (1.0 - torch.tanh(forget_gate)) * h_f + torch.tanh(message_gate) * m_f

    def _qkv_message_gates_shared(
        hidden_states: torch.Tensor,
        qkv_messages: torch.Tensor,
        w_down_cat: torch.Tensor,
        w_fg_cat: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        b, s, h_dim = hidden_states.shape
        n = b * s
        h_f = hidden_states.float()
        m_f = qkv_messages.permute(2, 0, 1, 3).float()
        h_norm = F.rms_norm(h_f, (h_dim,), None, eps).to(w_down_cat.dtype)
        m_norm = F.rms_norm(m_f, (h_dim,), None, eps).to(w_down_cat.dtype)
        gate_in = torch.cat([h_norm.unsqueeze(0).expand(3, b, s, h_dim), m_norm], dim=-1).reshape(3, n, 2 * h_dim)
        gate_h = torch.bmm(gate_in, w_down_cat)
        if gate_h.dtype != w_fg_cat.dtype:
            gate_h = gate_h.to(w_fg_cat.dtype)
        fg_mg = torch.bmm(gate_h, w_fg_cat).float()
        forget_gate, message_gate = fg_mg.chunk(2, dim=-1)
        forget_gate = torch.tanh(forget_gate).view(3, b, s, h_dim)
        message_gate = torch.tanh(message_gate).view(3, b, s, h_dim)
        return (1.0 - forget_gate) * h_f.unsqueeze(0) + message_gate * m_f

    def _qkv_message_gates_distinct(
        qkv_hidden: torch.Tensor,
        qkv_messages: torch.Tensor,
        w_down_cat: torch.Tensor,
        w_fg_cat: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        _, b, s, h_dim = qkv_hidden.shape
        n = b * s
        h_f = qkv_hidden.float()
        m_f = qkv_messages.permute(2, 0, 1, 3).float()
        h_norm = F.rms_norm(h_f, (h_dim,), None, eps).to(w_down_cat.dtype)
        m_norm = F.rms_norm(m_f, (h_dim,), None, eps).to(w_down_cat.dtype)
        gate_in = torch.cat([h_norm, m_norm], dim=-1).reshape(3, n, 2 * h_dim)
        gate_h = torch.bmm(gate_in, w_down_cat)
        if gate_h.dtype != w_fg_cat.dtype:
            gate_h = gate_h.to(w_fg_cat.dtype)
        fg_mg = torch.bmm(gate_h, w_fg_cat).float()
        forget_gate, message_gate = fg_mg.chunk(2, dim=-1)
        forget_gate = torch.tanh(forget_gate).view(3, b, s, h_dim)
        message_gate = torch.tanh(message_gate).view(3, b, s, h_dim)
        return (1.0 - forget_gate) * h_f + message_gate * m_f

    def _dyn_sconv_body(
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor,
        w_proj: torch.Tensor,
        b_proj: torch.Tensor | None,
        static_weight: torch.Tensor,
        window_mask: torch.Tensor,
        num_heads: int,
        kernel_size: int,
        denom: float,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = F.linear(dynamic_input, w_proj, b_proj).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, num_heads, 1, kernel_size)
        weights = static_weight.float().T.view(num_heads, -1, kernel_size) + dynamic_weights
        weights = weights * window_mask
        residual = hidden_states.float()
        context = F.pad(residual.transpose(1, 2), (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / denom).to(hidden_states.dtype)

    def _dyn_sconv_body_masked(
        hidden_states: torch.Tensor,
        dynamic_input: torch.Tensor,
        w_proj: torch.Tensor,
        b_proj: torch.Tensor | None,
        static_weight: torch.Tensor,
        window_mask: torch.Tensor,
        conv_mask: torch.Tensor,
        num_heads: int,
        kernel_size: int,
        denom: float,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = F.linear(dynamic_input, w_proj, b_proj).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, num_heads, 1, kernel_size)
        weights = static_weight.float().T.view(num_heads, -1, kernel_size) + dynamic_weights
        weights = weights * window_mask
        residual = hidden_states.float()
        masked = residual * conv_mask[:, :, None].to(residual.dtype)
        context = F.pad(masked.transpose(1, 2), (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / denom).to(hidden_states.dtype)

    def _topk_router(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.float().reshape(-1, hidden_states.shape[-1])
        logits = F.linear(flat, weight.float())
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
        return logits, weights * routed_scaling_factor, indices

    def _message_attn_res_tensor(
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        num_loop_layers, num_msgs, hidden_size = query.shape
        stacked_states = F.rms_norm(stacked_states, (hidden_size,), None, eps)
        queries = query.float().reshape(num_loop_layers * num_msgs, hidden_size)
        weights = (stacked_states @ queries.T * (hidden_size**-0.5)).softmax(dim=-2)
        return (weights.transpose(-1, -2) @ stacked_states).view(
            *stacked_states.shape[:-2], num_loop_layers, num_msgs, hidden_size
        )

    raw_fns = {
        "l2_clip": _l2_clip,
        "softcap": _softcap,
        "sigmoid_gate_mul": _sigmoid_gate_mul,
        "sconv_mask_bsd": _sconv_mask_bsd,
        "sconv_post": _sconv_post,
        "mlp_message_gate": _mlp_message_gate,
        "qkv_message_gates_shared": _qkv_message_gates_shared,
        "qkv_message_gates_distinct": _qkv_message_gates_distinct,
        "dyn_sconv_body": _dyn_sconv_body,
        "dyn_sconv_body_masked": _dyn_sconv_body_masked,
        "topk_router": _topk_router,
        "message_attn_res_tensor": _message_attn_res_tensor,
    }
    for name, fn in raw_fns.items():
        _COMPILED_OPS[name] = torch.compile(
            fn, backend="inductor", fullgraph=True, dynamic=False, options=_INDUCTOR_OPTS
        )
    return _COMPILED_OPS


def install_inkling2_regional_optimizations(text_model: nn.Module) -> dict[str, int]:
    """Install fused ``addmm`` LoRA and stateless regional ``torch.compile`` on ``Inkling2LoopTextModel``."""
    counts = {"lora_addmm": 0, "regional_compile": 0}
    if getattr(text_model, "_halo_regional_opts_installed", False):
        return counts

    use_lora_addmm = os.environ.get("HALO_FUSED_LORA_ADDMM", "1") != "0"
    use_regional_compile = os.environ.get("HALO_REGIONAL_COMPILE", "1") != "0"

    ops = _get_compiled_ops() if use_regional_compile else None

    if use_regional_compile:
        try:
            from halo.models.families import inkling2 as ink2
            import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
        except Exception:
            ink2 = None
            inkling2_modeling = None
    else:
        ink2 = None
        inkling2_modeling = None

    # Patch the 2 stateless QKV fused gate functions + hoisted message_attn_res in inkling2 (once).
    if ops is not None and ink2 is not None and not getattr(ink2, "_halo_regional_qkv_compiled", False):
        orig_shared = ink2._fused_qkv_message_gates_shared
        orig_distinct = ink2._fused_qkv_message_gates_distinct
        orig_msg_all = ink2._message_attention_residual_all
        c_shared = ops["qkv_message_gates_shared"]
        c_distinct = ops["qkv_message_gates_distinct"]
        c_msg_tensor = ops["message_attn_res_tensor"]

        def _qkv_shared_dispatch(hidden_states, qkv_messages, w_down_cat, w_fg_cat, eps):
            if hidden_states.is_cuda and not torch.compiler.is_compiling():
                return c_shared(hidden_states, qkv_messages, w_down_cat, w_fg_cat, float(eps))
            return orig_shared(hidden_states, qkv_messages, w_down_cat, w_fg_cat, eps)

        def _qkv_distinct_dispatch(qkv_hidden, qkv_messages, w_down_cat, w_fg_cat, eps):
            if qkv_hidden.is_cuda and not torch.compiler.is_compiling():
                return c_distinct(qkv_hidden, qkv_messages, w_down_cat, w_fg_cat, float(eps))
            return orig_distinct(qkv_hidden, qkv_messages, w_down_cat, w_fg_cat, eps)

        def _msg_all_dispatch(self_mod, block_states, partial_block_states):
            if (
                partial_block_states.is_cuda
                and not torch.compiler.is_compiling()
                and not hasattr(self_mod.query, "_local_tensor")
            ):
                all_msgs = c_msg_tensor(block_states, partial_block_states, self_mod.query, float(self_mod.norm.eps))
                return list(all_msgs.unbind(-3))
            return orig_msg_all(self_mod, block_states, partial_block_states)

        ink2._fused_qkv_message_gates_shared = _qkv_shared_dispatch
        ink2._fused_qkv_message_gates_distinct = _qkv_distinct_dispatch
        ink2._message_attention_residual_all = _msg_all_dispatch
        ink2._halo_regional_qkv_compiled = True
        counts["regional_compile"] += 3

    for mod in text_model.modules():
        cls_name = type(mod).__name__

        # 1. Fused addmm PEFT LoRA Linear
        if use_lora_addmm and hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "base_layer"):
            if _wrap_lora_linear_fused(mod):
                counts["lora_addmm"] += 1
            continue

        if ops is None:
            continue

        # 2. Weighted RMSNorm (`Inkling2LoopRMSNorm`) -> direct fused `F.rms_norm` (zero Dynamo guards/compile!)
        if cls_name == "Inkling2LoopRMSNorm" and not getattr(mod, "_halo_compiled_wrapped", False):
            orig_fwd = mod.forward

            def _rms_fwd(self_m, hidden_states, _orig=orig_fwd):
                if hidden_states.is_cuda and not hasattr(self_m.weight, "_local_tensor"):
                    x_f = hidden_states.float()
                    return F.rms_norm(
                        x_f, (x_f.shape[-1],), self_m.weight.float(), float(self_m.variance_epsilon)
                    ).to(hidden_states.dtype)
                return _orig(hidden_states)

            mod.forward = types.MethodType(_rms_fwd, mod)
            mod._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 3. L2Clip (`Inkling2LoopL2Clip`)
        elif cls_name == "Inkling2LoopL2Clip" and not getattr(mod, "_halo_compiled_wrapped", False):
            orig_fwd = mod.forward
            c_l2 = ops["l2_clip"]

            def _l2_fwd(self_m, hidden_states, _orig=orig_fwd, _c=c_l2):
                if hidden_states.is_cuda and not torch.compiler.is_compiling():
                    return _c(hidden_states, float(self_m.threshold))
                return _orig(hidden_states)

            mod.forward = types.MethodType(_l2_fwd, mod)
            mod._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 4. Softcap (`Inkling2LoopSoftcap`)
        elif cls_name == "Inkling2LoopSoftcap" and not getattr(mod, "_halo_compiled_wrapped", False):
            orig_fwd = mod.forward
            c_sc = ops["softcap"]

            def _sc_fwd(self_m, hidden_states, _orig=orig_fwd, _c=c_sc):
                if hidden_states.is_cuda and not torch.compiler.is_compiling():
                    return _c(hidden_states, float(self_m.softcap))
                return _orig(hidden_states)

            mod.forward = types.MethodType(_sc_fwd, mod)
            mod._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 5. GatedOutputProjection (`Inkling2LoopGatedOutputProjection`)
        elif cls_name == "Inkling2LoopGatedOutputProjection" and not getattr(mod, "_halo_compiled_wrapped", False):
            orig_fwd = mod.forward
            c_gate = ops["sigmoid_gate_mul"]

            def _gop_fwd(self_m, attn_output, hidden_states, _orig=orig_fwd, _c=c_gate):
                if attn_output.is_cuda and not torch.compiler.is_compiling():
                    gate_logits = self_m.gate_proj(hidden_states)
                    gated = _c(attn_output, gate_logits)
                    return self_m.linear(gated)
                return _orig(attn_output, hidden_states)

            mod.forward = types.MethodType(_gop_fwd, mod)
            mod._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 6. MLP MessageGate (`Inkling2LoopMessageGate`)
        elif cls_name == "Inkling2LoopMessageGate" and ink2 is not None and not getattr(mod, "_halo_compiled_wrapped", False):
            orig_fwd = mod.forward
            c_mg = ops["mlp_message_gate"]

            def _mg_fwd(self_m, hidden_states, message, _orig=orig_fwd, _c=c_mg, _ink2=ink2):
                if (
                    hidden_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and _ink2._is_plain_frozen_linear(self_m.down_proj)
                ):
                    packed_fg = _ink2._get_single_gate_packed_fg(self_m)
                    if packed_fg is not None:
                        return _c(hidden_states, message, self_m.down_proj.weight, packed_fg, float(self_m.norm.eps))
                return _orig(hidden_states, message)

            mod.forward = types.MethodType(_mg_fwd, mod)
            mod._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 7. ShortConvolution (`Inkling2LoopShortConvolution`, zero-sync for ALL B >= 1 & padded conv_mask)
        elif (
            cls_name == "Inkling2LoopShortConvolution"
            and ink2 is not None
            and inkling2_modeling is not None
            and not getattr(mod, "_halo_compiled_wrapped", False)
        ):
            orig_fwd = mod.forward
            c_sconv_mask = ops["sconv_mask_bsd"]
            c_sconv_post = ops["sconv_post"]
            denom = math.sqrt(mod.conv_kernel_size + 1)

            def _sconv_fwd(
                self_m,
                hidden_states,
                dynamic_input=None,
                cache=None,
                conv_mask=None,
                cache_offset=0,
                _orig=orig_fwd,
                _c_mask=c_sconv_mask,
                _c=c_sconv_post,
                _denom=denom,
                _m=inkling2_modeling,
                **kwargs,
            ):
                if (
                    cache is None
                    and hidden_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and not hasattr(self_m.conv1d, "_hf_hook")
                ):
                    positions = getattr(self_m, "document_positions", None)
                    b_size, s_len = hidden_states.shape[0], hidden_states.shape[1]
                    if (
                        positions is not None
                        and positions.dim() == 2
                        and positions.shape[0] in (1, b_size)
                        and positions.shape[1] == s_len
                    ):
                        seq_idx = _batched_document_seq_idx(positions, b_size)
                        if conv_mask is None:
                            residual = hidden_states.float().contiguous()
                            x_bds = residual.transpose(1, 2)
                        else:
                            residual, masked_bsd = _c_mask(hidden_states, conv_mask)
                            if masked_bsd.stride(-1) != 1:
                                masked_bsd = masked_bsd.contiguous()
                            x_bds = masked_bsd.transpose(1, 2)
                        out = _m.causal_conv1d_fn(
                            x_bds,
                            self_m.conv1d.weight.squeeze(1),
                            self_m.conv1d.bias,
                            seq_idx=seq_idx,
                        )
                        return _c(out, residual, _denom, hidden_states.dtype)
                return _orig(
                    hidden_states,
                    dynamic_input,
                    cache=cache,
                    conv_mask=conv_mask,
                    cache_offset=cache_offset,
                    **kwargs,
                )

            mod.forward = types.MethodType(_sconv_fwd, mod)
            mod._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 8. DynamicShortConvolution (`Inkling2LoopDynamicShortConvolution`, zero-sync for ALL B >= 1 & padded conv_mask)
        elif (
            cls_name == "Inkling2LoopDynamicShortConvolution"
            and ink2 is not None
            and not getattr(mod, "_halo_compiled_wrapped", False)
        ):
            orig_fwd = mod.forward
            c_dyn = ops["dyn_sconv_body"]
            c_dyn_masked = ops["dyn_sconv_body_masked"]
            ks = int(mod.conv_kernel_size)
            nh = int(mod.num_heads)
            denom = math.sqrt(2 * ks + 1)

            def _dyn_fwd(
                self_m,
                hidden_states,
                dynamic_input,
                cache=None,
                conv_mask=None,
                cache_offset=0,
                _orig=orig_fwd,
                _c=c_dyn,
                _c_masked=c_dyn_masked,
                _ks=ks,
                _nh=nh,
                _denom=denom,
                **kwargs,
            ):
                if (
                    cache is None
                    and hidden_states.is_cuda
                    and not torch.compiler.is_compiling()
                    and type(self_m.weight_proj) is nn.Linear
                    and not hasattr(self_m.weight_proj.weight, "_local_tensor")
                    and not hasattr(self_m.static_weight, "_local_tensor")
                ):
                    positions = getattr(self_m, "document_positions", None)
                    b_size, s_len = hidden_states.shape[0], hidden_states.shape[1]
                    if (
                        positions is not None
                        and positions.dim() == 2
                        and positions.shape[0] in (1, b_size)
                        and positions.shape[1] == s_len
                    ):
                        wmask = _batched_conv_window_mask(positions, b_size, _ks)
                        if conv_mask is None:
                            return _c(
                                hidden_states,
                                dynamic_input,
                                self_m.weight_proj.weight,
                                self_m.weight_proj.bias,
                                self_m.static_weight,
                                wmask,
                                _nh,
                                _ks,
                                _denom,
                            )
                        return _c_masked(
                            hidden_states,
                            dynamic_input,
                            self_m.weight_proj.weight,
                            self_m.weight_proj.bias,
                            self_m.static_weight,
                            wmask,
                            conv_mask,
                            _nh,
                            _ks,
                            _denom,
                        )
                return _orig(
                    hidden_states,
                    dynamic_input,
                    cache=cache,
                    conv_mask=conv_mask,
                    cache_offset=cache_offset,
                    **kwargs,
                )

            mod.forward = types.MethodType(_dyn_fwd, mod)
            mod._halo_compiled_wrapped = True
            counts["regional_compile"] += 1

        # 9. TopKRouter (`Inkling2LoopTopKRouter`, sigmoid score_fn)
        elif cls_name == "Inkling2LoopTopKRouter" and not getattr(mod, "_halo_compiled_wrapped", False):
            if isinstance(getattr(mod, "score_fn", None), nn.Sigmoid):
                orig_fwd = mod.forward
                c_router = ops["topk_router"]
                top_k = int(mod.top_k)
                scale_f = float(mod.routed_scaling_factor)

                def _router_fwd(self_m, hidden_states, _orig=orig_fwd, _c=c_router, _tk=top_k, _sf=scale_f):
                    if (
                        hidden_states.is_cuda
                        and not torch.compiler.is_compiling()
                        and not hasattr(self_m.weight, "_local_tensor")
                    ):
                        return _c(hidden_states, self_m.weight, self_m.e_score_correction_bias, _tk, _sf)
                    return _orig(hidden_states)

                mod.forward = types.MethodType(_router_fwd, mod)
                mod._halo_compiled_wrapped = True
                counts["regional_compile"] += 1

    text_model._halo_regional_opts_installed = True
    if ops is not None and ink2 is not None and inkling2_modeling is not None:
        text_model._halo_batched_conv_zero_sync = True
    logger.info(
        f"✓ Installed Inkling2Loop regional optimizations: "
        f"{counts['lora_addmm']} fused addmm LoRAs, {counts['regional_compile']} stateless compiled regions"
    )
    return counts


# ---------------------------------------------------------------------------
# 3. Full 48L Decoder Static CUDA Graph Capture & Replay
# ---------------------------------------------------------------------------


def _build_graphed_autograd_fn(
    fwd_graph: torch.cuda.CUDAGraph,
    bwd_graph: torch.cuda.CUDAGraph,
    static_user_inputs: tuple[torch.Tensor, ...],
    static_out: torch.Tensor,
    static_grad_out: torch.Tensor,
    static_grads: tuple[torch.Tensor | None, ...],
    n_user_inputs: int,
    clone_grads: bool,
):
    class _GraphedDecoderFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *all_inputs: torch.Tensor) -> torch.Tensor:
            for i in range(n_user_inputs):
                src = all_inputs[i]
                dst = static_user_inputs[i]
                if dst.data_ptr() != src.data_ptr():
                    dst.copy_(src)
            fwd_graph.replay()
            return static_out.detach()

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_out: torch.Tensor):
            if static_grad_out.data_ptr() != grad_out.data_ptr():
                static_grad_out.copy_(grad_out)
            bwd_graph.replay()
            if clone_grads:
                return tuple(g.detach().clone() if g is not None else None for g in static_grads)
            return tuple(g.detach() if g is not None else None for g in static_grads)

    return _GraphedDecoderFn


class _CapturedEntry:
    __slots__ = (
        "fwd_graph",
        "bwd_graph",
        "static_user_inputs",
        "static_out",
        "static_grad_out",
        "static_grads",
        "trainable_params",
        "fn_cls",
    )

    def __init__(
        self,
        fwd_graph,
        bwd_graph,
        static_user_inputs,
        static_out,
        static_grad_out,
        static_grads,
        trainable_params,
        clone_grads: bool,
    ):
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.static_user_inputs = static_user_inputs
        self.static_out = static_out
        self.static_grad_out = static_grad_out
        self.static_grads = static_grads
        self.trainable_params = trainable_params
        self.fn_cls = _build_graphed_autograd_fn(
            fwd_graph,
            bwd_graph,
            static_user_inputs,
            static_out,
            static_grad_out,
            static_grads,
            len(static_user_inputs),
            clone_grads,
        )


def _find_inkling2_text_model(model: nn.Module) -> nn.Module | None:
    """Locate ``Inkling2LoopTextModel`` inside PEFT / conditional-generation wrappers."""
    for mod in model.modules():
        if type(mod).__name__ == "Inkling2LoopTextModel":
            return mod
    return None


def _layer_checkpoint_mask(text_model: nn.Module) -> tuple[bool, ...]:
    layers = getattr(text_model, "layers", None)
    if not layers:
        return (bool(getattr(text_model, "gradient_checkpointing", False)),)
    return tuple(bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers)


def _any_layer_checkpointed(text_model: nn.Module) -> bool:
    return any(_layer_checkpoint_mask(text_model))


def _is_memory_probe_active(text_model: nn.Module) -> bool:
    """True while ``StepMemoryProbe`` wraps any layer's ``_gradient_checkpointing_func`` (Step 2)."""
    for layer in getattr(text_model, "layers", ()):
        fn = getattr(layer, "_gradient_checkpointing_func", None)
        if fn is None:
            continue
        code = getattr(fn, "__code__", None)
        if code is not None and code.co_name == "measuring":
            return True
    return False


def _has_active_dropout(text_model: nn.Module) -> bool:
    """Check once whether any submodule has non-zero dropout (required to be False for ``preserve_rng_state=False``)."""
    cached = getattr(text_model, "_halo_has_active_dropout", None)
    if cached is not None:
        return bool(cached)
    has_drop = False
    for mod in text_model.modules():
        if isinstance(mod, nn.Dropout) and getattr(mod, "p", 0.0) > 0.0:
            has_drop = True
            break
        if float(getattr(mod, "attention_dropout", 0.0) or 0.0) > 0.0:
            has_drop = True
            break
    text_model._halo_has_active_dropout = has_drop
    return has_drop


@contextlib.contextmanager
def _graph_safe_checkpoint_context(text_model: nn.Module):
    """Temporarily swap checkpointed layers' ``_gradient_checkpointing_func`` to non-reentrant
    ``preserve_rng_state=False, determinism_check='none'`` (preserving any existing ``context_fn``
    such as Op-SAC and ``RecomputeScope``) so both ``fwd_graph`` and ``bwd_graph`` capture cleanly
    into ONE shared CUDA Graph pool via ``torch.autograd.grad``."""
    saved: list[tuple[nn.Module, Any]] = []
    try:
        try:
            from halo.models.gradient_checkpointing import scoped_checkpoint_func
        except Exception:
            scoped_checkpoint_func = None
        for layer in getattr(text_model, "layers", ()):
            if not bool(getattr(layer, "gradient_checkpointing", False)):
                continue
            orig_fn = getattr(layer, "_gradient_checkpointing_func", None)
            if orig_fn is None:
                continue
            saved.append((layer, orig_fn))
            inner = orig_fn
            while (wrapped := getattr(inner, "__wrapped__", None)) is not None:
                inner = wrapped
            kw = dict(getattr(inner, "keywords", {}) or {})
            ckpt_kwargs: dict[str, Any] = {
                "use_reentrant": False,
                "preserve_rng_state": False,
                "determinism_check": "none",
            }
            if kw.get("context_fn") is not None:
                ckpt_kwargs["context_fn"] = kw["context_fn"]
            new_fn: Any = functools.partial(torch.utils.checkpoint.checkpoint, **ckpt_kwargs)
            if scoped_checkpoint_func is not None:
                new_fn = scoped_checkpoint_func(new_fn)
            layer._gradient_checkpointing_func = new_fn
        yield
    finally:
        for layer, orig_fn in saved:
            layer._gradient_checkpointing_func = orig_fn


def _build_causal_mask_mapping(
    text_model: nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | dict | None,
    position_ids: torch.Tensor,
) -> dict[str, torch.Tensor | None]:
    """Precompute ``causal_mask_mapping`` OUTSIDE the CUDA graph.

    For ``inkling2_relative_flex`` with 2D masks:
      - ``attention_mask is None``: zero syncs, all ``None``.
      - ``B > 1``: passes the 2D ``[B, S]`` mask directly with **ZERO** ``attention_mask.all()``
        D2H syncs, so padded and unpadded batches share ONE static CUDA Graph key!
      - ``B == 1``: performs at most ONE ``attention_mask.all()`` check (instead of 3) so
        unpadded ``1024x1``/``2048x1`` keeps the zero-mask fast path.
    """
    if isinstance(attention_mask, dict):
        return attention_mask
    if attention_mask is None:
        return {"full_attention": None, "sliding_attention": None, "linear_attention": None}

    cfg = getattr(text_model, "config", None)
    attn_impl = getattr(cfg, "_attn_implementation", None)
    b_size, seq_len = inputs_embeds.shape[0], inputs_embeds.shape[1]
    if (
        attn_impl == "inkling2_relative_flex"
        and attention_mask.ndim == 2
        and attention_mask.shape[0] == b_size
        and attention_mask.shape[1] >= seq_len
    ):
        mask_2d = attention_mask[:, -seq_len:]
        if b_size == 1 and bool(torch.all(mask_2d == 1)):
            return {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        mask_2d = mask_2d.contiguous()
        return {"full_attention": mask_2d, "sliding_attention": mask_2d, "linear_attention": mask_2d}

    import transformers.models.inkling2_loop.modeling_inkling2_loop as m

    mask_kwargs = {
        "config": text_model.config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": None,
        "position_ids": position_ids,
    }
    return {
        "full_attention": m.create_causal_mask(**mask_kwargs),
        "sliding_attention": m.create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": m.create_recurrent_attention_mask(**mask_kwargs),
    }


def _seed_bgt1_nonpacked_cache(pos: torch.Tensor) -> None:
    """For ``B > 1`` non-packed batches when regional convs are off, pre-populate ``_RESTARTS_CACHE[pos] = False``
    so ``_layer_crossing_taps`` never runs ``positions_restart`` (D2H sync) inside graph capture."""
    try:
        from halo.models.families import inkling2 as ink2
    except Exception:
        return
    if hasattr(ink2, "_RESTARTS_CACHE") and hasattr(ink2, "_tensor_cache_set"):
        ink2._tensor_cache_set(ink2._RESTARTS_CACHE, pos, False)


def _clear_pos_caches(pos: torch.Tensor) -> None:
    """Drop capture-scoped Python dict references to graph-private-pool tensors derived from ``pos``."""
    clear_capture_bounds_cache()
    _clear_capture_batch_caches()
    try:
        from halo.models.families import inkling2 as ink2
    except Exception:
        return
    tid = id(pos)
    for attr in ("_SEQ_IDX_CACHE", "_CONV_WINDOW_MASK_CACHE", "_RESTARTS_CACHE", "_CROSSING_TAPS_CACHE"):
        tbl = getattr(ink2, attr, None)
        if isinstance(tbl, dict):
            tbl.pop(tid, None)


def install_inkling2_decoder_cuda_graphs(
    model: nn.Module,
    *,
    clone_grads: bool = False,
) -> bool:
    """Install regional optimizations + static-shape 48L decoder CUDA Graph capture on ``Inkling2LoopTextModel``."""
    if not is_sm120_gpu():
        return False

    text_model = _find_inkling2_text_model(model)
    if text_model is None:
        return False

    # Install fused addmm LoRA + regional stateless torch.compile even if CUDA graphs are toggled off.
    install_inkling2_regional_optimizations(text_model)

    if os.environ.get("HALO_DECODER_CUDA_GRAPHS", "1") == "0":
        return False
    if getattr(text_model, "_halo_cuda_graph_installed", False):
        return True

    orig_forward = text_model.forward
    # key -> int (eager warmup count) | _CapturedEntry | _FAILED
    _graph_cache: dict[tuple, Any] = {}
    _last_ckpt_mask: list[tuple[bool, ...] | None] = [None]

    def _release_captured_graphs() -> None:
        had_captured = any(isinstance(v, _CapturedEntry) for v in _graph_cache.values())
        _graph_cache.clear()
        clear_capture_bounds_cache()
        _clear_capture_batch_caches()
        if had_captured and torch.cuda.is_available():
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def _capture_entry(
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        full_mask: torch.Tensor | None,
        sliding_mask: torch.Tensor | None,
        linear_mask: torch.Tensor | None,
        seed_bgt1_nonpacked: bool,
        use_ckpt_graph: bool,
    ) -> _CapturedEntry:
        device = inputs_embeds.device
        trainable_params = tuple(p for p in text_model.parameters() if p.requires_grad)
        if not trainable_params:
            raise RuntimeError("No trainable parameters inside Inkling2LoopTextModel")

        # Release prior step's default-stream cached activation blocks BEFORE side-stream warmup so
        # side-stream allocations reuse device memory cleanly instead of double-reserving activation VRAM.
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

        # Separate warmup tensors so `s_pos` enters `torch.cuda.graph` completely fresh for
        # `_batched_document_seq_idx`, `_batched_conv_window_mask`, and `_capture_bounds_cache`.
        w_embeds = inputs_embeds.detach().clone().requires_grad_(inputs_embeds.requires_grad)
        w_pos = position_ids.detach().clone()
        if seed_bgt1_nonpacked:
            _seed_bgt1_nonpacked_cache(w_pos)
        w_full = full_mask.detach().clone() if full_mask is not None else None
        w_sliding = (
            w_full
            if sliding_mask is full_mask
            else (sliding_mask.detach().clone() if sliding_mask is not None else None)
        )
        w_linear = (
            w_full
            if linear_mask is full_mask
            else (
                w_sliding
                if linear_mask is sliding_mask
                else (linear_mask.detach().clone() if linear_mask is not None else None)
            )
        )
        w_mask_map = {"full_attention": w_full, "sliding_attention": w_sliding, "linear_attention": w_linear}
        w_grad_targets = ([w_embeds] if w_embeds.requires_grad else []) + list(trainable_params)

        autocast_enabled = torch.is_autocast_enabled("cuda")
        autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else torch.bfloat16
        ckpt_ctx = _graph_safe_checkpoint_context(text_model) if use_ckpt_graph else contextlib.nullcontext()

        # 1 side-stream warmup iteration to initialize side-stream cuBLAS/Triton handles without mutating p.grad.
        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        try:
            with (
                ckpt_ctx,
                torch.cuda.stream(side_stream),
                torch.amp.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype, cache_enabled=False),
            ):
                w_out = orig_forward(
                    input_ids=None,
                    attention_mask=w_mask_map,
                    position_ids=w_pos,
                    cache=None,
                    inputs_embeds=w_embeds,
                    use_cache=False,
                ).last_hidden_state
                w_grad_out = torch.zeros_like(w_out)
                _ = torch.autograd.grad(w_out, w_grad_targets, grad_outputs=w_grad_out, allow_unused=True)
                del w_out, w_grad_out, w_embeds, w_full, w_sliding, w_linear, w_mask_map, w_grad_targets
        finally:
            _clear_pos_caches(w_pos)
            del w_pos
        torch.cuda.current_stream(device).wait_stream(side_stream)
        torch.cuda.synchronize(device)
        # Return warmup activation blocks before reserving the private CUDA Graph pool.
        torch.cuda.empty_cache()

        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < _MIN_FREE_VRAM_BYTES:
            raise RuntimeError(
                f"Insufficient free VRAM after empty_cache ({free_bytes / 2**30:.1f} GiB < "
                f"{_MIN_FREE_VRAM_BYTES / 2**30:.1f} GiB)"
            )

        # Fresh static input tensors for capture (never seen during warmup).
        s_embeds = inputs_embeds.detach().clone().requires_grad_(inputs_embeds.requires_grad)
        s_pos = position_ids.detach().clone()
        if seed_bgt1_nonpacked:
            _seed_bgt1_nonpacked_cache(s_pos)
        static_user: list[torch.Tensor] = [s_embeds, s_pos]

        s_full = full_mask.detach().clone() if full_mask is not None else None
        if s_full is not None:
            static_user.append(s_full)
        if sliding_mask is full_mask:
            s_sliding = s_full
        elif sliding_mask is not None:
            s_sliding = sliding_mask.detach().clone()
            static_user.append(s_sliding)
        else:
            s_sliding = None

        if linear_mask is full_mask:
            s_linear = s_full
        elif linear_mask is sliding_mask:
            s_linear = s_sliding
        elif linear_mask is not None:
            s_linear = linear_mask.detach().clone()
            static_user.append(s_linear)
        else:
            s_linear = None

        static_mask_map = {
            "full_attention": s_full,
            "sliding_attention": s_sliding,
            "linear_attention": s_linear,
        }

        grad_targets: list[torch.Tensor] = []
        target_slots: list[int] = []
        for idx, t in enumerate(static_user):
            if t.requires_grad:
                grad_targets.append(t)
                target_slots.append(idx)
        param_offset = len(static_user)
        for idx, p in enumerate(trainable_params):
            grad_targets.append(p)
            target_slots.append(param_offset + idx)
        total_slots = len(static_user) + len(trainable_params)

        def _run_fwd() -> torch.Tensor:
            out = orig_forward(
                input_ids=None,
                attention_mask=static_mask_map,
                position_ids=s_pos,
                cache=None,
                inputs_embeds=s_embeds,
                use_cache=False,
            )
            return out.last_hidden_state

        pool = torch.cuda.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        capture_ckpt_ctx = _graph_safe_checkpoint_context(text_model) if use_ckpt_graph else contextlib.nullcontext()
        try:
            with (
                capture_ckpt_ctx,
                torch.amp.autocast("cuda", enabled=autocast_enabled, dtype=autocast_dtype, cache_enabled=False),
            ):
                with torch.cuda.graph(fwd_graph, pool=pool):
                    static_out = _run_fwd()

                static_out_detached = static_out.detach()
                static_grad_out = torch.zeros_like(static_out_detached)
                with torch.cuda.graph(bwd_graph, pool=pool):
                    raw_grads = torch.autograd.grad(
                        static_out, grad_targets, grad_outputs=static_grad_out, allow_unused=True
                    )
                # Drop autograd graph handle immediately so CheckpointFrames are released before headroom check.
                del static_out
        finally:
            # Drop all capture-scoped Python cache references so nothing holds graph-pool tensors outside the entry.
            _clear_pos_caches(s_pos)

        if use_ckpt_graph:
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            reserved_bytes = torch.cuda.memory_reserved(device)
            if reserved_bytes > int(total_bytes * _MAX_POST_CAPTURE_RESERVED_FRACTION):
                del fwd_graph, bwd_graph, raw_grads, static_out_detached, static_grad_out, static_user
                raise RuntimeError(
                    f"Checkpointed CUDA Graph reserved VRAM {reserved_bytes / 2**30:.2f} GiB exceeds "
                    f"{_MAX_POST_CAPTURE_RESERVED_FRACTION * 100:.0f}% safety ceiling "
                    f"({total_bytes / 2**30:.2f} GiB total)"
                )

        full_grads: list[torch.Tensor | None] = [None] * total_slots
        for slot, g in zip(target_slots, raw_grads, strict=True):
            full_grads[slot] = g

        return _CapturedEntry(
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            static_user_inputs=tuple(static_user),
            static_out=static_out_detached,
            static_grad_out=static_grad_out,
            static_grads=tuple(full_grads),
            trainable_params=trainable_params,
            clone_grads=clone_grads,
        )

    def graphed_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | dict | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        ckpt_mask = _layer_checkpoint_mask(self)
        any_ckpt = any(ckpt_mask)
        if _last_ckpt_mask[0] is not None and ckpt_mask != _last_ckpt_mask[0]:
            # Dynamic checkpointing plan changed (relaxed or re-tightened): release old graph pool immediately.
            _release_captured_graphs()
        _last_ckpt_mask[0] = ckpt_mask

        allow_ckpt_graph = (
            os.environ.get("HALO_DECODER_CUDA_GRAPHS_CKPT", "1") != "0" and not _has_active_dropout(self)
        )
        probe_active = _is_memory_probe_active(self)

        cfg = getattr(self, "config", None)
        eff_use_cache = bool(use_cache if use_cache is not None else getattr(cfg, "use_cache", False))
        eff_router_logits = bool(
            kwargs.get("output_router_logits")
            if kwargs.get("output_router_logits") is not None
            else getattr(cfg, "output_router_logits", False)
        )
        eff_attentions = bool(
            kwargs.get("output_attentions")
            if kwargs.get("output_attentions") is not None
            else getattr(cfg, "output_attentions", False)
        )
        eff_hidden_states = bool(
            kwargs.get("output_hidden_states")
            if kwargs.get("output_hidden_states") is not None
            else getattr(cfg, "output_hidden_states", False)
        )

        if (
            probe_active
            or (any_ckpt and not allow_ckpt_graph)
            or not self.training
            or not torch.is_grad_enabled()
            or cache is not None
            or kwargs.get("past_key_values") is not None
            or eff_use_cache
            or eff_router_logits
            or eff_attentions
            or eff_hidden_states
            or kwargs.get("return_dict", True) is False
            or torch.compiler.is_compiling()
            or (inputs_embeds is not None and not inputs_embeds.is_cuda)
            or (input_ids is not None and not input_ids.is_cuda)
        ):
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        # Preserve original `inputs_embeds` for eager fallback (reentrant checkpointing requires `requires_grad=True`
        # on a positional input), while detaching frozen leaf `inputs_embeds` for graph capture/replay (non-reentrant
        # or uncheckpointed) so Layer 0 skips wasted input-grad backprop.
        raw_inputs_embeds = inputs_embeds
        if inputs_embeds.is_leaf and inputs_embeds.grad_fn is None and inputs_embeds.requires_grad:
            graph_inputs_embeds = inputs_embeds.detach()
            if not any_ckpt:
                raw_inputs_embeds = graph_inputs_embeds
        else:
            graph_inputs_embeds = inputs_embeds

        pos_was_none = position_ids is None
        if pos_was_none:
            position_ids = torch.arange(graph_inputs_embeds.shape[1], device=graph_inputs_embeds.device).unsqueeze(0)

        # When batched zero-sync convs are installed, BOTH B == 1 and B > 1 compute document boundaries purely on GPU
        # with ZERO `positions_restart` D2H syncs. Only fall back to the host restart check if regional convs are off.
        batched_conv_zero_sync = bool(getattr(self, "_halo_batched_conv_zero_sync", False))
        b_is_one = graph_inputs_embeds.shape[0] == 1 and position_ids.shape[0] == 1
        seed_bgt1_nonpacked = False
        if not b_is_one and not batched_conv_zero_sync:
            if not pos_was_none:
                from halo.models.segment_markers import positions_restart

                if bool(positions_restart(position_ids)):
                    return orig_forward(
                        input_ids=None,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        cache=None,
                        inputs_embeds=raw_inputs_embeds,
                        use_cache=False,
                        **kwargs,
                    )
            seed_bgt1_nonpacked = True

        mask_map = _build_causal_mask_mapping(self, graph_inputs_embeds, attention_mask, position_ids)
        full_mask = mask_map.get("full_attention")
        sliding_mask = mask_map.get("sliding_attention")
        linear_mask = mask_map.get("linear_attention")

        if getattr(self, "_forward_hooks", None) or getattr(self, "_forward_pre_hooks", None):
            return orig_forward(
                input_ids=None,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=raw_inputs_embeds,
                use_cache=False,
                **kwargs,
            )

        key = (
            tuple(graph_inputs_embeds.shape),
            graph_inputs_embeds.dtype,
            bool(graph_inputs_embeds.requires_grad),
            tuple(position_ids.shape),
            position_ids.dtype,
            seed_bgt1_nonpacked,
            ckpt_mask,
            tuple(full_mask.shape) if full_mask is not None else None,
            sliding_mask is full_mask,
            tuple(sliding_mask.shape) if sliding_mask is not None else None,
            linear_mask is full_mask,
            linear_mask is sliding_mask,
            tuple(linear_mask.shape) if linear_mask is not None else None,
        )

        entry = _graph_cache.get(key)
        if entry is _FAILED:
            return orig_forward(
                input_ids=None,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=raw_inputs_embeds,
                use_cache=False,
                **kwargs,
            )

        # First step for a given (shape, ckpt_mask): run 1 eager warmup step to compile kernels & caches.
        if entry is None:
            if len(_graph_cache) >= _MAX_CACHED_SHAPES:
                return orig_forward(
                    input_ids=None,
                    attention_mask=mask_map,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=raw_inputs_embeds,
                    use_cache=False,
                    **kwargs,
                )
            _graph_cache[key] = 1
            return orig_forward(
                input_ids=None,
                attention_mask=mask_map,
                position_ids=position_ids,
                cache=None,
                inputs_embeds=raw_inputs_embeds,
                use_cache=False,
                **kwargs,
            )

        # Second step for this (shape, ckpt_mask): capture fwd + bwd CUDA Graphs!
        if isinstance(entry, int):
            try:
                entry = _capture_entry(
                    graph_inputs_embeds,
                    position_ids,
                    full_mask,
                    sliding_mask,
                    linear_mask,
                    seed_bgt1_nonpacked,
                    use_ckpt_graph=any_ckpt,
                )
                _graph_cache[key] = entry
                ckpt_phys = sum(ckpt_mask)
                logger.info(
                    f"✓ Captured 48L Inkling2LoopTextModel CUDA Graph for shape={tuple(graph_inputs_embeds.shape)} "
                    f"(ckpt_phys={ckpt_phys}/{len(ckpt_mask)}, {len(entry.trainable_params)} trainable params, "
                    f"clone_grads={clone_grads})"
                )
            except Exception as exc:
                logger.warning(
                    f"Inkling2LoopTextModel CUDA Graph capture skipped for shape={tuple(graph_inputs_embeds.shape)} "
                    f"(ckpt_phys={sum(ckpt_mask)}/{len(ckpt_mask)}, falling back to eager): "
                    f"{type(exc).__name__}: {exc}"
                )
                _graph_cache[key] = _FAILED
                clear_capture_bounds_cache()
                _clear_capture_batch_caches()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                return orig_forward(
                    input_ids=None,
                    attention_mask=mask_map,
                    position_ids=position_ids,
                    cache=None,
                    inputs_embeds=raw_inputs_embeds,
                    use_cache=False,
                    **kwargs,
                )

        live_user: list[torch.Tensor] = [graph_inputs_embeds, position_ids]
        if full_mask is not None:
            live_user.append(full_mask)
        if sliding_mask is not None and sliding_mask is not full_mask:
            live_user.append(sliding_mask)
        if linear_mask is not None and linear_mask is not full_mask and linear_mask is not sliding_mask:
            live_user.append(linear_mask)

        from transformers.modeling_outputs import MoeModelOutputWithPast

        last_hidden = entry.fn_cls.apply(*live_user, *entry.trainable_params)
        return MoeModelOutputWithPast(last_hidden_state=last_hidden, cache=None)

    text_model.forward = types.MethodType(graphed_forward, text_model)
    text_model._halo_cuda_graph_installed = True
    return True
