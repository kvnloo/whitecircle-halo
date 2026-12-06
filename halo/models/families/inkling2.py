"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, fused unweighted RMSNorm, fused Triton block attention residuals, hoisted single-GEMM message
attention residuals, fused batched Q/K/V message gates, the compact relative logits ``inkling2_relative_flex`` reads,
and short convolutions using native ``causal_conv1d_fn(..., seq_idx=...)`` on CUDA (zero D2H syncs / CUDA-Graph safe)."""

from __future__ import annotations

import contextlib
import functools
import math
import threading
import weakref
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl

from halo.env import (
    env_flag,
    fused_msg_gate_min_tokens,
    fused_qkv_post_min_tokens,
    inkling_dense_fwd_nvfp4_mode,
    inkling_router_lora_opt_enabled,
    softcap_ce_amax_opt_enabled,
)
from halo.kernels.inkling2_qkv_post_fuse import (
    fused_dyn_short_conv_norm_bwd,
    fused_dyn_short_conv_norm_fwd,
    fused_qrs_post_bwd,
    fused_qrs_post_fwd,
    fused_short_conv_norm_bwd,
    fused_short_conv_norm_fwd,
)
from halo.kernels.inkling2_vertical_fuse import clear_bar_defer_pending, fused_block_attn_res_rmsnorm
from halo.kernels.logprobs import lookup_cpu_precompacted_labels, lookup_cpu_scalar_shadow
from halo.kernels.lorafusion_attn import (
    fused_lora_da_dx_sigmoid_bwd,
    fused_lora_fwd_b_add_inplace_packed,
)
from halo.kernels.sm120_nvfp4_dense import (
    DenseFwdCallSite,
    _ensure_sr_seed_counter,
    dense_lowp_mm_bwd,
    dense_lowp_mm_bwd_mxfp8_prequant,
    dense_lowp_mm_bwd_nvfp4_prequant,
    dense_lowp_mm_fwd,
    get_lm_head_bf16_padded_weight,
    get_lm_head_lowp_weight_pair,
)
from halo.kernels.sm120_nvfp4_grouped_mm import (
    _e4m3_ceil_positive,
    _pack_e2m1x2,
    _sr_e2m1_f32,
)
from halo.models.activation_compression import (
    activation_compression_context,
    register_static_tensor,
    resolve_compression_mode,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.attention.inkling2_relative_triton import FactoredPositionBias, can_use_factored_position_bias
from halo.models.families.inkling2_exact_adjoints import (
    _get_frozen_short_conv_weights,
    apply_compact_dynamic_short_conv,
    apply_frozen_short_conv,
    apply_mixed_dtype_rms_norm,
    apply_output_reused_l2_clip,
    apply_output_reused_unweighted_rms_norm,
)
from halo.models.families.inkling2_simplex_msg import (
    SimplexLayerGateWeights,
    SimplexPassWeights,
    apply_simplex_mlp_gate,
    apply_simplex_mlp_gate_rmsnorm,
    apply_simplex_qkv_gates,
    apply_simplex_qkv_gates_rmsnorm,
    get_simplex_pass_weights,
    prepare_simplex_messages_all,
    unpack_simplex_layer_messages,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.loops import call_ordinal, layer_passes, pass_of_cache_offset
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_multi_rank_run

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
_FUSED_BLOCK_RES_ENABLED = env_flag("HALO_FUSED_BLOCK_RES", True)
_FUSED_BLOCK_RES_MIN_TOKENS = 2048
_FUSED_L2_CLIP_ENABLED = env_flag("HALO_FUSED_L2_CLIP", True)
_FUSED_MSG_GATE_ENABLED = env_flag("HALO_FUSED_MSG_GATE", True)
_FUSED_SIGMOID_GATE_ENABLED = env_flag("HALO_FUSED_SIGMOID_GATE", True)
_PACKED_ATTN_PROJS_ENABLED = env_flag("HALO_PACKED_ATTN_PROJS", True)
_COMPACTED_FP32_CE_ENABLED = env_flag("HALO_COMPACTED_FP32_CE", True)
_COMPACTED_CE_CHUNK_ROWS = 1024
_L2_CLIP_EPS = 1e-6
_LOSS_ONLY_KWARGS = ("return_token_accuracy", "use_token_scaling", "num_items_in_batch", "ignore_index")
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Side-table caches keyed by tensor identity + weakref finalizer (WeakKeyDictionary calls Tensor.__eq__, and setattr on
# Tensors triggers TorchDynamo graph breaks).
_crossing_taps_cache: dict[int, tuple[weakref.ref[torch.Tensor], dict[int, tuple[tuple[int, torch.Tensor], ...]]]] = {}
_restarts_cache: dict[int, tuple[weakref.ref[torch.Tensor], bool]] = {}
_seq_idx_cache: dict[int, tuple[weakref.ref[torch.Tensor], dict[tuple[int, int, int], torch.Tensor]]] = {}
_conv_window_mask_cache: dict[
    int, tuple[weakref.ref[torch.Tensor], dict[tuple[int, int, int, int], torch.Tensor]]
] = {}
_model_local = threading.local()
# Set True only in CPU TRITON_INTERPRET tests so normal CPU tests stay on pure PyTorch.
_simplex_allow_cpu = False


def _dead_slot0_active() -> bool:
    return bool(getattr(_model_local, "dead_slot0", False))


def _layer_uses_reentrant_ckpt(layer: nn.Module) -> bool:
    if not (getattr(layer, "gradient_checkpointing", False) and layer.training and torch.is_grad_enabled()):
        return False
    fn = getattr(layer, "_gradient_checkpointing_func", None)
    if fn is None:
        return False
    inner = fn
    while (wrapped := getattr(inner, "__wrapped__", None)) is not None:
        inner = wrapped
    kw = getattr(inner, "keywords", None) or {}
    return kw.get("use_reentrant", True) is not False


def _layer_may_checkpoint(layer: nn.Module) -> bool:
    """True if ``layer`` may run inside ``torch.utils.checkpoint`` on any pass (gates inter-layer serial chaining)."""
    if not (getattr(layer, "gradient_checkpointing", False) and layer.training):
        return False
    mask = getattr(layer, "_halo_ckpt_pass_mask", None)
    return mask is None or any(mask)


def _bs_chain_begin(layer: nn.Module, block_states: torch.Tensor) -> tuple[torch.Tensor, tuple | None]:
    """Return ``(chained_block_states, key)`` for inter-layer ``ACCUM_DBS`` chaining when uncheckpointed."""
    chain = getattr(_model_local, "bs_chain", None)
    if (
        chain is None
        or not torch.is_grad_enabled()
        or not block_states.requires_grad
        or block_states.shape[-2] <= 0
        or _layer_may_checkpoint(layer)
        or torch.compiler.is_compiling()
    ):
        return block_states, None
    key = (id(block_states), block_states.data_ptr(), tuple(block_states.shape))
    entry = chain.get(key)
    return (entry[1] if entry is not None else block_states), key


def _bs_chain_commit(key: tuple | None, orig_bs: torch.Tensor, next_bs: torch.Tensor) -> None:
    if key is None:
        return
    chain = getattr(_model_local, "bs_chain", None)
    if chain is not None:
        # Hold orig_bs strongly until forward exits so Python/CUDA never reuse id()/data_ptr() mid-pass.
        chain[key] = (orig_bs, next_bs)


def _u_chain_begin(
    layer: nn.Module, u0: torch.Tensor, u1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, tuple | None]:
    """Return ``(u0_cur, u1_cur, key)`` for inter-layer ``ACCUM_DU`` chaining when uncheckpointed."""
    chain = getattr(_model_local, "u_chain", None)
    if (
        chain is None
        or not torch.is_grad_enabled()
        or not (u0.requires_grad and u1.requires_grad)
        or _layer_may_checkpoint(layer)
        or torch.compiler.is_compiling()
    ):
        return u0, u1, None
    key = (id(u0), id(u1), u0.data_ptr(), u1.data_ptr())
    entry = chain.get(key)
    if entry is not None:
        return entry[2], entry[3], key
    return u0, u1, key


def _u_chain_commit(
    key: tuple | None, orig_u0: torch.Tensor, orig_u1: torch.Tensor, next_u0: torch.Tensor, next_u1: torch.Tensor
) -> None:
    if key is None:
        return
    chain = getattr(_model_local, "u_chain", None)
    if chain is not None:
        chain[key] = (orig_u0, orig_u1, next_u0, next_u1)


def _tensor_cache_get(cache: dict, tensor: torch.Tensor):
    entry = cache.get(id(tensor))
    if entry is not None and entry[0]() is tensor:
        return entry[1]
    return None


def _tensor_cache_set(cache: dict, tensor: torch.Tensor, value) -> None:
    tid = id(tensor)
    cache[tid] = (weakref.ref(tensor), value)
    weakref.finalize(tensor, cache.pop, tid, None)


# ---------------------------------------------------------------------------
# Fused Triton BlockAttentionResidual (eliminates torch.cat, magma_sgemmEx, gemv2, and FP32 stacked_states)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N", "K"])
def _block_attn_res_fwd_kernel(
    bs_ptr,
    ps_ptr,
    q_ptr,
    out_ptr,
    inv_rms_ptr,
    weights_ptr,
    logits_ptr,
    N,
    K,
    stride_bs_n,
    stride_bs_k,
    stride_ps_n,
    stride_q_row,
    stride_out_n,
    stride_out_q,
    stride_ir_n,
    stride_w_n,
    stride_w_m,
    eps,
    scale,
    H: tl.constexpr,
    Q_VAL: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    M = K + 1
    bs_row = bs_ptr + row * stride_bs_n
    ps_row = ps_ptr + row * stride_ps_n
    ir_row = inv_rms_ptr + row * stride_ir_n
    w_row = weights_ptr + row * stride_w_n
    a_row = logits_ptr + row * stride_w_n

    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    inv_r_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    a0_vec = tl.full((M_PAD,), -1e30, dtype=tl.float32)
    if Q_VAL == 3:
        a1_vec = tl.full((M_PAD,), -1e30, dtype=tl.float32)
        a2_vec = tl.full((M_PAD,), -1e30, dtype=tl.float32)

    # Pass 1: compute inv_rms[m] and query dot-products logits[m, q] in FP32 without torch.cat.
    # All per-block scalars stay in registers (ZERO global-memory RAW across warps); bs_row and ps_row use separate
    # loops so Triton never unifies mixed pointer dtypes (e.g. bf16 bs + fp32 ps).
    for m in range(K):
        src_ptr = bs_row + m * stride_bs_k
        sum_sq = tl.zeros((), dtype=tl.float32)
        dot0 = tl.zeros((), dtype=tl.float32)
        if Q_VAL == 3:
            dot1 = tl.zeros((), dtype=tl.float32)
            dot2 = tl.zeros((), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)
            q0 = tl.load(q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dot0 += tl.sum(x * q0, axis=0)
            if Q_VAL == 3:
                q1 = tl.load(q_ptr + stride_q_row + offs, mask=mask, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + 2 * stride_q_row + offs, mask=mask, other=0.0).to(tl.float32)
                dot1 += tl.sum(x * q1, axis=0)
                dot2 += tl.sum(x * q2, axis=0)
        inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(H)) + eps))
        is_m = m_offs == m
        inv_r_vec = tl.where(is_m, inv_r, inv_r_vec)
        a0_vec = tl.where(is_m, dot0 * inv_r * scale, a0_vec)
        if Q_VAL == 3:
            a1_vec = tl.where(is_m, dot1 * inv_r * scale, a1_vec)
            a2_vec = tl.where(is_m, dot2 * inv_r * scale, a2_vec)

    # Partial block states slot (index K).
    sum_sq = tl.zeros((), dtype=tl.float32)
    dot0 = tl.zeros((), dtype=tl.float32)
    if Q_VAL == 3:
        dot1 = tl.zeros((), dtype=tl.float32)
        dot2 = tl.zeros((), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(ps_row + offs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=0)
        q0 = tl.load(q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dot0 += tl.sum(x * q0, axis=0)
        if Q_VAL == 3:
            q1 = tl.load(q_ptr + stride_q_row + offs, mask=mask, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + 2 * stride_q_row + offs, mask=mask, other=0.0).to(tl.float32)
            dot1 += tl.sum(x * q1, axis=0)
            dot2 += tl.sum(x * q2, axis=0)
    inv_r_ps = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(H)) + eps))
    is_k = m_offs == K
    inv_r_vec = tl.where(is_k, inv_r_ps, inv_r_vec)
    a0_vec = tl.where(is_k, dot0 * inv_r_ps * scale, a0_vec)
    if Q_VAL == 3:
        a1_vec = tl.where(is_k, dot1 * inv_r_ps * scale, a1_vec)
        a2_vec = tl.where(is_k, dot2 * inv_r_ps * scale, a2_vec)

    # Softmax over m in [0, M) per query purely in registers; write inv_rms, weights, and logits ONCE for backward.
    a0_masked = tl.where(m_mask, a0_vec, -1e30)
    e0 = tl.where(m_mask, tl.exp(a0_masked - tl.max(a0_masked, axis=0)), 0.0)
    w0_vec = tl.div_rn(e0, tl.sum(e0, axis=0))
    c0_vec = w0_vec * inv_r_vec
    tl.store(ir_row + m_offs, inv_r_vec, mask=m_mask)
    tl.store(w_row + m_offs * stride_w_m + 0, w0_vec, mask=m_mask)
    tl.store(a_row + m_offs * stride_w_m + 0, a0_vec, mask=m_mask)
    if Q_VAL == 3:
        a1_masked = tl.where(m_mask, a1_vec, -1e30)
        e1 = tl.where(m_mask, tl.exp(a1_masked - tl.max(a1_masked, axis=0)), 0.0)
        w1_vec = tl.div_rn(e1, tl.sum(e1, axis=0))
        c1_vec = w1_vec * inv_r_vec
        tl.store(w_row + m_offs * stride_w_m + 1, w1_vec, mask=m_mask)
        tl.store(a_row + m_offs * stride_w_m + 1, a1_vec, mask=m_mask)

        a2_masked = tl.where(m_mask, a2_vec, -1e30)
        e2 = tl.where(m_mask, tl.exp(a2_masked - tl.max(a2_masked, axis=0)), 0.0)
        w2_vec = tl.div_rn(e2, tl.sum(e2, axis=0))
        c2_vec = w2_vec * inv_r_vec
        tl.store(w_row + m_offs * stride_w_m + 2, w2_vec, mask=m_mask)
        tl.store(a_row + m_offs * stride_w_m + 2, a2_vec, mask=m_mask)

    # Pass 2: weighted sum out[row, q, h] = sum_m w[m, q] * (x[m, h] * inv_rms[m]), m=0..K-1 then K.
    out_row = out_ptr + row * stride_out_n
    c0_ps = tl.sum(tl.where(is_k, c0_vec, 0.0), axis=0)
    if Q_VAL == 3:
        c1_ps = tl.sum(tl.where(is_k, c1_vec, 0.0), axis=0)
        c2_ps = tl.sum(tl.where(is_k, c2_vec, 0.0), axis=0)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if Q_VAL == 3:
            acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
            acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for m in range(K):
            src_ptr = bs_row + m * stride_bs_k
            x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            is_m = m_offs == m
            c0 = tl.sum(tl.where(is_m, c0_vec, 0.0), axis=0)
            acc0 += c0 * x
            if Q_VAL == 3:
                c1 = tl.sum(tl.where(is_m, c1_vec, 0.0), axis=0)
                c2 = tl.sum(tl.where(is_m, c2_vec, 0.0), axis=0)
                acc1 += c1 * x
                acc2 += c2 * x
        x_ps = tl.load(ps_row + offs, mask=mask, other=0.0).to(tl.float32)
        acc0 += c0_ps * x_ps
        tl.store(out_row + offs, acc0, mask=mask)
        if Q_VAL == 3:
            acc1 += c1_ps * x_ps
            acc2 += c2_ps * x_ps
            tl.store(out_row + stride_out_q + offs, acc1, mask=mask)
            tl.store(out_row + 2 * stride_out_q + offs, acc2, mask=mask)


@triton.jit(do_not_specialize=["N", "K"])
def _block_attn_res_bwd_kernel(
    bs_ptr,
    ps_ptr,
    q_ptr,
    dout_ptr,
    inv_rms_ptr,
    weights_ptr,
    logits_ptr,
    da_ptr,
    dbs_ptr,
    dps_ptr,
    N,
    K,
    stride_bs_n,
    stride_bs_k,
    stride_ps_n,
    stride_q_row,
    stride_dout_n,
    stride_dout_q,
    stride_ir_n,
    stride_w_n,
    stride_w_m,
    stride_dbs_n,
    stride_dbs_k,
    stride_dps_n,
    scale,
    H: tl.constexpr,
    Q_VAL: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    STORE_DA: tl.constexpr,
    COMPUTE_DBS: tl.constexpr,
    COMPUTE_DPS: tl.constexpr,
    SKIP_SLOT0: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    M = K + 1
    bs_row = bs_ptr + row * stride_bs_n
    ps_row = ps_ptr + row * stride_ps_n
    dout_row = dout_ptr + row * stride_dout_n
    ir_row = inv_rms_ptr + row * stride_ir_n
    w_row = weights_ptr + row * stride_w_n
    a_row = logits_ptr + row * stride_w_n
    da_row = da_ptr + row * stride_w_n
    dbs_row = dbs_ptr + row * stride_dbs_n
    dps_row = dps_ptr + row * stride_dps_n

    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    inv_r_vec = tl.load(ir_row + m_offs, mask=m_mask, other=0.0)
    w0_vec = tl.load(w_row + m_offs * stride_w_m + 0, mask=m_mask, other=0.0)
    dw0_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    if Q_VAL == 3:
        w1_vec = tl.load(w_row + m_offs * stride_w_m + 1, mask=m_mask, other=0.0)
        w2_vec = tl.load(w_row + m_offs * stride_w_m + 2, mask=m_mask, other=0.0)
        dw1_vec = tl.zeros((M_PAD,), dtype=tl.float32)
        dw2_vec = tl.zeros((M_PAD,), dtype=tl.float32)

    # Pass 1: dw[m, q] = inv_rms[m] * sum_h (dout[q, h] * x[m, h]), kept in registers.
    for m in range(K):
        src_ptr = bs_row + m * stride_bs_k
        is_m = m_offs == m
        inv_r = tl.sum(tl.where(is_m, inv_r_vec, 0.0), axis=0)
        dw0 = tl.zeros((), dtype=tl.float32)
        if Q_VAL == 3:
            dw1 = tl.zeros((), dtype=tl.float32)
            dw2 = tl.zeros((), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            do0 = tl.load(dout_row + offs, mask=mask, other=0.0).to(tl.float32)
            dw0 += tl.sum(x * do0, axis=0)
            if Q_VAL == 3:
                do1 = tl.load(dout_row + stride_dout_q + offs, mask=mask, other=0.0).to(tl.float32)
                do2 = tl.load(dout_row + 2 * stride_dout_q + offs, mask=mask, other=0.0).to(tl.float32)
                dw1 += tl.sum(x * do1, axis=0)
                dw2 += tl.sum(x * do2, axis=0)
        dw0_vec = tl.where(is_m, dw0 * inv_r, dw0_vec)
        if Q_VAL == 3:
            dw1_vec = tl.where(is_m, dw1 * inv_r, dw1_vec)
            dw2_vec = tl.where(is_m, dw2 * inv_r, dw2_vec)

    # Partial block states slot (index K).
    is_k = m_offs == K
    inv_r_ps = tl.sum(tl.where(is_k, inv_r_vec, 0.0), axis=0)
    dw0 = tl.zeros((), dtype=tl.float32)
    if Q_VAL == 3:
        dw1 = tl.zeros((), dtype=tl.float32)
        dw2 = tl.zeros((), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(ps_row + offs, mask=mask, other=0.0).to(tl.float32)
        do0 = tl.load(dout_row + offs, mask=mask, other=0.0).to(tl.float32)
        dw0 += tl.sum(x * do0, axis=0)
        if Q_VAL == 3:
            do1 = tl.load(dout_row + stride_dout_q + offs, mask=mask, other=0.0).to(tl.float32)
            do2 = tl.load(dout_row + 2 * stride_dout_q + offs, mask=mask, other=0.0).to(tl.float32)
            dw1 += tl.sum(x * do1, axis=0)
            dw2 += tl.sum(x * do2, axis=0)
    dw0_vec = tl.where(is_k, dw0 * inv_r_ps, dw0_vec)
    if Q_VAL == 3:
        dw1_vec = tl.where(is_k, dw1 * inv_r_ps, dw1_vec)
        dw2_vec = tl.where(is_k, dw2 * inv_r_ps, dw2_vec)

    # Exact algebraic elimination of dot_dy_x H-loop (Theorem 3):
    # c_m = (inv_r_m / H) * <dy_m, x_m> = (1 / H) * sum_q (w[m, q] * dw[m, q] + da[m, q] * a[m, q]).
    da0_vec = tl.where(m_mask, w0_vec * (dw0_vec - tl.sum(w0_vec * dw0_vec, axis=0)), 0.0)
    a0_vec = tl.load(a_row + m_offs * stride_w_m + 0, mask=m_mask, other=0.0)
    c_vec = w0_vec * dw0_vec + da0_vec * a0_vec
    if STORE_DA:
        tl.store(da_row + m_offs * stride_w_m + 0, da0_vec, mask=m_mask)
    if Q_VAL == 3:
        da1_vec = tl.where(m_mask, w1_vec * (dw1_vec - tl.sum(w1_vec * dw1_vec, axis=0)), 0.0)
        da2_vec = tl.where(m_mask, w2_vec * (dw2_vec - tl.sum(w2_vec * dw2_vec, axis=0)), 0.0)
        a1_vec = tl.load(a_row + m_offs * stride_w_m + 1, mask=m_mask, other=0.0)
        a2_vec = tl.load(a_row + m_offs * stride_w_m + 2, mask=m_mask, other=0.0)
        c_vec = c_vec + w1_vec * dw1_vec + da1_vec * a1_vec + w2_vec * dw2_vec + da2_vec * a2_vec
        if STORE_DA:
            tl.store(da_row + m_offs * stride_w_m + 1, da1_vec, mask=m_mask)
            tl.store(da_row + m_offs * stride_w_m + 2, da2_vec, mask=m_mask)
    beta_vec = (c_vec / H) * inv_r_vec * inv_r_vec

    # Pass 2a: single-pass RMSNorm backward into dbs[row, m, h] (zero-fills dead slot m=0 when SKIP_SLOT0).
    if COMPUTE_DBS:
        if SKIP_SLOT0:
            zero_tile = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                tl.store(dbs_row + offs, zero_tile, mask=offs < H)
        m_start = 1 if SKIP_SLOT0 else 0
        for m in range(m_start, K):
            src_ptr = bs_row + m * stride_bs_k
            dst_ptr = dbs_row + m * stride_dbs_k
            is_m = m_offs == m
            inv_r = tl.sum(tl.where(is_m, inv_r_vec, 0.0), axis=0)
            beta = tl.sum(tl.where(is_m, beta_vec, 0.0), axis=0)
            wm0 = tl.sum(tl.where(is_m, w0_vec, 0.0), axis=0)
            das0 = tl.sum(tl.where(is_m, da0_vec, 0.0), axis=0) * scale
            if Q_VAL == 3:
                wm1 = tl.sum(tl.where(is_m, w1_vec, 0.0), axis=0)
                das1 = tl.sum(tl.where(is_m, da1_vec, 0.0), axis=0) * scale
                wm2 = tl.sum(tl.where(is_m, w2_vec, 0.0), axis=0)
                das2 = tl.sum(tl.where(is_m, da2_vec, 0.0), axis=0) * scale
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                x = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                do0 = tl.load(dout_row + offs, mask=mask, other=0.0).to(tl.float32)
                q0 = tl.load(q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                dy = wm0 * do0 + das0 * q0
                if Q_VAL == 3:
                    do1 = tl.load(dout_row + stride_dout_q + offs, mask=mask, other=0.0).to(tl.float32)
                    q1 = tl.load(q_ptr + stride_q_row + offs, mask=mask, other=0.0).to(tl.float32)
                    do2 = tl.load(dout_row + 2 * stride_dout_q + offs, mask=mask, other=0.0).to(tl.float32)
                    q2 = tl.load(q_ptr + 2 * stride_q_row + offs, mask=mask, other=0.0).to(tl.float32)
                    dy = dy + wm1 * do1 + das1 * q1 + wm2 * do2 + das2 * q2
                dx = inv_r * dy - beta * x
                tl.store(dst_ptr + offs, dx, mask=mask)

    # Pass 2b: single-pass RMSNorm backward into dps[row, h] for m == K.
    if COMPUTE_DPS:
        beta_ps = tl.sum(tl.where(is_k, beta_vec, 0.0), axis=0)
        wm0 = tl.sum(tl.where(is_k, w0_vec, 0.0), axis=0)
        das0 = tl.sum(tl.where(is_k, da0_vec, 0.0), axis=0) * scale
        if Q_VAL == 3:
            wm1 = tl.sum(tl.where(is_k, w1_vec, 0.0), axis=0)
            das1 = tl.sum(tl.where(is_k, da1_vec, 0.0), axis=0) * scale
            wm2 = tl.sum(tl.where(is_k, w2_vec, 0.0), axis=0)
            das2 = tl.sum(tl.where(is_k, da2_vec, 0.0), axis=0) * scale
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(ps_row + offs, mask=mask, other=0.0).to(tl.float32)
            do0 = tl.load(dout_row + offs, mask=mask, other=0.0).to(tl.float32)
            q0 = tl.load(q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dy = wm0 * do0 + das0 * q0
            if Q_VAL == 3:
                do1 = tl.load(dout_row + stride_dout_q + offs, mask=mask, other=0.0).to(tl.float32)
                q1 = tl.load(q_ptr + stride_q_row + offs, mask=mask, other=0.0).to(tl.float32)
                do2 = tl.load(dout_row + 2 * stride_dout_q + offs, mask=mask, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + 2 * stride_q_row + offs, mask=mask, other=0.0).to(tl.float32)
                dy = dy + wm1 * do1 + das1 * q1 + wm2 * do2 + das2 * q2
            dx = inv_r_ps * dy - beta_ps * x
            tl.store(dps_row + offs, dx, mask=mask)


class _FusedBlockAttnRes(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
        skip_slot0: bool = False,
    ) -> torch.Tensor:
        orig_lead = partial.shape[:-1]
        H = partial.shape[-1]
        K = block_states.shape[-2]
        M = K + 1
        Q = queries.shape[0]
        N = partial.numel() // H

        bs = block_states.reshape(N, K, H)
        if bs.stride(-1) != 1:
            bs = bs.contiguous()
        ps = partial.reshape(N, H)
        if ps.stride(-1) != 1:
            ps = ps.contiguous()
        q = queries.float().contiguous()

        out = torch.empty((N, Q, H), device=partial.device, dtype=torch.float32)
        inv_rms = torch.empty((N, M), device=partial.device, dtype=torch.float32)
        weights = torch.empty((N, M, Q), device=partial.device, dtype=torch.float32)
        logits = torch.empty((N, M, Q), device=partial.device, dtype=torch.float32)

        m_pad = max(4, triton.next_power_of_2(M))
        block_h = 512 if H >= 512 else max(64, triton.next_power_of_2(H))
        scale = H**-0.5

        _block_attn_res_fwd_kernel[(N,)](
            bs,
            ps,
            q,
            out,
            inv_rms,
            weights,
            logits,
            N,
            K,
            bs.stride(0),
            bs.stride(1) if K > 0 else 0,
            ps.stride(0),
            q.stride(0),
            out.stride(0),
            out.stride(1),
            inv_rms.stride(0),
            weights.stride(0),
            weights.stride(1),
            eps,
            scale,
            H=H,
            Q_VAL=Q,
            M_PAD=m_pad,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(bs, ps, q, inv_rms, weights, logits)
        ctx.meta = (
            orig_lead,
            K,
            H,
            Q,
            m_pad,
            block_h,
            scale,
            block_states.dtype,
            partial.dtype,
            queries.dtype,
            bool(skip_slot0),
        )
        return out.view(*orig_lead, Q, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bs, ps, q, inv_rms, weights, logits = ctx.saved_tensors
        orig_lead, K, H, Q, m_pad, block_h, scale, bs_dtype, ps_dtype, q_dtype, skip_slot0 = ctx.meta
        N = ps.shape[0]
        M = K + 1

        need_dbs = ctx.needs_input_grad[0] and K > 0
        need_dps = ctx.needs_input_grad[1]
        need_dq = ctx.needs_input_grad[2]
        skip0 = bool(skip_slot0 and need_dbs)
        compute_dbs = need_dbs and (not skip0 or K > 1)

        dout = grad_out.reshape(N, Q, H).float().contiguous()
        da = torch.empty((N, M, Q), device=ps.device, dtype=torch.float32) if need_dq else weights
        dbs = torch.empty((N, K, H), device=ps.device, dtype=bs_dtype) if compute_dbs else bs
        dps = torch.empty((N, H), device=ps.device, dtype=ps_dtype) if need_dps else ps

        if compute_dbs or need_dps or need_dq:
            _block_attn_res_bwd_kernel[(N,)](
                bs,
                ps,
                q,
                dout,
                inv_rms,
                weights,
                logits,
                da,
                dbs,
                dps,
                N,
                K,
                bs.stride(0),
                bs.stride(1) if K > 0 else 0,
                ps.stride(0),
                q.stride(0),
                dout.stride(0),
                dout.stride(1),
                inv_rms.stride(0),
                weights.stride(0),
                weights.stride(1),
                dbs.stride(0) if compute_dbs else 0,
                dbs.stride(1) if (compute_dbs and K > 0) else 0,
                dps.stride(0) if need_dps else 0,
                scale,
                H=H,
                Q_VAL=Q,
                M_PAD=m_pad,
                BLOCK_H=block_h,
                STORE_DA=need_dq,
                COMPUTE_DBS=compute_dbs,
                COMPUTE_DPS=need_dps,
                SKIP_SLOT0=skip0,
                num_warps=4,
            )

        dq = None
        if need_dq:
            coeff = da * (inv_rms.unsqueeze(-1) * scale)  # [N, M, Q]
            dq_f = torch.einsum("nq,nh->qh", coeff[:, K, :], ps.float())
            if K > 0:
                dq_f = dq_f + torch.einsum("nmq,nmh->qh", coeff[:, :K, :], bs.float())
            dq = dq_f.to(q_dtype)

        dbs_out = (
            dbs.view(*orig_lead, K, H)
            if compute_dbs
            else (torch.zeros_like(bs).view(*orig_lead, K, H) if ctx.needs_input_grad[0] else None)
        )
        dps_out = dps.view(*orig_lead, H) if need_dps else None
        return dbs_out, dps_out, dq, None, None


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps)``: output-reused Triton adjoint during CUDA training, else ``F.rms_norm``."""
    if (
        _FUSED_L2_CLIP_ENABLED
        and hidden_states.is_cuda
        and hidden_states.dim() >= 2
        and torch.is_grad_enabled()
        and hidden_states.requires_grad
        and not torch.compiler.is_compiling()
    ):
        return apply_output_reused_unweighted_rms_norm(hidden_states, float(self.eps))
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)


@triton.jit(do_not_specialize=["N"])
def _scaled_l2_clip_fwd_kernel(
    x_ptr,
    s_ptr,
    out_ptr,
    norm_ptr,
    N,
    H_HEADS,
    stride_x_n,
    stride_s_h,
    threshold,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x_n + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        head = row % H_HEADS
        s = tl.load(s_ptr + head * stride_s_h + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * s
    else:
        y = x
    norm = tl.sqrt(tl.sum(y * y, axis=0))
    tl.store(norm_ptr + row, norm)
    factor = tl.minimum(threshold / (norm + 1e-6), 1.0)
    tl.store(out_ptr + row * D + offs, y * factor, mask=mask)


@triton.jit(do_not_specialize=["N"])
def _scaled_l2_clip_bwd_kernel(
    x_ptr,
    s_ptr,
    dout_ptr,
    norm_ptr,
    dx_ptr,
    dy_ptr,
    N,
    H_HEADS,
    stride_x_n,
    stride_s_h,
    stride_dout_n,
    threshold,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    STORE_DY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x_n + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + row * stride_dout_n + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        head = row % H_HEADS
        s = tl.load(s_ptr + head * stride_s_h + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * s
    else:
        s = 1.0
        y = x
    norm = tl.load(norm_ptr + row)
    denom = norm + 1e-6
    ratio = threshold / denom
    if ratio < 1.0:
        dot = tl.sum(dout * y, axis=0)
        dy = ratio * dout - (ratio * dot / (tl.maximum(norm, 1e-12) * denom)) * y
    else:
        dy = dout
    if STORE_DY:
        tl.store(dy_ptr + row * D + offs, dy, mask=mask)
    if HAS_SCALE:
        tl.store(dx_ptr + row * D + offs, dy * s, mask=mask)
    else:
        tl.store(dx_ptr + row * D + offs, dy, mask=mask)


class _FusedScaledL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
        orig_shape = hidden_states.shape
        D = orig_shape[-1]
        x2d = hidden_states.contiguous() if hidden_states.stride(-1) != 1 else hidden_states
        x2d = x2d.reshape(-1, D)
        N = x2d.shape[0]
        has_scale = scale is not None
        h_heads = scale.shape[0] if has_scale else 1
        s2d = scale.contiguous() if has_scale else x2d
        out = torch.empty((N, D), device=x2d.device, dtype=x2d.dtype)
        norms = torch.empty((N,), device=x2d.device, dtype=torch.float32)
        block_d = max(16, triton.next_power_of_2(D))
        _scaled_l2_clip_fwd_kernel[(N,)](
            x2d,
            s2d,
            out,
            norms,
            N,
            h_heads,
            x2d.stride(0),
            s2d.stride(0) if has_scale else 0,
            float(threshold),
            D=D,
            BLOCK_D=block_d,
            HAS_SCALE=has_scale,
            num_warps=2 if block_d <= 64 else 4,
        )
        ctx.save_for_backward(x2d, s2d if has_scale else torch.empty(0, device=x2d.device), norms)
        ctx.meta = (orig_shape, float(threshold), D, block_d, has_scale, h_heads, scale.dtype if has_scale else None)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, s2d, norms = ctx.saved_tensors
        orig_shape, threshold, D, block_d, has_scale, h_heads, s_dtype = ctx.meta
        N = x2d.shape[0]
        dout2d = grad_out.contiguous() if grad_out.stride(-1) != 1 else grad_out
        dout2d = dout2d.reshape(N, D)
        dx = torch.empty((N, D), device=x2d.device, dtype=x2d.dtype)
        need_ds = has_scale and ctx.needs_input_grad[1]
        dy_buf = torch.empty((N, D), device=x2d.device, dtype=torch.float32) if need_ds else dx
        _scaled_l2_clip_bwd_kernel[(N,)](
            x2d,
            s2d,
            dout2d,
            norms,
            dx,
            dy_buf,
            N,
            h_heads,
            x2d.stride(0),
            s2d.stride(0) if has_scale else 0,
            dout2d.stride(0),
            threshold,
            D=D,
            BLOCK_D=block_d,
            HAS_SCALE=has_scale,
            STORE_DY=need_ds,
            num_warps=2 if block_d <= 64 else 4,
        )
        ds = None
        if need_ds:
            ds = (dy_buf * x2d.float()).view(-1, h_heads, D).sum(dim=0).to(s_dtype)
        return dx.view(orig_shape), ds, None


def _l2_clip_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        _FUSED_L2_CLIP_ENABLED
        and hidden_states.is_cuda
        and hidden_states.dim() >= 2
        and hidden_states.shape[-1] <= 1024
        and not torch.compiler.is_compiling()
    ):
        return apply_output_reused_l2_clip(hidden_states, None, float(self.threshold))
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
    return (hidden_states * (self.threshold / (norm + _L2_CLIP_EPS)).clamp(max=1.0)).to(input_dtype)


def _scaled_l2_clip_forward(
    self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None
) -> torch.Tensor:
    if (
        _FUSED_L2_CLIP_ENABLED
        and hidden_states.is_cuda
        and hidden_states.dim() >= 2
        and hidden_states.shape[-2] == self.scale.shape[0]
        and hidden_states.shape[-1] == self.scale.shape[1]
        and hidden_states.shape[-1] <= 1024
        and not hasattr(self.scale, "_local_tensor")
        and not torch.compiler.is_compiling()
    ):
        if not self.scale.requires_grad:
            return apply_output_reused_l2_clip(hidden_states, self.scale, float(self.threshold))
        return _FusedScaledL2Clip.apply(hidden_states, self.scale, self.threshold)
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float() * self.scale.float()
    norm = torch.linalg.vector_norm(hidden_states, dim=-1, keepdim=True)
    return (hidden_states * (self.threshold / (norm + _L2_CLIP_EPS)).clamp(max=1.0)).to(input_dtype)


def _log_scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    if (
        _FUSED_L2_CLIP_ENABLED
        and hidden_states.is_cuda
        and hidden_states.dim() >= 2
        and hidden_states.shape[-2] == self.scale.shape[0]
        and hidden_states.shape[-1] == self.scale.shape[1]
        and hidden_states.shape[-1] <= 1024
        and not hasattr(self.scale, "_local_tensor")
        and not torch.compiler.is_compiling()
    ):
        if (
            not self.scale.requires_grad
            and hidden_states.dim() == 4
            and position_ids is not None
            and position_ids.dim() == 2
            and position_ids.shape[0] in (1, hidden_states.shape[0])
            and position_ids.shape[1] == hidden_states.shape[1]
        ):
            return apply_output_reused_l2_clip(
                hidden_states,
                self.scale,
                float(self.l2_clip.threshold),
                position_ids,
                float(self.log_scale.log_scaling_alpha),
                float(self.log_scale.log_scaling_n_floor),
            )
        hidden_states = _FusedScaledL2Clip.apply(hidden_states, self.scale, self.l2_clip.threshold)
        return self.log_scale(hidden_states, position_ids)
    input_dtype = hidden_states.dtype
    hidden_states = self.l2_clip(hidden_states.float() * self.scale.float()).to(input_dtype)
    return self.log_scale(hidden_states, position_ids)


# ---------------------------------------------------------------------------
# Fused Triton Sigmoid Gate (o_proj) & MessageGate Epilogue (exact FP32)
# ---------------------------------------------------------------------------


@triton.jit
def _pure_tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_fwd_kernel(x_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, x * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["M", "K", "stride_xm", "stride_gm", "stride_om"])
def _sigmoid_gate_2d_fwd_kernel(
    x_ptr,
    g_ptr,
    out_ptr,
    M,
    K,
    stride_xm,
    stride_gm,
    stride_om,
    BLOCK_K: tl.constexpr,
    ALIGNED_8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_off = tl.program_id(1).to(tl.int64) * BLOCK_K
    offs_k = tl.arange(0, BLOCK_K)
    k_lim = tl.multiple_of(K.to(tl.int64), 8) if ALIGNED_8 else K.to(tl.int64)
    k_mask = (k_off + offs_k.to(tl.int64)) < k_lim
    sxm = tl.multiple_of(stride_xm.to(tl.int64), 8) if ALIGNED_8 else stride_xm.to(tl.int64)
    sgm = tl.multiple_of(stride_gm.to(tl.int64), 8) if ALIGNED_8 else stride_gm.to(tl.int64)
    som = tl.multiple_of(stride_om.to(tl.int64), 8) if ALIGNED_8 else stride_om.to(tl.int64)
    x = tl.load((x_ptr + row * sxm + k_off) + offs_k, mask=k_mask, other=0.0).to(tl.float32)
    g = tl.load((g_ptr + row * sgm + k_off) + offs_k, mask=k_mask, other=0.0).to(tl.float32)
    tl.store((out_ptr + row * som + k_off) + offs_k, x * tl.sigmoid(g), mask=k_mask)


def _launch_sigmoid_gate_fwd(x: torch.Tensor, g: torch.Tensor, out: torch.Tensor) -> None:
    n_el = x.numel()
    if n_el == 0:
        return
    if x.is_contiguous() and g.is_contiguous() and out.is_contiguous():
        block = 1024
        _sigmoid_gate_fwd_kernel[(triton.cdiv(n_el, block),)](x, g, out, n_el, BLOCK=block, num_warps=4)
        return
    x_2d = x.reshape(-1, x.shape[-1])
    g_2d = g.reshape(-1, g.shape[-1])
    out_2d = out.reshape(-1, out.shape[-1])
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if g_2d.stride(-1) != 1:
        g_2d = g_2d.contiguous()
    m_rows, k_dim = x_2d.shape
    block_k = 1024
    aligned_8 = (
        (x_2d.data_ptr() % 16 == 0)
        and (g_2d.data_ptr() % 16 == 0)
        and (out_2d.data_ptr() % 16 == 0)
        and (x_2d.stride(0) % 8 == 0)
        and (g_2d.stride(0) % 8 == 0)
        and (out_2d.stride(0) % 8 == 0)
        and (k_dim % 8 == 0)
    )
    _sigmoid_gate_2d_fwd_kernel[(m_rows, triton.cdiv(k_dim, block_k))](
        x_2d,
        g_2d,
        out_2d,
        m_rows,
        k_dim,
        x_2d.stride(0),
        g_2d.stride(0),
        out_2d.stride(0),
        BLOCK_K=block_k,
        ALIGNED_8=aligned_8,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_bwd_kernel(x_ptr, g_ptr, dout_ptr, dx_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(dx_ptr + offs, dout * s, mask=mask)
    tl.store(dg_ptr + offs, dout * x * s * (1.0 - s), mask=mask)


class _FusedSigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        g_c = gate_logits.contiguous()
        out = torch.empty_like(x_c)
        n = x_c.numel()
        block = 1024
        _sigmoid_gate_fwd_kernel[(triton.cdiv(n, block),)](x_c, g_c, out, n, BLOCK=block, num_warps=4)
        ctx.save_for_backward(x_c, g_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        dout = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        n = x_c.numel()
        block = 1024
        _sigmoid_gate_bwd_kernel[(triton.cdiv(n, block),)](x_c, g_c, dout, dx, dg, n, BLOCK=block, num_warps=4)
        return dx, dg


def _sigmoid_gate_lora_fwd_raw_bf16(
    o_2d: torch.Tensor,
    g_2d: torch.Tensor,
    base_w: torch.Tensor,
    lora_a_w: torch.Tensor,
    lora_b_w: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, object | None]:
    """Default BF16 SigmoidGate + ``o_proj`` base & LoRA forward (never saves ``gated`` for backward)."""
    gated = torch.empty_like(o_2d)
    _launch_sigmoid_gate_fwd(o_2d, g_2d, gated)
    base_out = torch.mm(gated, base_w.t())
    h = torch.mm(gated, lora_a_w.t())
    out = base_out.addmm_(h, lora_b_w.t(), beta=1.0, alpha=scaling) if base_out.numel() > 0 else base_out
    return out, h, None


def _sigmoid_gate_lora_fwd_raw(
    o_2d: torch.Tensor,
    g_2d: torch.Tensor,
    base_w: torch.Tensor,
    lora_a_w: torch.Tensor,
    lora_b_w: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, object | None]:
    """Hook upgraded to M1a (single-read SigmoidGate + MXFP8 quant + LoRA-A) by ``cuda_graph_decoder``."""
    return _sigmoid_gate_lora_fwd_raw_bf16(o_2d, g_2d, base_w, lora_a_w, lora_b_w, scaling)


def _sigmoid_gate_lora_bwd_dx_base(
    dy_2d: torch.Tensor,
    base_w: torch.Tensor,
    op_wt_bwd: object | None,
) -> torch.Tensor:
    """Hook upgraded to MXFP8/lowp backward base GEMM by ``cuda_graph_decoder``."""
    del op_wt_bwd
    return torch.mm(dy_2d, base_w)


class _FusedSigmoidGateLoraLinearFn(torch.autograd.Function):
    """Vertical megafusion of ``SigmoidGate`` + ``o_proj`` frozen-base/LoRA linear (M1a Fwd + M1c Bwd).

    Never saves ``gated`` for backward (saving ``48 * N * 3072 * 2`` B VRAM) and writes ``d_ogate`` directly into
    a preallocated packed ``dy_all`` slice when ``pack_meta`` is provided, eliminating ``COPY_DOGATE``.
    """

    @staticmethod
    def forward(
        ctx,
        o: torch.Tensor,
        ogate: torch.Tensor,
        base_w: torch.Tensor,
        lora_a_w: torch.Tensor,
        lora_b_w: torch.Tensor,
        scaling: float,
        pack_meta: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        o_shape = o.shape
        k_dim = o_shape[-1]
        o_2d = o.reshape(-1, k_dim)
        if not o_2d.is_contiguous():
            o_2d = o_2d.contiguous()
        g_2d = ogate.reshape(-1, k_dim)
        if g_2d.stride(-1) != 1:
            g_2d = g_2d.contiguous()
        out_2d, h, op_wt_bwd = _sigmoid_gate_lora_fwd_raw(o_2d, g_2d, base_w, lora_a_w, lora_b_w, float(scaling))
        ctx.save_for_backward(o_2d, g_2d, h, base_w, lora_a_w, lora_b_w)
        ctx.meta = (o_shape, float(scaling), pack_meta)
        ctx.op_wt_bwd = op_wt_bwd
        return out_2d.reshape(*o_shape[:-1], base_w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        o_2d, g_2d, h, base_w, lora_a_w, lora_b_w = ctx.saved_tensors
        o_shape, scaling, pack_meta = ctx.meta
        dy = grad_out.reshape(-1, grad_out.shape[-1])
        if dy.stride(-1) != 1:
            dy = dy.contiguous()

        need_do = ctx.needs_input_grad[0]
        need_dg = ctx.needs_input_grad[1]
        need_da = ctx.needs_input_grad[3]
        need_db = ctx.needs_input_grad[4]

        d_lora_b = None
        do_out: torch.Tensor | None = None
        dg_out: torch.Tensor | None = None
        d_lora_a: torch.Tensor | None = None

        if need_db:
            if dy.shape[0] > 0:
                z1 = dy[:1, :1]
                d_lora_b = torch.addmm(z1.expand(lora_b_w.shape), dy.t(), h, beta=0.0, alpha=scaling)
            else:
                d_lora_b = torch.zeros_like(lora_b_w)

        if need_do or need_dg or need_da:
            d_h = torch.mm(dy, lora_b_w)
            dx_base = _sigmoid_gate_lora_bwd_dx_base(dy, base_w, ctx.op_wt_bwd) if (need_do or need_dg) else None
            dg_out_2d = None
            dg_packed_3d = None
            if need_dg and pack_meta is not None and len(o_shape) == 3 and o_2d.shape[0] > 0:
                w_tot, off_g = pack_meta
                b_sz, s_len, o_dim = o_shape
                dy_all_3d = torch.empty((b_sz, s_len, w_tot), device=o_2d.device, dtype=g_2d.dtype)
                dg_packed_3d = dy_all_3d[:, :, off_g : off_g + o_dim]
                dg_out_2d = dy_all_3d.view(b_sz * s_len, w_tot)[:, off_g : off_g + o_dim]

            do_2d, dg_2d, d_lora_a = fused_lora_da_dx_sigmoid_bwd(
                o_2d,
                g_2d,
                dx_base,
                d_h,
                lora_a_w,
                scaling,
                dg_out=dg_out_2d,
                compute_do=need_do,
                compute_dg=need_dg,
                compute_da=need_da,
            )
            if do_2d is not None:
                do_out = do_2d.reshape(o_shape)
            if dg_packed_3d is not None:
                dg_out = dg_packed_3d
            elif dg_2d is not None:
                dg_out = dg_2d.reshape(o_shape)

        return do_out, dg_out, None, d_lora_a, d_lora_b, None, None


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    gate_logits = self.gate_proj(hidden_states)
    if _FUSED_SIGMOID_GATE_ENABLED and attn_output.is_cuda and not torch.compiler.is_compiling():
        gated = _FusedSigmoidGate.apply(attn_output, gate_logits)
    else:
        gated = (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)
    return self.linear(gated)


@triton.jit(do_not_specialize=["N"])
def _msg_gate_epilogue_fwd_kernel(
    fg_mg_ptr,
    h_ptr,
    m_ptr,
    out_ptr,
    N,
    stride_fg_g,
    stride_fg_n,
    stride_h_g,
    stride_h_n,
    stride_m_g,
    stride_m_n,
    stride_out_g,
    stride_out_n,
    H: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    h_tile = tl.program_id(1).to(tl.int64)
    offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    if H_SHARED:
        h_val = tl.load(h_ptr + n * stride_h_n + offs, mask=mask, other=0.0).to(tl.float32)
    for g in tl.static_range(G):
        fg_base = fg_mg_ptr + g * stride_fg_g + n * stride_fg_n
        fg_raw = tl.load(fg_base + offs, mask=mask, other=0.0).to(tl.float32)
        mg_raw = tl.load(fg_base + H + offs, mask=mask, other=0.0).to(tl.float32)
        fg = _pure_tanh(fg_raw)
        mg = _pure_tanh(mg_raw)
        if not H_SHARED:
            h_val = tl.load(h_ptr + g * stride_h_g + n * stride_h_n + offs, mask=mask, other=0.0).to(tl.float32)
        m_val = tl.load(m_ptr + g * stride_m_g + n * stride_m_n + offs, mask=mask, other=0.0).to(tl.float32)
        out_val = (1.0 - fg) * h_val + mg * m_val
        tl.store(out_ptr + g * stride_out_g + n * stride_out_n + offs, out_val, mask=mask)


@triton.jit(do_not_specialize=["N"])
def _msg_gate_epilogue_bwd_kernel(
    fg_mg_ptr,
    h_ptr,
    m_ptr,
    dout_ptr,
    dfg_mg_ptr,
    dh_ptr,
    dm_ptr,
    N,
    stride_fg_g,
    stride_fg_n,
    stride_h_g,
    stride_h_n,
    stride_m_g,
    stride_m_n,
    stride_dout_g,
    stride_dout_n,
    stride_dfg_g,
    stride_dfg_n,
    stride_dh_g,
    stride_dh_n,
    stride_dm_g,
    stride_dm_n,
    H: tl.constexpr,
    G: tl.constexpr,
    H_SHARED: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    h_tile = tl.program_id(1).to(tl.int64)
    offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    if H_SHARED:
        h_val = tl.load(h_ptr + n * stride_h_n + offs, mask=mask, other=0.0).to(tl.float32)
        dh_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for g in tl.static_range(G):
        fg_base = fg_mg_ptr + g * stride_fg_g + n * stride_fg_n
        fg_raw = tl.load(fg_base + offs, mask=mask, other=0.0).to(tl.float32)
        mg_raw = tl.load(fg_base + H + offs, mask=mask, other=0.0).to(tl.float32)
        fg = _pure_tanh(fg_raw)
        mg = _pure_tanh(mg_raw)
        if not H_SHARED:
            h_val = tl.load(h_ptr + g * stride_h_g + n * stride_h_n + offs, mask=mask, other=0.0).to(tl.float32)
        m_val = tl.load(m_ptr + g * stride_m_g + n * stride_m_n + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + g * stride_dout_g + n * stride_dout_n + offs, mask=mask, other=0.0).to(tl.float32)

        dfg = (-dout * h_val) * (1.0 - fg * fg)
        dmg = (dout * m_val) * (1.0 - mg * mg)
        dfg_base = dfg_mg_ptr + g * stride_dfg_g + n * stride_dfg_n
        tl.store(dfg_base + offs, dfg, mask=mask)
        tl.store(dfg_base + H + offs, dmg, mask=mask)

        dh_g = dout * (1.0 - fg)
        if H_SHARED:
            dh_acc += dh_g
        else:
            tl.store(dh_ptr + g * stride_dh_g + n * stride_dh_n + offs, dh_g, mask=mask)
        tl.store(dm_ptr + g * stride_dm_g + n * stride_dm_n + offs, dout * mg, mask=mask)
    if H_SHARED:
        tl.store(dh_ptr + n * stride_dh_n + offs, dh_acc, mask=mask)


class _FusedMessageGateEpilogue(torch.autograd.Function):
    """Exact-FP32 ``(1 - tanh(fg)) * h + tanh(mg) * m`` over ``G in (1, 3)`` gate groups in 1 Triton kernel."""

    @staticmethod
    def forward(
        ctx, fg_mg: torch.Tensor, h: torch.Tensor, m: torch.Tensor, g_count: int, h_shared: bool
    ) -> torch.Tensor:
        H = h.shape[-1]
        # Canonical shapes: fg_mg [G, N, 2H], h ([N, H] if h_shared else [G, N, H]), m [G, N, H] (strided ok!).
        fg_c = fg_mg if fg_mg.stride(-1) == 1 else fg_mg.contiguous()
        h_c = h if h.stride(-1) == 1 else h.contiguous()
        m_c = m if m.stride(-1) == 1 else m.contiguous()
        N = fg_c.shape[1]
        out = torch.empty((g_count, N, H), device=fg_c.device, dtype=torch.float32)
        block_h = 512 if H >= 512 else max(64, triton.next_power_of_2(H))
        grid = (N, triton.cdiv(H, block_h))
        _msg_gate_epilogue_fwd_kernel[grid](
            fg_c,
            h_c,
            m_c,
            out,
            N,
            fg_c.stride(0),
            fg_c.stride(1),
            0 if h_shared else h_c.stride(0),
            h_c.stride(0) if h_shared else h_c.stride(1),
            m_c.stride(0),
            m_c.stride(1),
            out.stride(0),
            out.stride(1),
            H=H,
            G=g_count,
            H_SHARED=h_shared,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(fg_c, h_c, m_c)
        ctx.meta = (g_count, h_shared, H, block_h)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        fg_c, h_c, m_c = ctx.saved_tensors
        g_count, h_shared, H, block_h = ctx.meta
        N = fg_c.shape[1]
        dout = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dfg = torch.empty_like(fg_c)
        dh = torch.empty_like(h_c)
        dm = torch.empty((g_count, N, H), device=m_c.device, dtype=m_c.dtype)
        grid = (N, triton.cdiv(H, block_h))
        _msg_gate_epilogue_bwd_kernel[grid](
            fg_c,
            h_c,
            m_c,
            dout,
            dfg,
            dh,
            dm,
            N,
            fg_c.stride(0),
            fg_c.stride(1),
            0 if h_shared else h_c.stride(0),
            h_c.stride(0) if h_shared else h_c.stride(1),
            m_c.stride(0),
            m_c.stride(1),
            dout.stride(0),
            dout.stride(1),
            dfg.stride(0),
            dfg.stride(1),
            0 if h_shared else dh.stride(0),
            dh.stride(0) if h_shared else dh.stride(1),
            dm.stride(0),
            dm.stride(1),
            H=H,
            G=g_count,
            H_SHARED=h_shared,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return dfg, dh, dm, None, None


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


_INKLING2_RMSNORM_CLASSES = (
    inkling2_modeling.Inkling2RMSNorm,
    inkling2_loop_modeling.Inkling2LoopRMSNorm,
)
_bar_v1_allow_cpu = False


def _is_plain_rms_norm(module: nn.Module) -> bool:
    """True for Inkling-2 RMSNorm instances (including Liger/native rebranded subclasses) with standard Gemma math."""
    return (
        isinstance(module, _INKLING2_RMSNORM_CLASSES)
        and getattr(module, "with_scale", True)
        and getattr(module, "offset", 0.0) == 0.0
        and getattr(module, "weight", None) is not None
        and not hasattr(module.weight, "_local_tensor")
        and not hasattr(module, "_hf_hook")
        and not getattr(module, "_forward_hooks", None)
        and not getattr(module, "_forward_pre_hooks", None)
        and not getattr(module, "_backward_hooks", None)
        and not getattr(module, "_backward_pre_hooks", None)
    )


def _can_fuse_bar_v1(
    bar: nn.Module | None,
    block_states: torch.Tensor,
    partial: torch.Tensor,
    rms_norms: tuple[nn.Module, ...] | None = None,
    *,
    extra_blocks: int = 0,
) -> bool:
    if (
        not _FUSED_BLOCK_RES_ENABLED
        or bar is None
        or not (partial.is_cuda or _bar_v1_allow_cpu)
        or torch.compiler.is_compiling()
    ):
        return False
    if getattr(bar, "_forward_hooks", None) or getattr(bar, "_forward_pre_hooks", None):
        return False
    q = bar.query
    if hasattr(q, "_local_tensor"):
        return False
    h = partial.shape[-1]
    if h > 4096 or block_states.shape[-2] + 1 + extra_blocks > 32:
        return False
    num_q = q.numel() // h
    if num_q not in (1, 3):
        return False
    if rms_norms is not None:
        # From 2048 tokens on CUDA, the same floor as _apply_rms_norm_to_dtype; below it BAR and the RMSNorms stay separate kernels.
        if partial.is_cuda and (partial.numel() // h) < _FUSED_BLOCK_RES_MIN_TOKENS:
            return False
        if len(rms_norms) != num_q:
            return False
        eps0 = float(rms_norms[0].variance_epsilon)
        for ln in rms_norms:
            if not _is_plain_rms_norm(ln) or float(ln.variance_epsilon) != eps0:
                return False
    return True


def _get_qkv_stacked_ln_weight(layer: nn.Module) -> torch.Tensor:
    w_q = layer.q_input_layernorm.weight
    w_k = layer.k_input_layernorm.weight
    w_v = layer.v_input_layernorm.weight
    if w_q.requires_grad or w_k.requires_grad or w_v.requires_grad:
        return torch.stack((w_q, w_k, w_v), dim=0)
    key = (w_q.data_ptr(), w_k.data_ptr(), w_v.data_ptr(), w_q._version, w_k._version, w_v._version)
    cached = getattr(layer, "_halo_qkv_ln_weight_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    stacked = torch.stack((w_q, w_k, w_v), dim=0).contiguous()
    if not (w_q.is_cuda and torch.cuda.is_current_stream_capturing()):
        register_static_tensor(stacked)
        layer._halo_qkv_ln_weight_cache = (key, stacked)
    return stacked


def _bar_rmsnorm_q1(
    bar: nn.Module,
    ln: nn.Module,
    block_states: torch.Tensor,
    partial_a: torch.Tensor,
    partial_b: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    extra_block: torch.Tensor | None = None,
    chain_blocks: bool = False,
    chain_partial: bool = False,
):
    extra_n = 1 if extra_block is not None else 0
    ret_cb = bool(chain_blocks)
    ret_cp = bool(chain_partial and partial_b is None)
    if _can_fuse_bar_v1(bar, block_states, partial_a, (ln,), extra_blocks=extra_n):
        res = fused_block_attn_res_rmsnorm(
            block_states,
            partial_a,
            bar.query.view(1, -1),
            partial_b=partial_b,
            extra_block=extra_block,
            rms_weights=ln.weight,
            bar_eps=float(bar.norm.eps),
            rms_eps=float(ln.variance_epsilon),
            out_dtype=out_dtype,
            skip_slot0=_dead_slot0_active(),
            chain_blocks=ret_cb,
            chain_partial=ret_cp,
            squeeze_q1=True,
        )
        if not ret_cb and not ret_cp:
            if partial_b is not None:
                out, residual = res
                return out, residual
            return res
        if partial_b is not None:
            return res[0], res[1], *res[2:]
        return res[0], *res[1:]
    if extra_block is not None:
        if partial_b is None:
            if ret_cb:
                bar_out, block_states = _bar_fp32_q1_extra(
                    bar, block_states, extra_block, partial_a, chain_blocks=True
                )
            else:
                bar_out = _bar_fp32_q1_extra(bar, block_states, extra_block, partial_a)
            out_y = ln(bar_out).to(out_dtype)
            if not ret_cb and not ret_cp:
                return out_y
            tail = ([block_states] if ret_cb else []) + ([partial_a] if ret_cp else [])
            return out_y, *tail
        cat_bs = torch.cat([block_states, extra_block.unsqueeze(-2)], dim=-2)
        residual = partial_a.float() + partial_b.float()
        out_y = ln(bar(cat_bs, residual)[0]).to(out_dtype)
        return (out_y, residual, block_states) if ret_cb else (out_y, residual)
    if partial_b is not None:
        residual = partial_a.float() + partial_b.float()
        out_y = ln(bar(block_states, residual)[0]).to(out_dtype)
        return (out_y, residual, block_states) if ret_cb else (out_y, residual)
    out_y = ln(bar(block_states, partial_a)[0]).to(out_dtype)
    if not ret_cb and not ret_cp:
        return out_y
    tail = ([block_states] if ret_cb else []) + ([partial_a] if ret_cp else [])
    return out_y, *tail


def _bar_rmsnorm_q3(
    layer: nn.Module,
    block_states: torch.Tensor,
    partial_a: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    chain_blocks: bool = False,
    chain_partial: bool = False,
):
    norms = (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm)
    if _can_fuse_bar_v1(layer.attention_input, block_states, partial_a, norms):
        w_qkv = _get_qkv_stacked_ln_weight(layer)
        return fused_block_attn_res_rmsnorm(
            block_states,
            partial_a,
            layer.attention_input.query.view(3, -1),
            rms_weights=w_qkv,
            bar_eps=float(layer.attention_input.norm.eps),
            rms_eps=float(norms[0].variance_epsilon),
            out_dtype=out_dtype,
            skip_slot0=_dead_slot0_active(),
            q_first=True,
            return_tuple=True,
            chain_blocks=chain_blocks,
            chain_partial=chain_partial,
        )
    q_h, k_h, v_h = layer.attention_input(block_states, partial_a)
    base = (
        layer.q_input_layernorm(q_h).to(out_dtype),
        layer.k_input_layernorm(k_h).to(out_dtype),
        layer.v_input_layernorm(v_h).to(out_dtype),
    )
    if not chain_blocks and not chain_partial:
        return base
    tail = ([block_states] if chain_blocks else []) + ([partial_a] if chain_partial else [])
    return (*base, *tail)


def _bar_fp32_q1(
    bar: nn.Module,
    block_states: torch.Tensor,
    partial_a: torch.Tensor,
    *,
    chain_blocks: bool = False,
    chain_partial: bool = False,
):
    """Return ``[..., H]`` FP32 ``Q=1`` BlockAttnRes output with optional zero-copy ``(bs_next, pa_next)`` chaining."""
    if _can_fuse_bar_v1(bar, block_states, partial_a, None):
        res = fused_block_attn_res_rmsnorm(
            block_states,
            partial_a,
            bar.query.view(1, -1),
            bar_eps=float(bar.norm.eps),
            out_dtype=torch.float32,
            skip_slot0=_dead_slot0_active(),
            chain_blocks=chain_blocks,
            chain_partial=chain_partial,
            squeeze_q1=True,
        )
        if not chain_blocks and not chain_partial:
            return res
        return res[0], *res[1:]
    out = bar(block_states, partial_a)[0]
    if not chain_blocks and not chain_partial:
        return out
    tail = ([block_states] if chain_blocks else []) + ([partial_a] if chain_partial else [])
    return out, *tail


def _bar_fp32_q3_stacked(
    bar: nn.Module,
    block_states: torch.Tensor,
    partial_a: torch.Tensor,
    *,
    chain_blocks: bool = False,
    chain_partial: bool = False,
):
    """Return ``[3, ..., H]`` FP32 BlockAttnRes outputs directly with zero ``unbind`` / ``torch.stack`` copies."""
    if _can_fuse_bar_v1(bar, block_states, partial_a, None):
        return fused_block_attn_res_rmsnorm(
            block_states,
            partial_a,
            bar.query.view(3, -1),
            bar_eps=float(bar.norm.eps),
            out_dtype=torch.float32,
            skip_slot0=_dead_slot0_active(),
            q_first=True,
            chain_blocks=chain_blocks,
            chain_partial=chain_partial,
        )
    q_h, k_h, v_h = bar(block_states, partial_a)
    stacked = torch.stack((q_h, k_h, v_h), dim=0)
    if not chain_blocks and not chain_partial:
        return stacked
    tail = ([block_states] if chain_blocks else []) + ([partial_a] if chain_partial else [])
    return stacked, *tail


def _bar_fp32_q1_extra(
    bar: nn.Module,
    block_states: torch.Tensor,
    extra_block: torch.Tensor,
    partial_a: torch.Tensor,
    *,
    chain_blocks: bool = False,
):
    """Boundary ``mlp_input`` BlockAttnRes with inline ``extra_block`` slot ``K`` (eliminates ``torch.cat``)."""
    if _can_fuse_bar_v1(bar, block_states, partial_a, None, extra_blocks=1):
        res = fused_block_attn_res_rmsnorm(
            block_states,
            partial_a,
            bar.query.view(1, -1),
            extra_block=extra_block,
            bar_eps=float(bar.norm.eps),
            out_dtype=torch.float32,
            skip_slot0=_dead_slot0_active(),
            chain_blocks=chain_blocks,
            squeeze_q1=True,
        )
        if chain_blocks:
            return res[0], res[1]
        return res
    cat_bs = torch.cat([block_states, extra_block.unsqueeze(-2)], dim=-2)
    out = bar(cat_bs, partial_a)[0]
    return (out, block_states) if chain_blocks else out


def _bar_add_fp32(
    bar: nn.Module,
    block_states: torch.Tensor,
    partial_a: torch.Tensor,
    partial_b: torch.Tensor,
    *,
    chain_blocks: bool = False,
):
    if _can_fuse_bar_v1(bar, block_states, partial_a, None):
        res = fused_block_attn_res_rmsnorm(
            block_states,
            partial_a,
            bar.query.view(1, -1),
            partial_b=partial_b,
            rms_weights=None,
            bar_eps=float(bar.norm.eps),
            out_dtype=torch.float32,
            skip_slot0=_dead_slot0_active(),
            chain_blocks=chain_blocks,
            squeeze_q1=True,
        )
        if chain_blocks:
            return res[0], res[1], res[2]
        return res[0], res[1]
    residual = partial_a.float() + partial_b.float()
    out = bar(block_states, residual)[0]
    return (out, residual, block_states) if chain_blocks else (out, residual)


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states. Uses an exact-IEEE fused Triton kernel on CUDA across all
    sequence lengths (eliminating ``torch.cat``, ``magma_sgemmEx``, ``gemv2``, and FP32 ``stacked_states``) and falls
    back to plain matmuls on CPU or unsupported query/block counts."""
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    num_queries = queries.shape[0]
    num_blocks = block_states.shape[-2] + 1
    if (
        _FUSED_BLOCK_RES_ENABLED
        and (partial_block_states.is_cuda or _bar_v1_allow_cpu)
        and num_queries in (1, 3)
        and num_blocks <= 32
        and hidden_size <= 4096
        and not hasattr(queries, "_local_tensor")
        and not torch.compiler.is_compiling()
    ):
        if block_states.shape[-2] == 0 and not queries.requires_grad:
            normed = F.rms_norm(partial_block_states.float(), (hidden_size,), None, self.norm.eps)
            return (normed,) * num_queries
        if num_queries == 3:
            return fused_block_attn_res_rmsnorm(
                block_states,
                partial_block_states,
                queries,
                bar_eps=float(self.norm.eps),
                out_dtype=torch.float32,
                skip_slot0=_dead_slot0_active(),
                q_first=True,
                return_tuple=True,
            )
        out = fused_block_attn_res_rmsnorm(
            block_states,
            partial_block_states,
            queries,
            bar_eps=float(self.norm.eps),
            out_dtype=torch.float32,
            skip_slot0=_dead_slot0_active(),
            squeeze_q1=True,
        )
        return (out,)

    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    queries = queries.float()
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _is_plain_frozen_linear(module: nn.Module) -> bool:
    """Plain bias-free frozen ``nn.Linear`` (no PEFT adapter, no FSDP DTensor, no trainable weight)."""
    if type(module) is not nn.Linear or module.bias is not None:
        return False
    w = module.weight
    return not w.requires_grad and not hasattr(w, "_local_tensor")


def _get_single_gate_packed_fg(gate: nn.Module) -> torch.Tensor | None:
    """Cache concatenated ``[W_forget; W_message]`` for a frozen ``MessageGate`` (1 GEMM instead of 2)."""
    if not (_is_plain_frozen_linear(gate.forget_gate_proj) and _is_plain_frozen_linear(gate.message_gate_proj)):
        return None
    cached = getattr(gate, "_packed_fg_cache", None)
    if torch.compiler.is_compiling():
        return None if cached is None else cached[1]
    wf, wm = gate.forget_gate_proj.weight, gate.message_gate_proj.weight
    if wf.dtype != wm.dtype or wf.device != wm.device:
        return None
    key = (wf.data_ptr(), wm.data_ptr(), wf.dtype, wf.device)
    if cached is None or cached[0] != key:
        packed = torch.cat([wf.detach(), wm.detach()], dim=0).contiguous()
        register_static_tensor(packed)
        cached = (key, packed)
        gate._packed_fg_cache = cached
    return cached[1]


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    packed_fg = _get_single_gate_packed_fg(self)
    if packed_fg is not None:
        h_dim = hidden_states.shape[-1]
        h_norm = F.rms_norm(hidden_states.float(), (h_dim,), None, self.norm.eps).to(self.down_proj.weight.dtype)
        m_norm = F.rms_norm(message.float(), (h_dim,), None, self.norm.eps).to(self.down_proj.weight.dtype)
        gate_h = self.down_proj(torch.cat([h_norm, m_norm], dim=-1))
        if gate_h.dtype != packed_fg.dtype:
            gate_h = gate_h.to(packed_fg.dtype)
        fg_mg = F.linear(gate_h, packed_fg)
        if _FUSED_MSG_GATE_ENABLED and fg_mg.is_cuda and not torch.compiler.is_compiling():
            orig_lead = hidden_states.shape[:-1]
            out = _FusedMessageGateEpilogue.apply(
                fg_mg.reshape(1, -1, 2 * h_dim),
                hidden_states.reshape(1, -1, h_dim),
                message.reshape(1, -1, h_dim),
                1,
                False,
            )
            return out.view(*orig_lead, h_dim)
        forget_gate, message_gate = fg_mg.float().chunk(2, dim=-1)
        return (1.0 - torch.tanh(forget_gate)) * hidden_states.float() + torch.tanh(message_gate) * message.float()

    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _get_qkv_packed_gate_weights(layer: nn.Module) -> tuple[torch.Tensor, torch.Tensor, float] | None:
    """Cache stacked ``w_down [3, 2H, R]`` and ``w_fg [3, R, 2H]`` across ``q/k/v_message_gate`` when all three are
    frozen plain ``nn.Linear`` modules (no PEFT adapters, no FSDP DTensors)."""
    gates = (layer.q_message_gate, layer.k_message_gate, layer.v_message_gate)
    for g in gates:
        if not (
            _is_plain_frozen_linear(g.down_proj)
            and _is_plain_frozen_linear(g.forget_gate_proj)
            and _is_plain_frozen_linear(g.message_gate_proj)
        ):
            return None
    down_ws = tuple(g.down_proj.weight for g in gates)
    fg_ws = tuple(g.forget_gate_proj.weight for g in gates)
    mg_ws = tuple(g.message_gate_proj.weight for g in gates)
    down_dtype, down_dev = down_ws[0].dtype, down_ws[0].device
    fg_dtype, fg_dev = fg_ws[0].dtype, fg_ws[0].device
    if any(w.dtype != down_dtype or w.device != down_dev for w in down_ws):
        return None
    if any(w.dtype != fg_dtype or w.device != fg_dev for w in (*fg_ws, *mg_ws)):
        return None
    eps = gates[0].norm.eps
    if any(g.norm.eps != eps for g in gates):
        return None
    cached = getattr(layer, "_qkv_packed_gates_cache", None)
    if torch.compiler.is_compiling():
        return None if cached is None else cached[1]
    key = tuple(w.data_ptr() for w in (*down_ws, *fg_ws, *mg_ws)) + (down_dtype, down_dev, fg_dtype, fg_dev)
    if cached is None or cached[0] != key:
        w_down_cat = torch.stack([w.detach().T for w in down_ws], dim=0).contiguous()  # [3, 2H, R]
        w_fg_cat = torch.stack(
            [torch.cat([wf.detach().T, wm.detach().T], dim=-1) for wf, wm in zip(fg_ws, mg_ws, strict=True)], dim=0
        ).contiguous()  # [3, R, 2H]
        register_static_tensor(w_down_cat)
        register_static_tensor(w_fg_cat)
        cached = (key, (w_down_cat, w_fg_cat, eps))
        layer._qkv_packed_gates_cache = cached
    return cached[1]


def _fused_qkv_message_gates_shared(
    hidden_states: torch.Tensor,
    qkv_messages: torch.Tensor,
    w_down_cat: torch.Tensor,
    w_fg_cat: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact fused Q/K/V ``MessageGate`` for ``SlidingLoopDecoderLayer`` (shared ``hidden_states``)."""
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
    fg_mg = torch.bmm(gate_h, w_fg_cat)
    if _FUSED_MSG_GATE_ENABLED and fg_mg.is_cuda and not torch.compiler.is_compiling():
        # qkv_messages is [b, s, 3, h_dim]; reshape to [n, 3, h_dim] and transpose(0, 1) -> [3, n, h_dim] view (0 copy!).
        m_view = qkv_messages.reshape(n, 3, h_dim).transpose(0, 1)
        out = _FusedMessageGateEpilogue.apply(fg_mg, hidden_states.reshape(n, h_dim), m_view, 3, True)
        return out.view(3, b, s, h_dim)
    forget_gate, message_gate = fg_mg.float().chunk(2, dim=-1)
    forget_gate = torch.tanh(forget_gate).view(3, b, s, h_dim)
    message_gate = torch.tanh(message_gate).view(3, b, s, h_dim)
    return (1.0 - forget_gate) * h_f.unsqueeze(0) + message_gate * m_f


def _fused_qkv_message_gates_distinct(
    qkv_hidden: torch.Tensor,
    qkv_messages: torch.Tensor,
    w_down_cat: torch.Tensor,
    w_fg_cat: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact fused Q/K/V ``MessageGate`` for ``FullLoopDecoderLayer`` (distinct Q/K/V ``hidden_states``)."""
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
    fg_mg = torch.bmm(gate_h, w_fg_cat)
    if _FUSED_MSG_GATE_ENABLED and fg_mg.is_cuda and not torch.compiler.is_compiling():
        m_view = qkv_messages.reshape(n, 3, h_dim).transpose(0, 1)
        out = _FusedMessageGateEpilogue.apply(fg_mg, qkv_hidden.reshape(3, n, h_dim), m_view, 3, False)
        return out.view(3, b, s, h_dim)
    forget_gate, message_gate = fg_mg.float().chunk(2, dim=-1)
    forget_gate = torch.tanh(forget_gate).view(3, b, s, h_dim)
    message_gate = torch.tanh(message_gate).view(3, b, s, h_dim)
    return (1.0 - forget_gate) * h_f + message_gate * m_f


def _message_attention_residual_all(
    self, block_states: torch.Tensor, partial_block_states: torch.Tensor
) -> list[torch.Tensor]:
    """Compute all ``L`` looped layers' messages in one ``cat`` + one fp32 RMSNorm + one batched matmul per loop pass."""
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    num_loop_layers, num_msgs, hidden_size = self.query.shape
    queries = self.query.float().reshape(num_loop_layers * num_msgs, hidden_size)
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    all_messages = (weights.transpose(-1, -2) @ stacked_states).view(
        *stacked_states.shape[:-2], num_loop_layers, num_msgs, hidden_size
    )
    if all_messages.numel() >= 16_000_000:
        # Layer-major contiguous layout so COAT packs each layer's 288 MiB chunk independently and releases the full buffer.
        perm = (-3, *range(all_messages.ndim - 3), -2, -1)
        return list(all_messages.permute(*perm).contiguous().unbind(0))
    return list(all_messages.unbind(-3))


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: uses Theorem 1's 2-point simplex collapse when ``M_msg == 2`` (zero
    ``all_messages`` / ``gate_in`` / ``fg_mg``), else hoists ``cat`` + fp32 RMSNorm + matmul at ``loop_layer_idx == 0``."""
    num_loop_layers = self.query.shape[0]
    if not torch.compiler.is_compiling():
        simplex_ctx = getattr(_model_local, "simplex_ctx", None)
        if (
            simplex_ctx is not None
            and simplex_ctx[0] == id(self)
            and block_states.shape[-2] == 1
            and (partial_block_states.is_cuda or _simplex_allow_cpu)
        ):
            pack: SimplexPassWeights = simplex_ctx[1]
            reentrant_ckpt: bool = simplex_ctx[2]
            key = (id(block_states), id(partial_block_states))
            if loop_layer_idx == 0:
                slots = prepare_simplex_messages_all(
                    block_states, partial_block_states, pack, reentrant_ckpt=reentrant_ckpt
                )
                out = slots[0]
                if num_loop_layers > 1:
                    slots[0] = None
                    self._hoisted_message_cache = (key, slots)
                return out
            cache = getattr(self, "_hoisted_message_cache", None)
            if cache is not None and cache[0] == key:
                slots = cache[1]
                if 0 <= loop_layer_idx < len(slots) and slots[loop_layer_idx] is not None:
                    out = slots[loop_layer_idx]
                    slots[loop_layer_idx] = None
                    if loop_layer_idx == num_loop_layers - 1:
                        self._hoisted_message_cache = None
                    return out

    if num_loop_layers > 1 and not torch.compiler.is_compiling():
        key = (id(block_states), id(partial_block_states))
        if loop_layer_idx == 0:
            slots = _message_attention_residual_all(self, block_states, partial_block_states)
            out = slots[0]
            slots[0] = None
            self._hoisted_message_cache = (key, slots)
            return out
        cache = getattr(self, "_hoisted_message_cache", None)
        if cache is not None and cache[0] == key:
            slots = cache[1]
            if 0 <= loop_layer_idx < len(slots) and slots[loop_layer_idx] is not None:
                out = slots[loop_layer_idx]
                slots[loop_layer_idx] = None
                if loop_layer_idx == num_loop_layers - 1:
                    self._hoisted_message_cache = None
                return out

    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        if can_use_factored_position_bias(relative_states, self.proj):
            return FactoredPositionBias(relative_states, self.proj)
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _apply_rms_norm_to_dtype(norm_mod, hidden_states: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Exact mixed-dtype ``norm_mod(hidden_states).to(out_dtype)`` in one Triton pass when weight is frozen."""
    weight = getattr(norm_mod, "weight", None)
    n_tokens = (
        hidden_states.shape[-3] * hidden_states.shape[-2]
        if hidden_states.dim() >= 3
        else (hidden_states.shape[0] if hidden_states.dim() == 2 else 0)
    )
    if (
        _FUSED_L2_CLIP_ENABLED
        and hidden_states.is_cuda
        and hidden_states.dim() >= 2
        and n_tokens >= _FUSED_BLOCK_RES_MIN_TOKENS
        and weight is not None
        and not weight.requires_grad
        and not hasattr(weight, "_local_tensor")
        and not hasattr(norm_mod, "_hf_hook")
        and not torch.compiler.is_compiling()
    ):
        return apply_mixed_dtype_rms_norm(hidden_states, weight, float(norm_mod.variance_epsilon), out_dtype=out_dtype)
    return norm_mod(hidden_states).to(out_dtype)


def _apply_post_conv_with_residual(
    conv_mod,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    cache=None,
    conv_mask=None,
    **kwargs,
) -> torch.Tensor:
    """Fuse ``(residual + conv_mod(hidden_states)).to(out_dtype)`` into Theorem 2A's 0-save kernel when eligible."""
    if cache is None and hidden_states.is_cuda and not torch.compiler.is_compiling():
        positions = getattr(conv_mod, "document_positions", None)
        b_size, s_len = hidden_states.shape[0], hidden_states.shape[1]
        mask_ok = conv_mask is None or (conv_mask.ndim == 2 and conv_mask.shape == (b_size, s_len))
        pos_ok = positions is None or (
            positions.dim() == 2 and positions.shape[0] in (1, b_size) and positions.shape[1] == s_len
        )
        res_ok = residual is None or residual.shape == hidden_states.shape
        if (
            mask_ok
            and pos_ok
            and res_ok
            and conv_mod.conv1d.bias is None
            and not conv_mod.conv1d.weight.requires_grad
            and not hasattr(conv_mod.conv1d.weight, "_local_tensor")
            and not hasattr(conv_mod, "_hf_hook")
            and conv_mod.conv_kernel_size <= 8
        ):
            seq_idx = _document_seq_idx(positions, b_size) if positions is not None else None
            return apply_frozen_short_conv(
                hidden_states,
                conv_mod.conv1d.weight,
                seq_idx=seq_idx,
                conv_mask=conv_mask,
                residual=residual,
                out_dtype=out_dtype,
            )
    out = conv_mod(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
    if residual is None:
        return out.to(out_dtype)
    return (residual.float() + out.float()).to(out_dtype)


def _run_sliding_loop_layer_fused(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor,
    packed: tuple[torch.Tensor, torch.Tensor, float],
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    orig_bs = block_states
    block_states, bs_key = _bs_chain_begin(self, block_states)
    hidden_states, block_states, block_residual = _bar_fp32_q1(
        self.attention_input, block_states, hidden_states, chain_blocks=True, chain_partial=True
    )

    w_down_cat, w_fg_cat, eps = packed
    qkv_gated = _fused_qkv_message_gates_shared(hidden_states, messages[..., :3, :], w_down_cat, w_fg_cat, eps)
    mlp_message = messages[..., 3, :]
    query_hidden_states, key_hidden_states, value_hidden_states = _apply_rms_norm_to_dtype(
        self.input_layernorm, qkv_gated, dtype
    ).unbind(0)

    hidden_states, _ = self.self_attn(
        hidden_states=query_hidden_states,
        key_hidden_states=key_hidden_states,
        value_hidden_states=value_hidden_states,
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    if self.is_block_boundary:
        residual = hidden_states
        hidden_states, block_states = _bar_fp32_q1_extra(
            self.mlp_input, block_states, block_residual, hidden_states, chain_blocks=True
        )
    else:
        hidden_states, residual, block_states = _bar_add_fp32(
            self.mlp_input, block_states, block_residual, hidden_states, chain_blocks=True
        )
    _bs_chain_commit(bs_key, orig_bs, block_states)
    hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
    hidden_states = self.mlp(_apply_rms_norm_to_dtype(self.post_attention_layernorm, hidden_states, dtype))
    return _apply_post_conv_with_residual(
        self.post_mlp_convolution,
        hidden_states,
        residual,
        dtype,
        cache=cache,
        conv_mask=conv_mask,
        cache_offset=cache_offset,
        **kwargs,
    )


def _run_full_loop_layer_fused(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor,
    packed: tuple[torch.Tensor, torch.Tensor, float],
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    orig_bs = block_states
    block_states, bs_key = _bs_chain_begin(self, block_states)
    qkv_h, block_states, block_residual = _bar_fp32_q3_stacked(
        self.attention_input, block_states, hidden_states, chain_blocks=True, chain_partial=True
    )

    w_down_cat, w_fg_cat, eps = packed
    qkv_gated = _fused_qkv_message_gates_distinct(qkv_h, messages[..., :3, :], w_down_cat, w_fg_cat, eps)
    query_hidden_states, key_hidden_states, value_hidden_states = qkv_gated.unbind(0)
    mlp_message = messages[..., 3, :]

    hidden_states, _ = self.self_attn(
        hidden_states=_apply_rms_norm_to_dtype(self.q_input_layernorm, query_hidden_states, dtype),
        key_hidden_states=_apply_rms_norm_to_dtype(self.k_input_layernorm, key_hidden_states, dtype),
        value_hidden_states=_apply_rms_norm_to_dtype(self.v_input_layernorm, value_hidden_states, dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    if self.is_block_boundary:
        residual = hidden_states
        hidden_states, block_states = _bar_fp32_q1_extra(
            self.mlp_input, block_states, block_residual, hidden_states, chain_blocks=True
        )
    else:
        hidden_states, residual, block_states = _bar_add_fp32(
            self.mlp_input, block_states, block_residual, hidden_states, chain_blocks=True
        )
    _bs_chain_commit(bs_key, orig_bs, block_states)
    hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
    hidden_states = self.mlp(_apply_rms_norm_to_dtype(self.post_attention_layernorm, hidden_states, dtype))
    return _apply_post_conv_with_residual(
        self.post_mlp_convolution,
        hidden_states,
        residual,
        dtype,
        cache=cache,
        conv_mask=conv_mask,
        cache_offset=cache_offset,
        **kwargs,
    )


def _should_fuse_simplex_rmsnorm(n_tokens: int, is_cuda: bool, w_rms: torch.Tensor | None) -> bool:
    """Fuse the simplex MessageGate and RMSNorm on frozen weights from ``HALO_FUSED_MSG_GATE_MIN_TOKENS`` tokens on."""
    return (
        w_rms is not None
        and _FUSED_L2_CLIP_ENABLED
        and (is_cuda or _simplex_allow_cpu)
        and (n_tokens >= fused_msg_gate_min_tokens() or _simplex_allow_cpu)
        and not torch.compiler.is_compiling()
    )


def _run_sliding_loop_layer_simplex(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor,
    pack: SimplexPassWeights,
    layer_w: SimplexLayerGateWeights,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    orig_bs = block_states
    block_states, bs_key = _bs_chain_begin(self, block_states)
    hidden_states, block_states, block_residual = _bar_fp32_q1(
        self.attention_input, block_states, hidden_states, chain_blocks=True, chain_partial=True
    )
    n_tok = hidden_states.shape[0] * hidden_states.shape[1]

    orig_u0, orig_u1, alpha_l, ghm_l = unpack_simplex_layer_messages(messages, pack)
    u0, u1, u_key = _u_chain_begin(self, orig_u0, orig_u1)
    if _should_fuse_simplex_rmsnorm(n_tok, hidden_states.is_cuda, layer_w.w_rms_qkv):
        query_hidden_states, key_hidden_states, value_hidden_states, u0, u1 = apply_simplex_qkv_gates_rmsnorm(
            hidden_states,
            u0,
            u1,
            alpha_l,
            ghm_l,
            layer_w,
            pack.gate_eps,
            layer_w.w_rms_qkv,
            layer_w.rms_eps_qkv,
            out_dtype=dtype,
            h_shared=True,
            chain_u=True,
        )
    else:
        qkv_gated, u0, u1 = apply_simplex_qkv_gates(
            hidden_states, u0, u1, alpha_l, ghm_l, layer_w, pack.gate_eps, h_shared=True, chain_u=True
        )
        query_hidden_states, key_hidden_states, value_hidden_states = _apply_rms_norm_to_dtype(
            self.input_layernorm, qkv_gated, dtype
        ).unbind(0)

    hidden_states, _ = self.self_attn(
        hidden_states=query_hidden_states,
        key_hidden_states=key_hidden_states,
        value_hidden_states=value_hidden_states,
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    if self.is_block_boundary:
        residual = hidden_states
        hidden_states, block_states = _bar_fp32_q1_extra(
            self.mlp_input, block_states, block_residual, hidden_states, chain_blocks=True
        )
    else:
        hidden_states, residual, block_states = _bar_add_fp32(
            self.mlp_input, block_states, block_residual, hidden_states, chain_blocks=True
        )
    _bs_chain_commit(bs_key, orig_bs, block_states)
    if _should_fuse_simplex_rmsnorm(n_tok, hidden_states.is_cuda, layer_w.w_rms_mlp):
        mlp_in, u0, u1 = apply_simplex_mlp_gate_rmsnorm(
            hidden_states,
            u0,
            u1,
            alpha_l,
            ghm_l,
            layer_w,
            pack.gate_eps,
            layer_w.w_rms_mlp,
            layer_w.rms_eps_mlp,
            out_dtype=dtype,
            chain_u=True,
        )
    else:
        hidden_states, u0, u1 = apply_simplex_mlp_gate(
            hidden_states, u0, u1, alpha_l, ghm_l, layer_w, pack.gate_eps, chain_u=True
        )
        mlp_in = _apply_rms_norm_to_dtype(self.post_attention_layernorm, hidden_states, dtype)
    _u_chain_commit(u_key, orig_u0, orig_u1, u0, u1)
    hidden_states = self.mlp(mlp_in)
    return _apply_post_conv_with_residual(
        self.post_mlp_convolution,
        hidden_states,
        residual,
        dtype,
        cache=cache,
        conv_mask=conv_mask,
        cache_offset=cache_offset,
        **kwargs,
    )


def _run_full_loop_layer_simplex(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor,
    pack: SimplexPassWeights,
    layer_w: SimplexLayerGateWeights,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    orig_bs = block_states
    block_states, bs_key = _bs_chain_begin(self, block_states)
    qkv_h, block_states, block_residual = _bar_fp32_q3_stacked(
        self.attention_input, block_states, hidden_states, chain_blocks=True, chain_partial=True
    )
    n_tok = qkv_h.shape[1] * qkv_h.shape[2]

    orig_u0, orig_u1, alpha_l, ghm_l = unpack_simplex_layer_messages(messages, pack)
    u0, u1, u_key = _u_chain_begin(self, orig_u0, orig_u1)
    if _should_fuse_simplex_rmsnorm(n_tok, qkv_h.is_cuda, layer_w.w_rms_qkv):
        query_hidden_states, key_hidden_states, value_hidden_states, u0, u1 = apply_simplex_qkv_gates_rmsnorm(
            qkv_h,
            u0,
            u1,
            alpha_l,
            ghm_l,
            layer_w,
            pack.gate_eps,
            layer_w.w_rms_qkv,
            layer_w.rms_eps_qkv,
            out_dtype=dtype,
            h_shared=False,
            chain_u=True,
        )
    else:
        qkv_gated, u0, u1 = apply_simplex_qkv_gates(
            qkv_h, u0, u1, alpha_l, ghm_l, layer_w, pack.gate_eps, h_shared=False, chain_u=True
        )
        q_g, k_g, v_g = qkv_gated.unbind(0)
        query_hidden_states = _apply_rms_norm_to_dtype(self.q_input_layernorm, q_g, dtype)
        key_hidden_states = _apply_rms_norm_to_dtype(self.k_input_layernorm, k_g, dtype)
        value_hidden_states = _apply_rms_norm_to_dtype(self.v_input_layernorm, v_g, dtype)

    hidden_states, _ = self.self_attn(
        hidden_states=query_hidden_states,
        key_hidden_states=key_hidden_states,
        value_hidden_states=value_hidden_states,
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    hidden_states = self.post_attention_convolution(
        hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    if self.is_block_boundary:
        residual = hidden_states
        hidden_states, block_states = _bar_fp32_q1_extra(
            self.mlp_input, block_states, block_residual, hidden_states, chain_blocks=True
        )
    else:
        hidden_states, residual, block_states = _bar_add_fp32(
            self.mlp_input, block_states, block_residual, hidden_states, chain_blocks=True
        )
    _bs_chain_commit(bs_key, orig_bs, block_states)
    if _should_fuse_simplex_rmsnorm(n_tok, hidden_states.is_cuda, layer_w.w_rms_mlp):
        mlp_in, u0, u1 = apply_simplex_mlp_gate_rmsnorm(
            hidden_states,
            u0,
            u1,
            alpha_l,
            ghm_l,
            layer_w,
            pack.gate_eps,
            layer_w.w_rms_mlp,
            layer_w.rms_eps_mlp,
            out_dtype=dtype,
            chain_u=True,
        )
    else:
        hidden_states, u0, u1 = apply_simplex_mlp_gate(
            hidden_states, u0, u1, alpha_l, ghm_l, layer_w, pack.gate_eps, chain_u=True
        )
        mlp_in = _apply_rms_norm_to_dtype(self.post_attention_layernorm, hidden_states, dtype)
    _u_chain_commit(u_key, orig_u0, orig_u1, u0, u1)
    hidden_states = self.mlp(mlp_in)
    return _apply_post_conv_with_residual(
        self.post_mlp_convolution,
        hidden_states,
        residual,
        dtype,
        cache=cache,
        conv_mask=conv_mask,
        cache_offset=cache_offset,
        **kwargs,
    )


def _run_sliding_layer_v1(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    *,
    is_loop_pass0: bool = False,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    orig_bs = block_states
    block_states, bs_key = _bs_chain_begin(self, block_states)
    block_residual = hidden_states
    if self.attention_input is not None:
        attn_in, block_states, block_residual = _bar_rmsnorm_q1(
            self.attention_input,
            self.input_layernorm,
            block_states,
            hidden_states,
            None,
            dtype,
            chain_blocks=True,
            chain_partial=True,
        )
    else:
        attn_in = _apply_rms_norm_to_dtype(self.input_layernorm, hidden_states, dtype)

    if is_loop_pass0:
        self.self_attn._halo_prefer_separate_kv = True
        hidden_states, _ = self.self_attn(
            hidden_states=attn_in,
            key_hidden_states=attn_in,
            value_hidden_states=attn_in,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            cache_offset=cache_offset,
            **kwargs,
        )
        hidden_states = self.post_attention_convolution(
            hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
    else:
        hidden_states, _ = self.self_attn(
            hidden_states=attn_in,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)

    if self.is_block_boundary:
        residual = hidden_states
        mlp_in, block_states = _bar_rmsnorm_q1(
            self.mlp_input,
            self.post_attention_layernorm,
            block_states,
            hidden_states,
            None,
            dtype,
            extra_block=block_residual,
            chain_blocks=True,
        )
    else:
        mlp_in, residual, block_states = _bar_rmsnorm_q1(
            self.mlp_input,
            self.post_attention_layernorm,
            block_states,
            block_residual,
            hidden_states,
            dtype,
            chain_blocks=True,
        )
    _bs_chain_commit(bs_key, orig_bs, block_states)

    hidden_states = self.mlp(mlp_in)
    if is_loop_pass0:
        return _apply_post_conv_with_residual(
            self.post_mlp_convolution,
            hidden_states,
            residual,
            dtype,
            cache=cache,
            conv_mask=conv_mask,
            cache_offset=cache_offset,
            **kwargs,
        )
    return _apply_post_conv_with_residual(
        self.post_mlp_convolution, hidden_states, residual, dtype, cache=cache, conv_mask=conv_mask, **kwargs
    )


def _run_full_layer_v1(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    *,
    is_loop_pass0: bool = False,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset: int = 0,
    **kwargs,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    orig_bs = block_states
    block_states, bs_key = _bs_chain_begin(self, block_states)
    block_residual = hidden_states
    if self.attention_input is None:
        q_in = _apply_rms_norm_to_dtype(self.q_input_layernorm, hidden_states, dtype)
        k_in = _apply_rms_norm_to_dtype(self.k_input_layernorm, hidden_states, dtype)
        v_in = _apply_rms_norm_to_dtype(self.v_input_layernorm, hidden_states, dtype)
    else:
        q_in, k_in, v_in, block_states, block_residual = _bar_rmsnorm_q3(
            self, block_states, hidden_states, dtype, chain_blocks=True, chain_partial=True
        )

    if is_loop_pass0:
        self.self_attn._halo_prefer_separate_kv = True
        hidden_states, _ = self.self_attn(
            hidden_states=q_in,
            key_hidden_states=k_in,
            value_hidden_states=v_in,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            cache_offset=cache_offset,
            **kwargs,
        )
        hidden_states = self.post_attention_convolution(
            hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
    else:
        hidden_states, _ = self.self_attn(
            hidden_states=q_in,
            key_hidden_states=k_in,
            value_hidden_states=v_in,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)

    if self.is_block_boundary:
        residual = hidden_states
        mlp_in, block_states = _bar_rmsnorm_q1(
            self.mlp_input,
            self.post_attention_layernorm,
            block_states,
            hidden_states,
            None,
            dtype,
            extra_block=block_residual,
            chain_blocks=True,
        )
    else:
        mlp_in, residual, block_states = _bar_rmsnorm_q1(
            self.mlp_input,
            self.post_attention_layernorm,
            block_states,
            block_residual,
            hidden_states,
            dtype,
            chain_blocks=True,
        )
    _bs_chain_commit(bs_key, orig_bs, block_states)

    hidden_states = self.mlp(mlp_in)
    if is_loop_pass0:
        return _apply_post_conv_with_residual(
            self.post_mlp_convolution,
            hidden_states,
            residual,
            dtype,
            cache=cache,
            conv_mask=conv_mask,
            cache_offset=cache_offset,
            **kwargs,
        )
    return _apply_post_conv_with_residual(
        self.post_mlp_convolution, hidden_states, residual, dtype, cache=cache, conv_mask=conv_mask, **kwargs
    )


def _decoder_layer_forward(upstream, *, layer_kind: str, is_loop: bool = False):
    """Sets what the layer's patched modules read for this call: compact relative logits, document positions for short
    convolutions, Theorem 1 / fused Q/K/V message gates on looped layers, and exact-IEEE V1 BlockAttnRes+RMSNorm."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        if is_loop and layer_kind == "sliding":
            attention._halo_prefer_separate_kv = True
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        if getattr(_model_local, "in_text_model", False) and getattr(self, "is_block_boundary", False):
            bs_arg = args[1] if len(args) >= 2 else kwargs.get("block_states")
            hs_arg = args[0] if len(args) >= 1 else kwargs.get("hidden_states")
            if (
                isinstance(bs_arg, torch.Tensor)
                and bs_arg.ndim >= 2
                and bs_arg.shape[-2] == 0
                and isinstance(hs_arg, torch.Tensor)
                and not hs_arg.requires_grad
            ):
                _model_local.dead_slot0 = True
        try:
            if kwargs.get("cache") is None:
                if is_loop:
                    messages = args[2] if len(args) >= 3 else kwargs.get("messages")
                    if messages is not None:
                        is_simplex = (isinstance(messages, tuple) and len(messages) == 4) or (
                            isinstance(messages, torch.Tensor) and messages.ndim == 2
                        )
                        if is_simplex:
                            binding = getattr(self, "_halo_simplex_layer_binding", None)
                            if binding is not None:
                                pack, layer_idx = binding
                                hidden_states = args[0] if len(args) >= 1 else kwargs["hidden_states"]
                                block_states = args[1] if len(args) >= 2 else kwargs["block_states"]
                                call_kwargs = {
                                    k: v
                                    for k, v in kwargs.items()
                                    if k not in ("hidden_states", "block_states", "messages")
                                }
                                if layer_kind == "sliding":
                                    return _run_sliding_loop_layer_simplex(
                                        self,
                                        hidden_states,
                                        block_states,
                                        messages,
                                        pack,
                                        pack.layers[layer_idx],
                                        **call_kwargs,
                                    )
                                return _run_full_loop_layer_simplex(
                                    self,
                                    hidden_states,
                                    block_states,
                                    messages,
                                    pack,
                                    pack.layers[layer_idx],
                                    **call_kwargs,
                                )
                        packed = _get_qkv_packed_gate_weights(self)
                        if packed is not None:
                            hidden_states = args[0] if len(args) >= 1 else kwargs["hidden_states"]
                            block_states = args[1] if len(args) >= 2 else kwargs["block_states"]
                            call_kwargs = {
                                k: v
                                for k, v in kwargs.items()
                                if k not in ("hidden_states", "block_states", "messages")
                            }
                            if layer_kind == "sliding":
                                return _run_sliding_loop_layer_fused(
                                    self, hidden_states, block_states, messages, packed, **call_kwargs
                                )
                            return _run_full_loop_layer_fused(
                                self, hidden_states, block_states, messages, packed, **call_kwargs
                            )
                max_pos = 3 if is_loop else 2
                if _FUSED_BLOCK_RES_ENABLED and len(args) <= max_pos and not torch.compiler.is_compiling():
                    messages = (args[2] if len(args) >= 3 else kwargs.get("messages")) if is_loop else None
                    if messages is None:
                        hidden_states = args[0] if len(args) >= 1 else kwargs.get("hidden_states")
                        block_states = args[1] if len(args) >= 2 else kwargs.get("block_states")
                        if (
                            isinstance(hidden_states, torch.Tensor)
                            and isinstance(block_states, torch.Tensor)
                            and (hidden_states.is_cuda or _bar_v1_allow_cpu)
                        ):
                            call_kwargs = {
                                k: v
                                for k, v in kwargs.items()
                                if k not in ("hidden_states", "block_states", "messages")
                            }
                            if layer_kind == "sliding":
                                return _run_sliding_layer_v1(
                                    self, hidden_states, block_states, is_loop_pass0=is_loop, **call_kwargs
                                )
                            return _run_full_layer_v1(
                                self, hidden_states, block_states, is_loop_pass0=is_loop, **call_kwargs
                            )
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def _document_seq_idx(position_ids: torch.Tensor, batch_size: int = 1) -> torch.Tensor:
    """``[B, S]`` int32 document index computed once per ``(position_ids, B)`` with zero D2H syncs."""
    cache = _tensor_cache_get(_seq_idx_cache, position_ids)
    if cache is None:
        cache = {}
        _tensor_cache_set(_seq_idx_cache, position_ids, cache)
    key = (batch_size, position_ids.data_ptr(), position_ids._version)
    seq_idx = cache.get(key)
    if seq_idx is None:
        if len(cache) >= 4:
            cache.clear()
        pos = position_ids.expand(batch_size, -1)
        seq_len = pos.shape[1]
        if seq_len <= 1:
            seq_idx = torch.zeros((batch_size, seq_len), dtype=torch.int32, device=pos.device)
        else:
            restarts = F.pad((pos[:, 1:] <= pos[:, :-1]).to(torch.int32), (1, 0))
            seq_idx = restarts.cumsum(dim=1, dtype=torch.int32).contiguous()
        cache[key] = seq_idx
    return seq_idx


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = _tensor_cache_get(_crossing_taps_cache, position_ids)
    if cache is None:
        cache = {}
        _tensor_cache_set(_crossing_taps_cache, position_ids, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = _tensor_cache_get(_restarts_cache, position_ids)
    if restarts is None:
        restarts = positions_restart(position_ids)
        _tensor_cache_set(_restarts_cache, position_ids, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On CUDA, uses the 0-save frozen Triton adjoint (Theorem 2A) when ``conv1d.weight`` is frozen, else native
    ``causal_conv1d_fn(..., seq_idx=...)`` for all ``B >= 1`` (zero D2H syncs, CUDA-Graph safe)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and hidden_states.is_cuda and not torch.compiler.is_compiling():
            positions = getattr(self, "document_positions", None)
            b_size, s_len = hidden_states.shape[0], hidden_states.shape[1]
            mask_ok = conv_mask is None or (conv_mask.ndim == 2 and conv_mask.shape == (b_size, s_len))
            pos_ok = positions is None or (
                positions.dim() == 2 and positions.shape[0] in (1, b_size) and positions.shape[1] == s_len
            )
            if (
                mask_ok
                and pos_ok
                and self.conv1d.bias is None
                and not self.conv1d.weight.requires_grad
                and not hasattr(self.conv1d.weight, "_local_tensor")
                and not hasattr(self.conv1d, "_hf_hook")
                and self.conv_kernel_size <= 8
            ):
                seq_idx = _document_seq_idx(positions, b_size) if positions is not None else None
                return apply_frozen_short_conv(hidden_states, self.conv1d.weight, seq_idx=seq_idx, conv_mask=conv_mask)
            if mask_ok and positions is not None and pos_ok and not hasattr(self.conv1d, "_hf_hook"):
                seq_idx = _document_seq_idx(positions, b_size)
                return upstream(
                    self,
                    hidden_states,
                    dynamic_input,
                    cache=cache,
                    conv_mask=conv_mask,
                    cache_offset=cache_offset,
                    seq_idx=seq_idx,
                    **kwargs,
                )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _document_conv_window_mask(position_ids: torch.Tensor, kernel_size: int, batch_size: int = 1) -> torch.Tensor:
    """``[B, S, 1, 1, K]`` boolean mask zeroing dynamic-conv taps that cross document boundaries, computed once per
    ``(position_ids, B, kernel_size)`` with zero D2H syncs."""
    cache = _tensor_cache_get(_conv_window_mask_cache, position_ids)
    if cache is None:
        cache = {}
        _tensor_cache_set(_conv_window_mask_cache, position_ids, cache)
    key = (batch_size, kernel_size, position_ids.data_ptr(), position_ids._version)
    mask = cache.get(key)
    if mask is None:
        if len(cache) >= 4:
            cache.clear()
        seq_idx = _document_seq_idx(position_ids, batch_size)
        context_seq_idx = torch.cat([seq_idx[:, :1].expand(-1, kernel_size - 1), seq_idx], dim=1)
        window_seq_idx = context_seq_idx.unfold(-1, kernel_size, 1).flip(-1)
        mask = (window_seq_idx == seq_idx[..., None])[:, :, None, None, :]
        cache[key] = mask
    return mask


def _dynamic_short_convolution_forward(upstream):
    """On CUDA, uses the rank-compact Triton adjoint (Theorem 2C, saving only ``x`` and ``dyn_w``) when
    ``static_weight`` is frozen, else zero-sync batched window masking for all ``B >= 1``."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and hidden_states.is_cuda and not torch.compiler.is_compiling():
            positions = getattr(self, "document_positions", None)
            batch_size, seq_len, hidden_size = hidden_states.shape
            kernel_size = self.conv_kernel_size
            head_dim = hidden_size // self.num_heads
            mask_ok = conv_mask is None or (conv_mask.ndim == 2 and conv_mask.shape == (batch_size, seq_len))
            pos_ok = positions is None or (
                positions.dim() == 2 and positions.shape[0] in (1, batch_size) and positions.shape[1] == seq_len
            )
            if (
                mask_ok
                and pos_ok
                and not self.static_weight.requires_grad
                and not hasattr(self.static_weight, "_local_tensor")
                and kernel_size <= 8
                and head_dim <= 256
                and hidden_size == self.num_heads * head_dim
            ):
                dynamic_weights = (
                    self.weight_proj(dynamic_input).float().view(batch_size, seq_len, self.num_heads, kernel_size)
                )
                seq_idx = _document_seq_idx(positions, batch_size) if positions is not None else None
                return apply_compact_dynamic_short_conv(
                    hidden_states, dynamic_weights, self.static_weight, seq_idx=seq_idx, conv_mask=conv_mask
                )
            if mask_ok and positions is not None and pos_ok:
                input_dtype = hidden_states.dtype
                dynamic_weights = self.weight_proj(dynamic_input).float()
                dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
                weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
                weights = weights * _document_conv_window_mask(positions, kernel_size, batch_size)

                residual = hidden_states.float()
                context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
                context = F.pad(context, (kernel_size - 1, 0))
                windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
                windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
                out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
                return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


# ---------------------------------------------------------------------------
# Exact-FP32 Compacted Chunked Softcapped lm_head + Cross-Entropy (Tier 4a)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "n_cols"])
def _softcap_ce_inplace_kernel(
    x_ptr,
    y_ptr,
    loss_ptr,
    hit_ptr,
    stride_x_row,
    n_rows,
    n_cols,
    inv_denom,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    RETURN_HITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = x_ptr + row * stride_x_row
    y = tl.load(y_ptr + row).to(tl.int64)

    target_val = tl.load(row_ptr + y).to(tl.float32)
    if HAS_SOFTCAP:  # noqa: SIM108
        target_logit = softcap * _pure_tanh(target_val / softcap)
    else:
        target_logit = target_val

    m = float("-inf")
    d = 0.0
    argmax_idx = tl.zeros((), dtype=tl.int64)
    for col0 in range(0, n_cols, BLOCK_SIZE):
        offs = col0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols
        x = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            x = softcap * _pure_tanh(x / softcap)
        x = tl.where(mask, x, float("-inf"))
        block_max = tl.max(x, axis=0)
        if RETURN_HITS:
            is_max = x == block_max
            first_idx = tl.min(tl.where(is_max, offs, n_cols), axis=0).to(tl.int64)
            argmax_idx = tl.where(block_max > m, first_idx, argmax_idx)
        m_new = tl.maximum(m, block_max)
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    lse = m + tl.log(d)
    tl.store(loss_ptr + row, lse - target_logit)
    if RETURN_HITS:
        tl.store(hit_ptr + row, (argmax_idx == y).to(tl.float32))

    if COMPUTE_GRAD:
        for col0 in range(0, n_cols, BLOCK_SIZE):
            offs = col0 + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols
            x_raw = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                t = _pure_tanh(x_raw / softcap)
                logit = softcap * t
            else:
                logit = x_raw
            prob = tl.exp(logit - lse)
            dx = tl.where(offs.to(tl.int64) == y, prob - 1.0, prob) * inv_denom
            if HAS_SOFTCAP:
                dx = dx * (1.0 - t * t)
            tl.store(row_ptr + offs, dx, mask=mask)


@triton.jit
def _e8m0_rceil_scale_and_inv(amax_f32):
    """OCP MX RCEIL E8M0 scale matching ``quack.to_mx(scaling_mode='rceil')`` and exact ``inv_scale``."""
    ratio_i32 = (amax_f32 * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exp_biased = (ratio_i32 >> 23) & 0xFF
    has_frac = (ratio_i32 & 0x7FFFFF) != 0
    raw_code = tl.minimum(exp_biased + has_frac.to(tl.int32), 254)
    is_zero = amax_f32 == 0.0
    code = tl.where(is_zero, 0, tl.maximum(raw_code, 1))
    safe_code = tl.minimum(tl.maximum(code, 1), 253)
    inv_scale = tl.where(is_zero, 0.0, ((254 - safe_code) << 23).to(tl.float32, bitcast=True))
    return code.to(tl.uint8), inv_scale


@triton.jit(do_not_specialize=["n_rows", "n_cols", "rk_total"])
def _softcap_ce_to_mxfp8_kernel(
    x_ptr,
    y_ptr,
    loss_ptr,
    hit_ptr,
    q_ptr,
    sf_ptr,
    stride_x_row,
    n_rows,
    n_cols,
    n_cols_load,
    n_cols_pad,
    rk_total,
    inv_denom,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    RETURN_HITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused 2-pass Softcap CE -> direct SM120 MXFP8 ``(q_f8, sf_blocked[RM, RK, 32, 4, 4])`` writer.

    Eliminates BF16 ``d_logits`` HBM writeback + re-read + ``_quantize_2d_mxfp8_blocked_kernel`` launch.
    Requires ``n_cols <= n_cols_load <= min(stride_x_row, n_cols_pad)``, ``stride_x_row % 16 == 0``,
    ``n_cols_load % 16 == 0``, and ``n_cols_pad % 128 == 0`` so all BF16 loads emit ``LDG.E.128`` and
    FP8 stores emit ``STG.E.128``. Grid is ``(RM * 128,)`` so trailing padded rows ``[n_rows, RM * 128)``
    deterministically zero their blocked SF slots without a separate memset kernel.
    """
    row = tl.program_id(0).to(tl.int64)
    rm_idx = row // 128
    r_in_128 = row % 128
    r4 = r_in_128 // 32
    r32 = r_in_128 % 32
    rk_tot = rk_total.to(tl.int64)
    v_load = tl.multiple_of(n_cols_load, 16)
    v_pad = tl.multiple_of(n_cols_pad, 16)
    v_pad64 = v_pad.to(tl.int64)

    N_BLKS_32: tl.constexpr = BLOCK_SIZE // 32
    N_RK_128: tl.constexpr = BLOCK_SIZE // 128
    offs_blk = tl.arange(0, BLOCK_SIZE)
    offs_rk = tl.arange(0, N_RK_128).to(tl.int64)
    offs_k4 = tl.arange(0, 4).to(tl.int64)
    sf_row_off = tl.multiple_of(r4 * 4 + r32 * 16, 4)

    if row >= n_rows:
        zero_sf = tl.zeros((N_RK_128, 4), dtype=tl.uint8)
        for col0 in range(0, v_pad, BLOCK_SIZE):
            rk_base = (col0 // 128) + offs_rk
            rk_mask = rk_base < rk_tot
            sf_ptrs = sf_ptr + (rm_idx * rk_tot + rk_base[:, None]) * 512 + sf_row_off + offs_k4[None, :]
            tl.store(sf_ptrs, zero_sf, mask=rk_mask[:, None])
        return

    s_row = tl.multiple_of(stride_x_row, 16).to(tl.int64)
    row_ptr = x_ptr + row * s_row
    y = tl.load(y_ptr + row).to(tl.int64)

    target_val = tl.load(row_ptr + y).to(tl.float32)
    if HAS_SOFTCAP:  # noqa: SIM108
        target_logit = softcap * _pure_tanh(target_val / softcap)
    else:
        target_logit = target_val

    m = float("-inf")
    d = 0.0
    argmax_idx = tl.zeros((), dtype=tl.int64)
    for col0 in range(0, v_load, BLOCK_SIZE):
        offs = tl.max_contiguous(tl.multiple_of(col0 + offs_blk, 16), BLOCK_SIZE)
        load_col = offs < v_load
        valid_col = offs < n_cols
        x = tl.load(row_ptr + offs, mask=load_col, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            x = softcap * _pure_tanh(x / softcap)
        x = tl.where(valid_col, x, float("-inf"))
        block_max = tl.max(x, axis=0)
        if RETURN_HITS:
            is_max = x == block_max
            first_idx = tl.min(tl.where(is_max, offs, n_cols), axis=0).to(tl.int64)
            argmax_idx = tl.where(block_max > m, first_idx, argmax_idx)
        m_new = tl.maximum(m, block_max)
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new

    lse = m + tl.log(d)
    tl.store(loss_ptr + row, lse - target_logit)
    if RETURN_HITS:
        tl.store(hit_ptr + row, (argmax_idx == y).to(tl.float32))

    q_row_ptr = q_ptr + row * v_pad64
    for col0 in range(0, v_pad, BLOCK_SIZE):
        offs = tl.max_contiguous(tl.multiple_of(col0 + offs_blk, 16), BLOCK_SIZE)
        load_col = offs < v_load
        pad_col = offs < v_pad
        valid_col = offs < n_cols
        x_raw = tl.load(row_ptr + offs, mask=load_col, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = _pure_tanh(x_raw / softcap)
            logit = softcap * t
        else:
            t = 0.0
            logit = x_raw
        prob = tl.exp(logit - lse)
        dx = tl.where(offs.to(tl.int64) == y, prob - 1.0, prob) * inv_denom
        if HAS_SOFTCAP:
            dx = dx * (1.0 - t * t)
        dx = tl.where(valid_col, dx, 0.0)

        dx_blk = tl.reshape(dx, [N_BLKS_32, 32])
        amax = tl.max(tl.abs(dx_blk), axis=1)
        code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(dx_blk * inv_scale[:, None], -448.0), 448.0),
            [BLOCK_SIZE],
        ).to(tl.float8e4nv)
        tl.store(q_row_ptr + offs, q_f8, mask=pad_col)

        rk_base = (col0 // 128) + offs_rk
        rk_mask = rk_base < rk_tot
        sf_ptrs = sf_ptr + (rm_idx * rk_tot + rk_base[:, None]) * 512 + sf_row_off + offs_k4[None, :]
        tl.store(sf_ptrs, tl.reshape(code_u8, [N_RK_128, 4]), mask=rk_mask[:, None])


@triton.jit(do_not_specialize=["n_rows", "n_cols", "rk_total"])
def _softcap_ce_to_mxfp8_opt_kernel(
    x_ptr,
    y_ptr,
    loss_ptr,
    hit_ptr,
    q_ptr,
    sf_u32_ptr,
    stride_x_row,
    n_rows,
    n_cols,
    n_cols_load,
    n_cols_pad,
    rk_total,
    inv_denom,
    softcap,
    inv_softcap,
    HAS_SOFTCAP: tl.constexpr,
    RETURN_HITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """SM120 exact ``_pure_tanh`` + ``MUFU.EX2`` + ``STG.E.32`` SF 2-pass Softcap CE -> MXFP8 kernel."""
    row = tl.program_id(0).to(tl.int64)
    rm_idx = row // 128
    r_in_128 = row % 128
    r4 = r_in_128 // 32
    r32 = r_in_128 % 32
    rk_tot = rk_total.to(tl.int64)
    v_load = tl.multiple_of(n_cols_load, 16)
    v_pad = tl.multiple_of(n_cols_pad, 16)
    v_pad64 = v_pad.to(tl.int64)

    N_BLKS_32: tl.constexpr = BLOCK_SIZE // 32
    N_RK_128: tl.constexpr = BLOCK_SIZE // 128
    offs_blk = tl.arange(0, BLOCK_SIZE)
    offs_rk = tl.arange(0, N_RK_128).to(tl.int64)
    sf_row_u32 = r4 + r32 * 4
    log2e = 1.4426950408889634

    if row >= n_rows:
        zero_u32 = tl.zeros((N_RK_128,), dtype=tl.uint32)
        for col0 in range(0, v_pad, BLOCK_SIZE):
            rk_base = (col0 // 128) + offs_rk
            rk_mask = rk_base < rk_tot
            tl.store(sf_u32_ptr + (rm_idx * rk_tot + rk_base) * 128 + sf_row_u32, zero_u32, mask=rk_mask)
        return

    s_row = tl.multiple_of(stride_x_row, 16).to(tl.int64)
    row_ptr = x_ptr + row * s_row
    y = tl.load(y_ptr + row).to(tl.int64)

    target_val = tl.load(row_ptr + y).to(tl.float32)
    if HAS_SOFTCAP:  # noqa: SIM108
        target_logit = softcap * _pure_tanh(target_val * inv_softcap)
    else:
        target_logit = target_val

    m = float("-inf")
    d = 0.0
    argmax_idx = tl.zeros((), dtype=tl.int64)
    for col0 in range(0, v_load, BLOCK_SIZE):
        offs = tl.max_contiguous(tl.multiple_of(col0 + offs_blk, 16), BLOCK_SIZE)
        load_col = offs < v_load
        valid_col = offs < n_cols
        x = tl.load(row_ptr + offs, mask=load_col, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            x = softcap * _pure_tanh(x * inv_softcap)
        x = tl.where(valid_col, x, float("-inf"))
        block_max = tl.max(x, axis=0)
        if RETURN_HITS:
            is_max = x == block_max
            first_idx = tl.min(tl.where(is_max, offs, n_cols), axis=0).to(tl.int64)
            argmax_idx = tl.where(block_max > m, first_idx, argmax_idx)
        m_new = tl.maximum(m, block_max)
        d = d * tl.math.exp2((m - m_new) * log2e) + tl.sum(tl.math.exp2((x - m_new) * log2e), axis=0)
        m = m_new

    lse = m + tl.log(d)
    tl.store(loss_ptr + row, lse - target_logit)
    if RETURN_HITS:
        tl.store(hit_ptr + row, (argmax_idx == y).to(tl.float32))

    q_row_ptr = q_ptr + row * v_pad64
    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    for col0 in range(0, v_pad, BLOCK_SIZE):
        offs = tl.max_contiguous(tl.multiple_of(col0 + offs_blk, 16), BLOCK_SIZE)
        load_col = offs < v_load
        pad_col = offs < v_pad
        valid_col = offs < n_cols
        x_raw = tl.load(row_ptr + offs, mask=load_col, other=0.0, eviction_policy="evict_first").to(tl.float32)
        if HAS_SOFTCAP:
            t = _pure_tanh(x_raw * inv_softcap)
            logit = softcap * t
        else:
            t = 0.0
            logit = x_raw
        prob = tl.math.exp2((logit - lse) * log2e)
        dx = tl.where(offs.to(tl.int64) == y, prob - 1.0, prob) * inv_denom
        if HAS_SOFTCAP:
            dx = dx * (1.0 - t * t)
        dx = tl.where(valid_col, dx, 0.0)

        dx_blk = tl.reshape(dx, [N_BLKS_32, 32])
        amax = tl.max(tl.abs(dx_blk), axis=1)
        code_u8, inv_scale = _e8m0_rceil_scale_and_inv(amax)
        q_f8 = tl.reshape(
            tl.minimum(tl.maximum(dx_blk * inv_scale[:, None], -448.0), 448.0),
            [BLOCK_SIZE],
        ).to(tl.float8e4nv)
        tl.store(q_row_ptr + offs, q_f8, mask=pad_col, eviction_policy="evict_first")

        sf_u32 = tl.sum(tl.reshape(code_u8, [N_RK_128, 4]).to(tl.uint32) << shifts[None, :], axis=1)
        rk_base = (col0 // 128) + offs_rk
        rk_mask = rk_base < rk_tot
        tl.store(sf_u32_ptr + (rm_idx * rk_tot + rk_base) * 128 + sf_row_u32, sf_u32, mask=rk_mask)


@triton.jit
def _sum_max_combine(a_sum, a_max, b_sum, b_max):
    """Chunk partials of a sum and a max, joined so one reduction pass carries both."""
    return a_sum + b_sum, tl.maximum(a_max, b_max)


@triton.jit
def _sum_max_min_combine(a_sum, a_max, a_min, b_sum, b_max, b_min):
    """Chunk partials of a sum, a max and a lowest column, joined so one reduction pass carries all three."""
    return a_sum + b_sum, tl.maximum(a_max, b_max), tl.minimum(a_min, b_min)


@triton.jit(do_not_specialize=["n_rows", "n_cols", "n_cols_load"])
def _softcap_ce_lse_amax_kernel(
    x_ptr,
    y_ptr,
    loss_ptr,
    hit_ptr,
    lse_ptr,
    amax_i32_ptr,
    sr_seed_ptr,
    stride_x_row,
    n_rows,
    n_cols,
    n_cols_load,
    inv_denom,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    RETURN_HITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FOLD_REDUCES: tl.constexpr = False,
    PREFETCH_CHUNK: tl.constexpr = True,
):
    """Pass 1 of fused Softcap CE -> NVFP4: compute ``lse``, ``loss``, ``hit``, exact chunk ``amax(|dx|)``, and bump seed."""
    row = tl.program_id(0).to(tl.int64)
    if row == 0:
        tl.atomic_add(sr_seed_ptr, 1)

    v_load = tl.multiple_of(n_cols_load.to(tl.int64), 16)
    offs_blk = tl.arange(0, BLOCK_SIZE)
    s_row = tl.multiple_of(stride_x_row.to(tl.int64), 16)
    row_ptr = x_ptr + row * s_row
    y = tl.load(y_ptr + row).to(tl.int64)

    target_val = tl.load(row_ptr + y).to(tl.float32)
    if HAS_SOFTCAP:
        target_t = _pure_tanh(target_val / softcap)
        target_logit = softcap * target_t
    else:
        target_t = 0.0
        target_logit = target_val

    m = float("-inf")
    d = 0.0
    best_non_target = 0.0
    argmax_idx = tl.zeros((), dtype=tl.int64)
    if FOLD_REDUCES and PREFETCH_CHUNK:
        offs = tl.max_contiguous(tl.multiple_of(offs_blk.to(tl.int64), 16), BLOCK_SIZE)
        x_chunk = tl.load(row_ptr + offs, mask=offs < v_load, other=0.0)
    for col0 in range(0, v_load, BLOCK_SIZE):
        col0_a = tl.multiple_of(col0 + tl.zeros((), dtype=tl.int64), 16)
        offs = col0_a + offs_blk.to(tl.int64)
        if FOLD_REDUCES:
            # Hints on the cast keep the row loads 128-bit with one base pointer.
            offs = tl.max_contiguous(tl.multiple_of(offs, 16), BLOCK_SIZE)
        load_col = offs < v_load
        valid_col = offs < n_cols
        if FOLD_REDUCES:
            if PREFETCH_CHUNK:
                # The next chunk's load is issued here and first read next iteration, under this chunk's reductions.
                offs_next = tl.max_contiguous(tl.multiple_of(offs + BLOCK_SIZE, 16), BLOCK_SIZE)
                x_next = tl.load(row_ptr + offs_next, mask=offs_next < v_load, other=0.0)
                x = x_chunk.to(tl.float32)
                x_chunk = x_next
            else:
                x = tl.load(row_ptr + offs, mask=load_col, other=0.0).to(tl.float32)
        else:
            x = tl.load((row_ptr + col0_a) + offs_blk, mask=load_col, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = _pure_tanh(x / softcap)
            x = softcap * t
            deriv_cap = 1.0 - t * t
        else:
            deriv_cap = 1.0
        x = tl.where(valid_col, x, float("-inf"))
        block_max = tl.max(x, axis=0)
        if FOLD_REDUCES:
            m_new = tl.maximum(m, block_max)
            scale_old = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_new))
            exp_x = tl.exp(x - m_new)
            cand = tl.where(valid_col & (offs.to(tl.int64) != y), exp_x * deriv_cap, 0.0)
            if RETURN_HITS:
                # One cross-warp pass for the sum, the max and the argmax column; the sum keeps its own order.
                d_blk, best_blk, first_idx = tl.reduce(
                    (exp_x, cand, tl.where(x == block_max, offs.to(tl.int32), n_cols)), 0, _sum_max_min_combine
                )
            else:
                d_blk, best_blk = tl.reduce((exp_x, cand), 0, _sum_max_combine)
            if RETURN_HITS:
                argmax_idx = tl.where(block_max > m, first_idx.to(tl.int64), argmax_idx)
            d = d * scale_old + d_blk
            best_non_target = tl.maximum(best_non_target * scale_old, best_blk)
            m = m_new
        else:
            if RETURN_HITS:
                is_max = x == block_max
                first_idx = tl.min(tl.where(is_max, offs, n_cols), axis=0).to(tl.int64)
                argmax_idx = tl.where(block_max > m, first_idx, argmax_idx)
            m_new = tl.maximum(m, block_max)
            scale_old = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_new))
            exp_x = tl.exp(x - m_new)
            d = d * scale_old + tl.sum(exp_x, axis=0)
            non_target = valid_col & (offs.to(tl.int64) != y)
            cand = tl.where(non_target, exp_x * deriv_cap, 0.0)
            best_non_target = tl.maximum(best_non_target * scale_old, tl.max(cand, axis=0))
            m = m_new

    lse = m + tl.log(d)
    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, lse - target_logit)
    if RETURN_HITS:
        tl.store(hit_ptr + row, (argmax_idx == y).to(tl.float32))

    p_y = tl.exp(target_logit - lse)
    target_factor = (1.0 - target_t * target_t) if HAS_SOFTCAP else 1.0
    dy_abs = tl.abs((p_y - 1.0) * inv_denom * target_factor)
    non_target_abs = (best_non_target / d) * tl.abs(inv_denom)
    row_amax = tl.maximum(dy_abs, non_target_abs)
    tl.atomic_max(amax_i32_ptr, row_amax.to(tl.int32, bitcast=True))


@triton.jit(do_not_specialize=["n_rows", "n_cols", "n_cols_load", "n_cols_pad", "rk_total"])
def _softcap_ce_to_nvfp4_sr_kernel(
    x_ptr,
    y_ptr,
    lse_ptr,
    amax_i32_ptr,
    pts_out_ptr,
    sr_seed_ptr,
    q_ptr,
    sf_ptr,
    stride_x_row,
    n_rows,
    n_cols,
    n_cols_load,
    n_cols_pad,
    rk_total,
    inv_denom,
    softcap,
    HAS_SOFTCAP: tl.constexpr,
    USE_PTX: tl.constexpr = True,
    BLOCK_SIZE: tl.constexpr = 2048,
):
    """Pass 2 of fused Softcap CE -> unbiased Philox-SR NVFP4 ``(q_u8, sf_fp8[RM, RK, 32, 4, 4], pts)`` writer."""
    row = tl.program_id(0).to(tl.int64)
    rm_idx = row // 128
    r_in_128 = row % 128
    r4 = r_in_128 // 32
    r32 = r_in_128 % 32
    rk_tot = rk_total.to(tl.int64)
    v_load = tl.multiple_of(n_cols_load.to(tl.int64), 16)
    v_pad = tl.multiple_of(n_cols_pad.to(tl.int64), 16)
    v_half_pad64 = tl.multiple_of(rk_tot * 32, 16)

    N_BLKS_16: tl.constexpr = BLOCK_SIZE // 16
    N_RK_64: tl.constexpr = BLOCK_SIZE // 64
    N_QUADS: tl.constexpr = BLOCK_SIZE // 4
    HALF_BLK: tl.constexpr = BLOCK_SIZE // 2
    offs_blk = tl.arange(0, BLOCK_SIZE)
    offs_half = tl.arange(0, HALF_BLK)
    offs_quad = tl.arange(0, N_QUADS).to(tl.int64)
    offs_rk = tl.arange(0, N_RK_64).to(tl.int64)
    offs_k4 = tl.arange(0, 4).to(tl.int64)
    sf_row_off = tl.multiple_of(r4 * 4 + r32 * 16, 4)

    amax_global = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    pts = tl.maximum(amax_global * (1.0001 / (448.0 * 6.0)), 1e-12)
    if row == 0:
        tl.store(pts_out_ptr, pts)

    if row >= n_rows:
        zero_sf = tl.zeros((N_RK_64, 4), dtype=tl.float32).to(tl.float8e4nv)
        for col0 in range(0, v_pad, BLOCK_SIZE):
            rk_base = (col0 // 64) + offs_rk
            rk_mask = rk_base < rk_tot
            sf_ptrs = sf_ptr + (rm_idx * rk_tot + rk_base[:, None]) * 512 + sf_row_off + offs_k4[None, :]
            tl.store(sf_ptrs, zero_sf, mask=rk_mask[:, None])
        return

    inv_pts = 1.0 / pts
    sr_seed = tl.load(sr_seed_ptr)
    s_row = tl.multiple_of(stride_x_row.to(tl.int64), 16)
    row_ptr = x_ptr + row * s_row
    y = tl.load(y_ptr + row).to(tl.int64)
    lse = tl.load(lse_ptr + row)

    q_row_ptr = q_ptr + row * v_half_pad64
    for col0 in range(0, v_pad, BLOCK_SIZE):
        col0_a = tl.multiple_of(col0 + tl.zeros((), dtype=tl.int64), 16)
        offs = col0_a + offs_blk.to(tl.int64)
        load_col = offs < v_load
        valid_col = offs < n_cols
        x_raw = tl.load((row_ptr + col0_a) + offs_blk, mask=load_col, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = _pure_tanh(x_raw / softcap)
            logit = softcap * t
        else:
            t = 0.0
            logit = x_raw
        prob = tl.exp(logit - lse)
        dx = tl.where(offs.to(tl.int64) == y, prob - 1.0, prob) * inv_denom
        if HAS_SOFTCAP:
            dx = dx * (1.0 - t * t)
        dx = tl.where(valid_col, dx, 0.0)

        y_blk = tl.reshape(dx, [N_BLKS_16, 16]) * inv_pts
        amax_y = tl.max(tl.abs(y_blk), axis=1)
        sc_fp8 = _e4m3_ceil_positive(amax_y * (1.0 / 6.0))
        inv_sc = 1.0 / sc_fp8.to(tl.float32)

        x_scaled = tl.reshape(y_blk * inv_sc[:, None], [HALF_BLK, 2])
        x_lo, x_hi = tl.split(x_scaled)
        x0, x2 = tl.split(tl.reshape(x_lo, [N_QUADS, 2]))
        x1, x3 = tl.split(tl.reshape(x_hi, [N_QUADS, 2]))
        quad_id = (row * (rk_tot * 16) + (col0 // 4) + offs_quad).to(tl.int32)
        u0, u1, u2, u3 = tl.rand4x(sr_seed, quad_id, n_rounds=7)
        lo = tl.reshape(tl.join(_sr_e2m1_f32(x0, u0), _sr_e2m1_f32(x2, u2)), [HALF_BLK])
        hi = tl.reshape(tl.join(_sr_e2m1_f32(x1, u1), _sr_e2m1_f32(x3, u3)), [HALF_BLK])
        q_u8 = _pack_e2m1x2(lo, hi, USE_PTX)

        q_col0 = tl.multiple_of((col0 // 2) + tl.zeros((), dtype=tl.int64), 16)
        q_offs = q_col0 + offs_half.to(tl.int64)
        tl.store((q_row_ptr + q_col0) + offs_half, q_u8, mask=q_offs < v_half_pad64)

        rk_base = (col0 // 64) + offs_rk
        rk_mask = rk_base < rk_tot
        sf_ptrs = sf_ptr + (rm_idx * rk_tot + rk_base[:, None]) * 512 + sf_row_off + offs_k4[None, :]
        tl.store(sf_ptrs, tl.reshape(sc_fp8, [N_RK_64, 4]), mask=rk_mask[:, None])


class _CompactedChunkedSoftcapCE(torch.autograd.Function):
    """Exact-FP32 chunked lm_head + softcap + CE over active (non-ignored) tokens. Peak logits VRAM is bounded by
    ``chunk_rows * vocab_size * 2`` bytes (~206 MiB at V=201k, chunk_rows=512) regardless of sequence length."""

    @staticmethod
    def forward(
        ctx,
        active_hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        active_labels: torch.Tensor,
        inv_denom: float,
        softcap: float | None,
        return_token_accuracy: bool,
        chunk_rows: int,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_active = active_hidden.shape[0]
        vocab_size = weight.shape[0]
        device = active_hidden.device
        need_dh = grad_enabled and active_hidden.requires_grad
        need_dw = grad_enabled and weight.requires_grad
        need_db = grad_enabled and bias is not None and bias.requires_grad
        compute_grad = need_dh or need_dw or need_db

        grad_hidden = torch.empty_like(active_hidden) if need_dh else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        grad_bias = torch.zeros_like(bias, dtype=torch.float32) if need_db else None

        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_hits = torch.zeros((), device=device, dtype=torch.float32)

        has_softcap = softcap is not None
        softcap_f = float(softcap) if has_softcap else 0.0
        block_size = min(4096, max(128, triton.next_power_of_2(vocab_size)))
        num_warps = 8 if block_size >= 2048 else 4

        h_w = active_hidden if active_hidden.dtype == weight.dtype else active_hidden.to(weight.dtype)
        lm_pair, eff_chunk_rows = (
            get_lm_head_lowp_weight_pair(weight, n_active, base_chunk_rows=chunk_rows)
            if (not need_dw and bias is None)
            else (None, chunk_rows)
        )
        can_fuse_ce_mxfp8 = (
            lm_pair is not None
            and lm_pair.bwd_fmt == "mxfp8"
            and need_dh
            and not need_dw
            and not need_db
            and block_size >= 128
        )
        can_fuse_ce_nvfp4 = (
            lm_pair is not None
            and lm_pair.bwd_fmt == "nvfp4"
            and need_dh
            and not need_dw
            and not need_db
            and block_size >= 128
        )
        can_fuse_ce = can_fuse_ce_mxfp8 or can_fuse_ce_nvfp4
        align_k = 64 if can_fuse_ce_nvfp4 else 128
        vocab_pad = ((vocab_size + align_k - 1) // align_k) * align_k
        rk_total = vocab_pad // align_k
        w_bf16 = (
            get_lm_head_bf16_padded_weight(weight)
            if (
                (lm_pair is None or getattr(lm_pair, "fwd_fmt", None) == "bf16")
                and not need_dw
                and bias is None
                and weight.is_cuda
            )
            else None
        )
        sr_seed_counter = _ensure_sr_seed_counter(device) if can_fuse_ce_nvfp4 else None
        block_size_fp4 = min(2048, max(128, triton.next_power_of_2(vocab_size)))
        num_warps_fp4 = 8 if block_size_fp4 >= 1024 else 4
        opt_ce = can_fuse_ce_mxfp8 and inkling_router_lora_opt_enabled() and active_hidden.is_cuda
        fold_lse_reduces = softcap_ce_amax_opt_enabled()
        inv_softcap_f = (1.0 / softcap_f) if has_softcap else 0.0
        if opt_ce and n_active > 4096:
            sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
            n_tiles_h = max(1, (weight.shape[1] + 127) // 128)
            wave_chunk_rows = max(128, (sm_count // n_tiles_h) * 128)
            if wave_chunk_rows < eff_chunk_rows:
                eff_chunk_rows = wave_chunk_rows

        loss_all = torch.empty((n_active,), device=device, dtype=torch.float32) if opt_ce else None
        hit_all = (
            torch.empty((n_active,), device=device, dtype=torch.float32)
            if (opt_ce and return_token_accuracy)
            else loss_all
        )

        for start in range(0, n_active, eff_chunk_rows):
            end = min(start + eff_chunk_rows, n_active)
            m_rows = end - start
            h_c = h_w[start:end]
            y_c = active_labels[start:end].contiguous()

            if lm_pair is not None and getattr(lm_pair, "fwd_fmt", None) != "bf16":
                raw = dense_lowp_mm_fwd(h_c, lm_pair)
            elif can_fuse_ce and w_bf16 is not None and w_bf16.shape[0] <= vocab_pad:
                # 64/128-col-aligned ldC + align8 padded weight unlocks SM120 nvjet BF16 GEMM (0.000% fwd drift).
                w_n = w_bf16.shape[0]
                raw_buf = torch.empty((m_rows, vocab_pad), device=device, dtype=h_c.dtype)
                torch.mm(h_c, w_bf16.t(), out=raw_buf[:, :w_n])
                if w_n < vocab_pad and not opt_ce:
                    raw_buf[:, w_n:].zero_()
                raw = raw_buf[:, :vocab_size]
                del raw_buf
            elif can_fuse_ce and vocab_pad > vocab_size and bias is None:
                raw_buf = torch.empty((m_rows, vocab_pad), device=device, dtype=h_c.dtype)
                torch.mm(h_c, weight.t(), out=raw_buf[:, :vocab_size])
                if not opt_ce:
                    raw_buf[:, vocab_size:].zero_()
                raw = raw_buf[:, :vocab_size]
                del raw_buf
            elif w_bf16 is not None and w_bf16.shape[0] > vocab_size:
                raw = torch.mm(h_c, w_bf16.t())[:, :vocab_size]
            elif opt_ce and bias is None and (m_rows % 8) != 0:
                m_pad = ((m_rows + 7) // 8) * 8
                h_pad = F.pad(h_c, (0, 0, 0, m_pad - m_rows))
                raw = torch.mm(h_pad, weight.t())[:m_rows]
            else:
                raw = F.linear(h_c, weight, bias)
            if raw.stride(-1) != 1:
                raw = raw.contiguous()

            if loss_all is not None:
                loss_1d = loss_all[start:end]
                hit_1d = hit_all[start:end] if (return_token_accuracy and hit_all is not None) else loss_1d
            else:
                loss_1d = torch.empty((m_rows,), device=device, dtype=torch.float32)
                hit_1d = (
                    torch.empty((m_rows,), device=device, dtype=torch.float32) if return_token_accuracy else loss_1d
                )

            raw_stride0 = raw.stride(0)
            n_cols_load = min(raw_stride0, vocab_pad)
            if can_fuse_ce_nvfp4 and raw_stride0 % 16 == 0 and n_cols_load >= vocab_size and n_cols_load % 16 == 0:
                rm = (m_rows + 127) // 128
                lse_1d = torch.empty((m_rows,), device=device, dtype=torch.float32)
                amax_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
                _softcap_ce_lse_amax_kernel[(m_rows,)](
                    raw,
                    y_c,
                    loss_1d,
                    hit_1d,
                    lse_1d,
                    amax_i32,
                    sr_seed_counter,
                    raw_stride0,
                    m_rows,
                    vocab_size,
                    n_cols_load,
                    inv_denom,
                    softcap_f,
                    HAS_SOFTCAP=has_softcap,
                    RETURN_HITS=return_token_accuracy,
                    BLOCK_SIZE=block_size,
                    FOLD_REDUCES=fold_lse_reduces,
                    PREFETCH_CHUNK=fold_lse_reduces,
                    num_warps=num_warps,
                    num_stages=1,
                )
                total_loss = total_loss + loss_1d.sum()
                if return_token_accuracy:
                    total_hits = total_hits + hit_1d.sum()
                pts = torch.empty((1,), device=device, dtype=torch.float32)
                q_u8 = torch.empty((m_rows, rk_total * 32), device=device, dtype=torch.uint8)
                sf_fp8 = torch.empty((rm, rk_total, 32, 4, 4), device=device, dtype=torch.float8_e4m3fn)
                _softcap_ce_to_nvfp4_sr_kernel[(rm * 128,)](
                    raw,
                    y_c,
                    lse_1d,
                    amax_i32,
                    pts,
                    sr_seed_counter,
                    q_u8,
                    sf_fp8,
                    raw_stride0,
                    m_rows,
                    vocab_size,
                    n_cols_load,
                    vocab_pad,
                    rk_total,
                    inv_denom,
                    softcap_f,
                    HAS_SOFTCAP=has_softcap,
                    USE_PTX=raw.is_cuda,
                    BLOCK_SIZE=block_size_fp4,
                    num_warps=num_warps_fp4,
                    num_stages=1,
                )
                del raw, lse_1d, amax_i32
                dh_c = dense_lowp_mm_bwd_nvfp4_prequant(q_u8, sf_fp8, pts, lm_pair, out_dtype=grad_hidden.dtype)
                del q_u8, sf_fp8, pts
                grad_hidden[start:end] = dh_c
                continue
            if can_fuse_ce_mxfp8 and raw_stride0 % 16 == 0 and n_cols_load >= vocab_size and n_cols_load % 16 == 0:
                rm = (m_rows + 127) // 128
                q_f8 = torch.empty((m_rows, vocab_pad), device=device, dtype=torch.float8_e4m3fn)
                sf_u8 = torch.empty((rm, rk_total, 32, 4, 4), device=device, dtype=torch.uint8)
                if opt_ce:
                    _softcap_ce_to_mxfp8_opt_kernel[(rm * 128,)](
                        raw,
                        y_c,
                        loss_1d,
                        hit_1d,
                        q_f8,
                        sf_u8.view(torch.uint32),
                        raw_stride0,
                        m_rows,
                        vocab_size,
                        n_cols_load,
                        vocab_pad,
                        rk_total,
                        inv_denom,
                        softcap_f,
                        inv_softcap_f,
                        HAS_SOFTCAP=has_softcap,
                        RETURN_HITS=return_token_accuracy,
                        BLOCK_SIZE=block_size,
                        num_warps=num_warps,
                        num_stages=2,
                    )
                else:
                    _softcap_ce_to_mxfp8_kernel[(rm * 128,)](
                        raw,
                        y_c,
                        loss_1d,
                        hit_1d,
                        q_f8,
                        sf_u8,
                        raw_stride0,
                        m_rows,
                        vocab_size,
                        n_cols_load,
                        vocab_pad,
                        rk_total,
                        inv_denom,
                        softcap_f,
                        HAS_SOFTCAP=has_softcap,
                        RETURN_HITS=return_token_accuracy,
                        BLOCK_SIZE=block_size,
                        num_warps=num_warps,
                        num_stages=1,
                    )
                del raw
                if loss_all is None:
                    total_loss = total_loss + loss_1d.sum()
                    if return_token_accuracy:
                        total_hits = total_hits + hit_1d.sum()
                dh_c = dense_lowp_mm_bwd_mxfp8_prequant(q_f8, sf_u8, lm_pair, out_dtype=grad_hidden.dtype)
                del q_f8, sf_u8
                grad_hidden[start:end] = dh_c
                continue

            _softcap_ce_inplace_kernel[(m_rows,)](
                raw,
                y_c,
                loss_1d,
                hit_1d,
                raw_stride0,
                m_rows,
                vocab_size,
                inv_denom,
                softcap_f,
                HAS_SOFTCAP=has_softcap,
                COMPUTE_GRAD=compute_grad,
                RETURN_HITS=return_token_accuracy,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )

            if loss_all is None:
                total_loss = total_loss + loss_1d.sum()
                if return_token_accuracy:
                    total_hits = total_hits + hit_1d.sum()

            if need_dh:
                dh_c = (
                    dense_lowp_mm_bwd(raw, lm_pair)
                    if (lm_pair is not None and lm_pair.bwd_fmt != "bf16")
                    else (raw @ weight)
                )
                grad_hidden[start:end] = dh_c if dh_c.dtype == grad_hidden.dtype else dh_c.to(grad_hidden.dtype)
            if need_dw:
                grad_weight.add_(raw.T @ h_c)
            if need_db:
                grad_bias.add_(raw.float().sum(dim=0))

        if loss_all is not None:
            total_loss = loss_all.sum()
            if return_token_accuracy and hit_all is not None:
                total_hits = hit_all.sum()
        loss = total_loss * inv_denom
        token_accuracy = total_hits / float(n_active) if return_token_accuracy else total_hits
        ctx.save_for_backward(
            grad_hidden if grad_hidden is not None else torch.empty(0, device=device),
            grad_weight if grad_weight is not None else torch.empty(0, device=device),
            grad_bias if grad_bias is not None else torch.empty(0, device=device),
        )
        ctx.flags = (need_dh, need_dw, need_db, weight.dtype, bias.dtype if bias is not None else None)
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_hidden, grad_weight, grad_bias = ctx.saved_tensors
        need_dh, need_dw, need_db, w_dtype, b_dtype = ctx.flags
        scale_f = grad_loss.float()
        dh = (grad_hidden * scale_f.to(grad_hidden.dtype)) if need_dh else None
        dw = (grad_weight * scale_f).to(w_dtype) if need_dw else None
        db = (grad_bias * scale_f).to(b_dtype) if need_db else None
        return dh, dw, db, None, None, None, None, None, None


def _prepare_compacted_targets(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    device: torch.device,
    ignore_index: int,
    num_items_in_batch: torch.Tensor | int | float | None,
) -> tuple[torch.Tensor | None, torch.Tensor, int, float, tuple[int, ...] | int, bool] | None:
    """Precompute active target indices and ``inv_denom`` BEFORE ``self.model(...)`` runs.

    Consumes CPU-precomputed label compaction metadata when available (zero CUDA ``nonzero`` sync and zero
    ``index_select`` when all shifted targets are active), falling back to device ``nonzero`` otherwise.
    """
    if shift_labels is not None:
        flat_labels = shift_labels.reshape(-1)
        expected: tuple[int, ...] | int = flat_labels.shape[0]
        is_shift = True
    elif labels is not None and labels.ndim >= 2:
        flat_labels = labels[..., 1:].reshape(-1)
        expected = tuple(labels.shape)
        is_shift = False
    else:
        return None

    if flat_labels.device != device:
        flat_labels = flat_labels.to(device)

    cached = (
        lookup_cpu_precompacted_labels(labels)
        if (not is_shift and labels is not None and ignore_index == -100)
        else None
    )
    if cached is not None and (cached[0] is None or cached[0].device == device):
        valid_idx, n_active, all_valid = cached
        if all_valid:
            valid_idx = None
            active_labels = flat_labels.contiguous()
        else:
            active_labels = flat_labels.index_select(0, valid_idx) if n_active > 0 else flat_labels[:0]
    else:
        valid_idx = torch.nonzero(flat_labels != ignore_index, as_tuple=False).squeeze(-1)
        n_active = int(valid_idx.shape[0])
        active_labels = flat_labels.index_select(0, valid_idx) if n_active > 0 else flat_labels[:0]

    if num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            shadow = lookup_cpu_scalar_shadow(num_items_in_batch)
            denom = shadow if shadow is not None else float(num_items_in_batch.item())
        else:
            denom = float(num_items_in_batch)
    else:
        denom = float(n_active)
    inv_denom = 1.0 / max(denom, 1.0)
    return valid_idx, active_labels, n_active, inv_denom, expected, is_shift


def _compacted_chunked_softcap_ce(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    labels: torch.Tensor | None,
    *,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    return_token_accuracy: bool = False,
    chunk_rows: int = _COMPACTED_CE_CHUNK_ROWS,
    precomputed_targets: tuple[torch.Tensor | None, torch.Tensor, int, float, tuple[int, ...] | int, bool]
    | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    hidden_size = lm_head.weight.shape[-1]
    use_precomputed = False
    if precomputed_targets is not None:
        valid_idx, active_labels, n_active, inv_denom, expected, is_shift = precomputed_targets
        dev_ok = (valid_idx is None or valid_idx.device == hidden_states.device) and (
            active_labels.device == hidden_states.device
        )
        if is_shift:
            flat_hidden = hidden_states.reshape(-1, hidden_size)
            use_precomputed = flat_hidden.shape[0] == expected and dev_ok
        elif hidden_states.dim() >= 3 and tuple(hidden_states.shape[:-1]) == expected:
            flat_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_size)
            use_precomputed = dev_ok

    if use_precomputed:
        if n_active == 0:
            zero_loss = hidden_states.sum().float() * 0.0
            zero_acc = hidden_states.new_zeros((), dtype=torch.float32) if return_token_accuracy else None
            return zero_loss, zero_acc
        active_hidden = flat_hidden.contiguous() if valid_idx is None else flat_hidden.index_select(0, valid_idx)
    else:
        if shift_labels is None:
            if labels is None:
                raise ValueError("Either labels or shift_labels must be provided")
            if hidden_states.dim() >= 3 and hidden_states.shape[:-1] == labels.shape:
                flat_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_size)
                flat_labels = labels[..., 1:].reshape(-1)
            else:
                padded = F.pad(labels, (0, 1), value=ignore_index)
                flat_hidden = hidden_states.reshape(-1, hidden_size)
                flat_labels = padded[..., 1:].reshape(-1)
        else:
            flat_hidden = hidden_states.reshape(-1, hidden_size)
            flat_labels = shift_labels.reshape(-1)

        flat_labels = flat_labels.to(flat_hidden.device)
        valid_idx = torch.nonzero(flat_labels != ignore_index, as_tuple=False).squeeze(-1)
        n_active = int(valid_idx.shape[0])
        if n_active == 0:
            zero_loss = hidden_states.sum().float() * 0.0
            zero_acc = hidden_states.new_zeros((), dtype=torch.float32) if return_token_accuracy else None
            return zero_loss, zero_acc
        active_hidden = flat_hidden.index_select(0, valid_idx)
        active_labels = flat_labels.index_select(0, valid_idx)

        if num_items_in_batch is not None:
            denom = float(
                num_items_in_batch.item() if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch
            )
        else:
            denom = float(n_active)
        inv_denom = 1.0 / max(denom, 1.0)

    if active_hidden.is_cuda:
        loss, acc = _CompactedChunkedSoftcapCE.apply(
            active_hidden,
            lm_head.weight,
            lm_head.bias,
            active_labels,
            inv_denom,
            softcap,
            return_token_accuracy,
            chunk_rows,
            torch.is_grad_enabled(),
        )
        return loss, (acc if return_token_accuracy else None)

    # Pure-PyTorch CPU fallback (same exact FP32 math & compaction).
    logits = F.linear(active_hidden, lm_head.weight, lm_head.bias).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss = F.cross_entropy(logits, active_labels, ignore_index=ignore_index, reduction="sum") * inv_denom
    acc = (logits.argmax(dim=-1) == active_labels).float().mean() if return_token_accuracy else None
    return loss, acc


def _compacted_causal_lm_forward(upstream, *, has_mm_outputs: bool):
    """Exact-FP32 compacted chunked lm_head + softcap + CE when ``skip_logits=True`` (used by SFT training and
    loss-only eval). Skips masked prompt tokens, bounds logits VRAM to ~206 MiB across all sequence lengths, and
    avoids ``entropy_from_logits`` materialization while keeping unfused/eval/probe paths untouched."""

    def forward(self, *args, labels=None, logits_to_keep=0, skip_logits=None, **kwargs):
        shift_labels = kwargs.get("shift_labels")
        use_token_scaling = bool(kwargs.get("use_token_scaling", False))
        lm_head = getattr(self, "lm_head", None)
        can_use_compacted = (
            _COMPACTED_FP32_CE_ENABLED
            and bool(skip_logits)
            and logits_to_keep == 0
            and (labels is not None or shift_labels is not None)
            and not use_token_scaling
            and kwargs.get("return_dict", True) is not False
            and isinstance(lm_head, nn.Linear)
            and type(lm_head).forward is nn.Linear.forward
            and not hasattr(lm_head.weight, "_local_tensor")
            and not torch.compiler.is_compiling()
            and not (lm_head.weight.is_cuda and torch.cuda.is_current_stream_capturing())
        )
        if not can_use_compacted:
            return upstream(self, *args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)

        shift_labels = kwargs.pop("shift_labels", None)
        loss_only = {k: kwargs.pop(k) for k in _LOSS_ONLY_KWARGS if k in kwargs}
        ignore_index = loss_only.get("ignore_index", -100)
        num_items_in_batch = loss_only.get("num_items_in_batch")
        precomputed = (
            _prepare_compacted_targets(
                labels,
                shift_labels,
                device=lm_head.weight.device,
                ignore_index=ignore_index,
                num_items_in_batch=num_items_in_batch,
            )
            if logits_to_keep == 0
            else None
        )
        outputs = self.model(*args, **kwargs)
        hidden_states = inkling2_loop_modeling.slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        softcap = getattr(getattr(self, "logit_softcap", None), "softcap", None)
        loss, token_accuracy = _compacted_chunked_softcap_ce(
            hidden_states,
            lm_head,
            labels,
            shift_labels=shift_labels,
            softcap=softcap,
            ignore_index=ignore_index,
            num_items_in_batch=num_items_in_batch,
            return_token_accuracy=bool(loss_only.get("return_token_accuracy", False)),
            precomputed_targets=precomputed,
        )
        out_kwargs = {
            "loss": loss,
            "logits": None,
            "cache": outputs.cache,
            "hidden_states": outputs.hidden_states,
            "attentions": outputs.attentions,
            "router_logits": outputs.router_logits,
        }
        if has_mm_outputs:
            out_kwargs["image_outputs"] = outputs.image_outputs
            out_kwargs["video_outputs"] = outputs.video_outputs
        out = inkling2_loop_modeling.Inkling2LoopCausalLMOutputWithPast(**out_kwargs)
        if token_accuracy is not None:
            out.token_accuracy = token_accuracy
            if (
                precomputed is not None
                and shift_labels is None
                and ignore_index == -100
                and hidden_states.dim() >= 3
                and tuple(hidden_states.shape[:-1]) == precomputed[4]
            ):
                out._num_valid_tokens = precomputed[2]
        return out

    forward.__name__ = upstream.__name__
    forward.__qualname__ = upstream.__qualname__
    forward.__doc__ = upstream.__doc__
    return forward


# ---------------------------------------------------------------------------
# Packed 4-way / 6-way Frozen Base + LoRA Attention Projections (Tier 4d)
# ---------------------------------------------------------------------------


def _extract_frozen_base_and_lora(
    module: nn.Module,
) -> tuple[torch.Tensor, tuple[nn.Linear, nn.Linear, float] | None] | None:
    """Return ``(frozen_base_weight, (lora_A, lora_B, scaling) | None)`` for a plain frozen ``nn.Linear`` or a
    single-adapter vanilla PEFT ``lora.Linear`` with zero dropout, else ``None``."""
    if _is_plain_frozen_linear(module):
        return module.weight, None
    base_layer = getattr(module, "base_layer", None)
    if base_layer is None or not _is_plain_frozen_linear(base_layer):
        return None
    if getattr(module, "merged", False) or getattr(module, "disable_adapters", False):
        return None
    lora_variant = getattr(module, "lora_variant", None)
    active = getattr(module, "active_adapters", ())
    if len(active) != 1:
        return None
    adapter = active[0]
    if lora_variant and adapter in lora_variant:
        return None
    lora_a_map = getattr(module, "lora_A", None)
    lora_b_map = getattr(module, "lora_B", None)
    dropout_map = getattr(module, "lora_dropout", None)
    scaling_map = getattr(module, "scaling", None)
    if (
        lora_a_map is None
        or lora_b_map is None
        or dropout_map is None
        or scaling_map is None
        or adapter not in lora_a_map
        or adapter not in lora_b_map
    ):
        return None
    if not isinstance(dropout_map[adapter], nn.Identity):
        return None
    lora_a = lora_a_map[adapter]
    lora_b = lora_b_map[adapter]
    if type(lora_a) is not nn.Linear or lora_a.bias is not None:
        return None
    if type(lora_b) is not nn.Linear or lora_b.bias is not None:
        return None
    if hasattr(lora_a.weight, "_local_tensor") or hasattr(lora_b.weight, "_local_tensor"):
        return None
    return base_layer.weight, (lora_a, lora_b, float(scaling_map[adapter]))


def _get_packed_attn_projs(attn: nn.Module, include_kv: bool):
    """Cache concatenated frozen base weights ``[W_q; W_r; W_sink; W_ogate (; W_k; W_v)]`` for one attention module."""
    q_info = _extract_frozen_base_and_lora(attn.q_proj.linear)
    r_info = _extract_frozen_base_and_lora(attn.relative_position_bias.linear)
    s_info = _extract_frozen_base_and_lora(attn.sink_proj)
    g_info = _extract_frozen_base_and_lora(attn.o_proj.gate_proj)
    if q_info is None or r_info is None or s_info is None or g_info is None:
        return None
    if s_info[1] is not None or g_info[1] is not None:
        return None
    infos = [q_info, r_info, s_info, g_info]
    if include_kv:
        k_info = _extract_frozen_base_and_lora(attn.k_proj.linear)
        v_info = _extract_frozen_base_and_lora(attn.v_proj.linear)
        if k_info is None or v_info is None:
            return None
        infos.extend([k_info, v_info])
    ws = tuple(info[0] for info in infos)
    dtype, device = ws[0].dtype, ws[0].device
    if any(w.dtype != dtype or w.device != device for w in ws):
        return None
    cache_map = getattr(attn, "_packed_attn_projs_cache", None)
    if not isinstance(cache_map, dict):
        cache_map = {}
        attn._packed_attn_projs_cache = cache_map
    cached = cache_map.get(include_kv)
    if torch.compiler.is_compiling():
        if cached is not None:
            w_cat, splits = cached[1]
            return w_cat, splits, tuple(info[1] for info in infos)
        return None
    key = (include_kv, tuple(w.data_ptr() for w in ws), dtype, device)
    if cached is None or cached[0] != key:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        w_cat = torch.cat([w.detach() for w in ws], dim=0).contiguous()
        register_static_tensor(w_cat)
        splits = tuple(w.shape[0] for w in ws)
        cached = (key, (w_cat, splits))
        cache_map[include_kv] = cached
    w_cat, splits = cached[1]
    loras = tuple(info[1] for info in infos)
    return w_cat, splits, loras


def _packed_base_and_lora_fwd_raw(
    x_2d: torch.Tensor,
    w_cat: torch.Tensor,
    splits: tuple[int, ...],
    lora_indices: tuple[int, ...],
    scaling: float,
    ab_weights: tuple[torch.Tensor, ...],
) -> tuple[list[torch.Tensor], torch.Tensor, tuple[int, ...], object | None]:
    """Default BF16 packed base GEMM + packed LoRA A + zero-pointwise addmm (upgraded to MXFP8/B4 by cuda_graph_decoder)."""
    n_lora = len(lora_indices)
    a_ws = ab_weights[0::2]
    b_ws = ab_weights[1::2]
    ranks = tuple(a.shape[0] for a in a_ws)

    base_all = torch.mm(x_2d, w_cat.t())
    if n_lora > 0:
        a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
        h_all = torch.mm(x_2d, a_cat.t())
        outs = fused_lora_fwd_b_add_inplace_packed(base_all, h_all, b_ws, splits, lora_indices, scaling)
    else:
        outs = list(base_all.split(splits, dim=-1))
        h_all = torch.empty(0, device=x_2d.device, dtype=x_2d.dtype)
    return outs, h_all, ranks, None


def _packed_base_and_lora_bwd_from_dy(
    dy_all: torch.Tensor,
    x_2d: torch.Tensor,
    w_cat: torch.Tensor,
    h_all: torch.Tensor,
    splits: tuple[int, ...],
    lora_indices: tuple[int, ...],
    ranks: tuple[int, ...],
    scaling: float,
    ab_weights: tuple[torch.Tensor, ...],
    need_dx: bool,
    need_das: tuple[bool, ...],
    need_dbs: tuple[bool, ...],
    op_wt_bwd: object | None,
) -> tuple[torch.Tensor | None, list[torch.Tensor | None]]:
    """Default BF16 packed backward from contiguous ``dy_all`` (upgraded to MXFP8 + LoRAFusion B2/B3 by cuda_graph_decoder)."""
    del op_wt_bwd
    n_lora = len(lora_indices)
    a_ws = ab_weights[0::2]
    b_ws = ab_weights[1::2]

    dx = torch.mm(dy_all, w_cat) if need_dx else None
    ab_grads: list[torch.Tensor | None] = [None] * (2 * n_lora)
    if n_lora > 0:
        dys = dy_all.split(splits, dim=-1)
        h_list = h_all.split(ranks, dim=-1) if n_lora > 1 else (h_all,)
        z1 = dy_all[:1, :1]
        dh_list: list[torch.Tensor] = []
        for k, idx in enumerate(lora_indices):
            dy_i = dys[idx]
            h_i = h_list[k]
            a_i = a_ws[k]
            b_i = b_ws[k]
            if need_dbs[k]:
                ab_grads[2 * k + 1] = torch.addmm(z1.expand(b_i.shape), dy_i.t(), h_i, beta=0.0, alpha=scaling)
            if need_das[k] or need_dx:
                dh_i = torch.mm(dy_i, b_i)
                if need_das[k]:
                    ab_grads[2 * k] = torch.addmm(z1.expand(a_i.shape), dh_i.t(), x_2d, beta=0.0, alpha=scaling)
                if need_dx:
                    dh_list.append(dh_i)
        if need_dx:
            a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
            dh_all = torch.cat(dh_list, dim=-1) if n_lora > 1 else dh_list[0]
            dx = torch.addmm(dx, dh_all, a_cat, beta=1.0, alpha=scaling)
    return dx, ab_grads


class _FusedShortConvNormFn(torch.autograd.Function):
    """Exact 0-save frozen ``ShortConv + L2Clip/UnweightedRMSNorm`` returning ``[B, H_KV, S, D]`` contiguous."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_use: torch.Tensor,
        conv1d_weight: torch.Tensor,
        seq_idx: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        is_l2_clip: bool,
        num_kv_heads: int,
        norm_param: float,
    ) -> torch.Tensor:
        out, stat, _ = fused_short_conv_norm_fwd(
            x,
            conv1d_weight,
            is_l2_clip=is_l2_clip,
            num_kv_heads=num_kv_heads,
            norm_param=norm_param,
            seq_idx=seq_idx,
            conv_mask=conv_mask,
            w_use=w_use,
        )
        empty = torch.empty(0, device=x.device)
        ctx.save_for_backward(
            out, stat, w_use, seq_idx if seq_idx is not None else empty, conv_mask if conv_mask is not None else empty
        )
        ctx.meta = (is_l2_clip, conv1d_weight.shape[-1], float(norm_param), seq_idx is not None, conv_mask is not None)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        out, stat, w_use, seq_s, cm_s = ctx.saved_tensors
        is_l2_clip, k_size, norm_param, has_seq, has_cm = ctx.meta
        dx = fused_short_conv_norm_bwd(
            out,
            grad_out,
            stat,
            w_use,
            is_l2_clip=is_l2_clip,
            k_size=k_size,
            threshold=norm_param if is_l2_clip else 0.0,
            seq_idx=seq_s if has_seq else None,
            conv_mask=cm_s if has_cm else None,
        )
        return dx, None, None, None, None, None, None, None


class _FusedDynShortConvNormFn(torch.autograd.Function):
    """Exact rank-compact ``DynamicShortConv + L2Clip/UnweightedRMSNorm`` returning ``[B, H_KV, S, D]`` contiguous."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dyn_w: torch.Tensor,
        static_w: torch.Tensor,
        seq_idx: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        is_l2_clip: bool,
        norm_param: float,
    ) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        out, stat = fused_dyn_short_conv_norm_fwd(
            x_c,
            dyn_w,
            static_w,
            is_l2_clip=is_l2_clip,
            norm_param=norm_param,
            seq_idx=seq_idx,
            conv_mask=conv_mask,
        )
        empty = torch.empty(0, device=x_c.device)
        ctx.save_for_backward(
            x_c,
            dyn_w,
            static_w,
            out,
            stat,
            seq_idx if seq_idx is not None else empty,
            conv_mask if conv_mask is not None else empty,
        )
        ctx.meta = (is_l2_clip, float(norm_param), seq_idx is not None, conv_mask is not None)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = ctx.needs_input_grad[0]
        need_ddw = ctx.needs_input_grad[1]
        if not (need_dx or need_ddw):
            return None, None, None, None, None, None, None
        x_c, dyn_w, static_w, out, stat, seq_s, cm_s = ctx.saved_tensors
        is_l2_clip, norm_param, has_seq, has_cm = ctx.meta
        dx, ddw = fused_dyn_short_conv_norm_bwd(
            x_c,
            dyn_w,
            static_w,
            out,
            grad_out,
            stat,
            is_l2_clip=is_l2_clip,
            threshold=norm_param if is_l2_clip else 0.0,
            seq_idx=seq_s if has_seq else None,
            conv_mask=cm_s if has_cm else None,
            compute_dx=need_dx,
            compute_ddw=need_ddw,
        )
        return dx, ddw, None, None, None, None, None


class _FusedPackedQKVPostFn(torch.autograd.Function):
    """Fused packed QKVRO base+LoRA projection + strided Q/R/Sink L2Clip + optional K/V ShortConv+Norm,
    writing backward gradients directly into ONE preallocated contiguous ``dy_all`` (zero ``torch.cat``)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        splits: tuple[int, ...],
        lora_indices: tuple[int, ...],
        scaling: float,
        q_scale: torch.Tensor | None,
        r_scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        conv_spec: tuple | None,
        dw_k: torch.Tensor | None,
        dw_v: torch.Tensor | None,
        qrs_meta: tuple[float, float, float, float],
        *ab_weights: torch.Tensor,
    ):
        b_size, s_len, _ = x.shape
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        outs, h_all, ranks, op_wt_bwd = _packed_base_and_lora_fwd_raw(
            x_2d, w_cat, splits, lora_indices, scaling, ab_weights
        )
        q_raw = outs[0].view(b_size, s_len, splits[0])
        r_raw = outs[1].view(b_size, s_len, splits[1])
        sink_raw = outs[2].view(b_size, s_len, splits[2])
        ogate_raw = outs[3].view(b_size, s_len, splits[3])

        q_thr, r_thr, log_alpha, log_n_floor = qrs_meta
        q_out, r_out, sinks, q_norms, r_norms = fused_qrs_post_fwd(
            q_raw,
            r_raw,
            sink_raw,
            q_scale,
            r_scale,
            q_threshold=q_thr,
            r_threshold=r_thr,
            position_ids=position_ids,
            log_alpha=log_alpha,
            log_n_floor=log_n_floor,
        )

        empty = torch.empty(0, device=x.device, dtype=x.dtype)
        has_conv = conv_spec is not None
        if has_conv:
            is_dyn, h_kv, k_size, k_thr, v_eps, k_w, v_w, k_w_use, v_w_use, k_seq, v_seq, cm = conv_spec
            k_raw = outs[4].view(b_size, s_len, splits[4])
            v_raw = outs[5].view(b_size, s_len, splits[5])
            if is_dyn:
                assert dw_k is not None and dw_v is not None
                k_raw_c = k_raw if k_raw.is_contiguous() else k_raw.contiguous()
                v_raw_c = v_raw if v_raw.is_contiguous() else v_raw.contiguous()
                k_out, k_stat = fused_dyn_short_conv_norm_fwd(
                    k_raw_c,
                    dw_k,
                    k_w,
                    is_l2_clip=True,
                    norm_param=k_thr,
                    seq_idx=k_seq,
                    conv_mask=cm,
                )
                v_out, v_stat = fused_dyn_short_conv_norm_fwd(
                    v_raw_c,
                    dw_v,
                    v_w,
                    is_l2_clip=False,
                    norm_param=v_eps,
                    seq_idx=v_seq,
                    conv_mask=cm,
                )
                conv_saved = (
                    k_out,
                    k_stat,
                    k_raw_c,
                    dw_k,
                    k_w,
                    v_out,
                    v_stat,
                    v_raw_c,
                    dw_v,
                    v_w,
                    k_seq if k_seq is not None else empty,
                    v_seq if v_seq is not None else empty,
                    cm if cm is not None else empty,
                )
            else:
                k_out, k_stat, _ = fused_short_conv_norm_fwd(
                    k_raw,
                    k_w,
                    is_l2_clip=True,
                    num_kv_heads=h_kv,
                    norm_param=k_thr,
                    seq_idx=k_seq,
                    conv_mask=cm,
                    w_use=k_w_use,
                )
                v_out, v_stat, _ = fused_short_conv_norm_fwd(
                    v_raw,
                    v_w,
                    is_l2_clip=False,
                    num_kv_heads=h_kv,
                    norm_param=v_eps,
                    seq_idx=v_seq,
                    conv_mask=cm,
                    w_use=v_w_use,
                )
                conv_saved = (
                    k_out,
                    k_stat,
                    k_w_use,
                    v_out,
                    v_stat,
                    v_w_use,
                    k_seq if k_seq is not None else empty,
                    v_seq if v_seq is not None else empty,
                    cm if cm is not None else empty,
                )
            conv_meta = (True, is_dyn, k_size, k_thr, k_seq is not None, v_seq is not None, cm is not None)
        else:
            k_out = empty
            v_out = empty
            ctx.mark_non_differentiable(k_out, v_out)
            conv_saved = ()
            conv_meta = (False, False, 0, 0.0, False, False, False)

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            x_2d,
            w_cat,
            h_all,
            q_out,
            q_norms,
            r_out,
            r_norms,
            q_scale if q_scale is not None else empty,
            r_scale if r_scale is not None else empty,
            position_ids if position_ids is not None else empty,
            *conv_saved,
            *ab_weights,
        )
        ctx.meta = (
            x_shape,
            splits,
            lora_indices,
            ranks,
            scaling,
            q_scale is not None,
            r_scale is not None,
            position_ids is not None,
            qrs_meta,
            conv_meta,
            len(conv_saved),
        )
        ctx.op_wt_bwd = op_wt_bwd
        return q_out, r_out, sinks, ogate_raw, k_out, v_out

    @staticmethod
    def backward(
        ctx,
        dq_attn: torch.Tensor | None,
        dr_attn: torch.Tensor | None,
        dsinks_attn: torch.Tensor | None,
        dogate: torch.Tensor | None,
        dk_attn: torch.Tensor | None,
        dv_attn: torch.Tensor | None,
    ):
        (
            x_shape,
            splits,
            lora_indices,
            ranks,
            scaling,
            has_qs,
            has_rs,
            has_pos,
            qrs_meta,
            conv_meta,
            n_conv_saved,
        ) = ctx.meta
        n_lora = len(lora_indices)
        if (
            dq_attn is None
            and dr_attn is None
            and dsinks_attn is None
            and dogate is None
            and dk_attn is None
            and dv_attn is None
        ):
            return (None,) * (12 + 2 * n_lora)

        saved = ctx.saved_tensors
        x_2d, w_cat, h_all, q_out, q_norms, r_out, r_norms, qs_s, rs_s, pos_s = saved[:10]
        conv_saved = saved[10 : 10 + n_conv_saved]
        ab_weights = saved[10 + n_conv_saved :]

        b_size, s_len, _ = x_shape
        w_tot = sum(splits)

        off0 = 0
        off1 = off0 + splits[0]
        off2 = off1 + splits[1]
        off3 = off2 + splits[2]
        off4 = off3 + splits[3]

        # Reuse preallocated packed dy_all_3d directly when M1c already wrote d_ogate into [:, :, off3:off4].
        dogate_base = getattr(dogate, "_base", None) if dogate is not None else None
        dogate_in_place = (
            dogate is not None
            and dogate_base is not None
            and dogate_base.is_contiguous()
            and dogate_base.shape == (b_size, s_len, w_tot)
            and dogate_base.dtype == x_2d.dtype
            and dogate_base.device == x_2d.device
            and dogate.shape == (b_size, s_len, splits[3])
            and dogate.stride() == (s_len * w_tot, w_tot, 1)
            and dogate.storage_offset() == off3
        )
        if dogate_in_place:
            dy_all_3d = dogate_base
            dogate_for_copy = None
        else:
            dy_all_3d = torch.empty((b_size, s_len, w_tot), device=x_2d.device, dtype=x_2d.dtype)
            dogate_for_copy = dogate

        q_thr, r_thr, log_alpha, log_n_floor = qrs_meta
        dq_in = dq_attn if dq_attn is not None else torch.zeros_like(q_out)
        dr_in = dr_attn if dr_attn is not None else torch.zeros_like(r_out)
        if dsinks_attn is None:
            dy_all_3d[:, :, off2:off3].zero_()
        if dogate is None:
            dy_all_3d[:, :, off3:off4].zero_()

        fused_qrs_post_bwd(
            q_out,
            dq_in,
            q_norms,
            r_out,
            dr_in,
            r_norms,
            dsinks_attn,
            qs_s if has_qs else None,
            rs_s if has_rs else None,
            q_threshold=q_thr,
            r_threshold=r_thr,
            position_ids=pos_s if has_pos else None,
            log_alpha=log_alpha,
            log_n_floor=log_n_floor,
            dq_out=dy_all_3d[:, :, off0:off1],
            dr_out=dy_all_3d[:, :, off1:off2],
            dsink_out=dy_all_3d[:, :, off2:off3] if dsinks_attn is not None else None,
            dogate_in=dogate_for_copy,
            dogate_out=dy_all_3d[:, :, off3:off4] if dogate_for_copy is not None else None,
        )

        ddw_k: torch.Tensor | None = None
        ddw_v: torch.Tensor | None = None
        has_conv, is_dyn, k_size, k_thr, has_k_seq, has_v_seq, has_cm = conv_meta
        if has_conv:
            off5 = off4 + splits[4]
            if is_dyn:
                k_out, k_stat, k_raw_c, dw_k, k_w, v_out, v_stat, v_raw_c, dw_v, v_w, k_seq_s, v_seq_s, cm_s = (
                    conv_saved
                )
                k_seq = k_seq_s if has_k_seq else None
                v_seq = v_seq_s if has_v_seq else None
                cm = cm_s if has_cm else None
                if dk_attn is not None:
                    _, ddw_k = fused_dyn_short_conv_norm_bwd(
                        k_raw_c,
                        dw_k,
                        k_w,
                        k_out,
                        dk_attn,
                        k_stat,
                        is_l2_clip=True,
                        threshold=k_thr,
                        seq_idx=k_seq,
                        conv_mask=cm,
                        dx_out=dy_all_3d[:, :, off4:off5],
                        compute_dx=True,
                        compute_ddw=ctx.needs_input_grad[9],
                    )
                else:
                    dy_all_3d[:, :, off4:off5].zero_()
                if dv_attn is not None:
                    _, ddw_v = fused_dyn_short_conv_norm_bwd(
                        v_raw_c,
                        dw_v,
                        v_w,
                        v_out,
                        dv_attn,
                        v_stat,
                        is_l2_clip=False,
                        seq_idx=v_seq,
                        conv_mask=cm,
                        dx_out=dy_all_3d[:, :, off5:w_tot],
                        compute_dx=True,
                        compute_ddw=ctx.needs_input_grad[10],
                    )
                else:
                    dy_all_3d[:, :, off5:w_tot].zero_()
            else:
                k_out, k_stat, k_w_use, v_out, v_stat, v_w_use, k_seq_s, v_seq_s, cm_s = conv_saved
                k_seq = k_seq_s if has_k_seq else None
                v_seq = v_seq_s if has_v_seq else None
                cm = cm_s if has_cm else None
                if dk_attn is not None:
                    fused_short_conv_norm_bwd(
                        k_out,
                        dk_attn,
                        k_stat,
                        k_w_use,
                        is_l2_clip=True,
                        k_size=k_size,
                        threshold=k_thr,
                        seq_idx=k_seq,
                        conv_mask=cm,
                        dx_out=dy_all_3d[:, :, off4:off5],
                    )
                else:
                    dy_all_3d[:, :, off4:off5].zero_()
                if dv_attn is not None:
                    fused_short_conv_norm_bwd(
                        v_out,
                        dv_attn,
                        v_stat,
                        v_w_use,
                        is_l2_clip=False,
                        k_size=k_size,
                        seq_idx=v_seq,
                        conv_mask=cm,
                        dx_out=dy_all_3d[:, :, off5:w_tot],
                    )
                else:
                    dy_all_3d[:, :, off5:w_tot].zero_()

        need_dx = ctx.needs_input_grad[0]
        need_das = tuple(ctx.needs_input_grad[12 + 2 * k] for k in range(n_lora))
        need_dbs = tuple(ctx.needs_input_grad[12 + 2 * k + 1] for k in range(n_lora))
        dx, ab_grads = _packed_base_and_lora_bwd_from_dy(
            dy_all_3d.view(b_size * s_len, w_tot),
            x_2d,
            w_cat,
            h_all,
            splits,
            lora_indices,
            ranks,
            scaling,
            ab_weights,
            need_dx,
            need_das,
            need_dbs,
            ctx.op_wt_bwd,
        )
        dx_out = dx.reshape(x_shape) if dx is not None else None
        return (dx_out, None, None, None, None, None, None, None, None, ddw_k, ddw_v, None, *ab_grads)


def _has_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
        or hasattr(mod, "_hf_hook")
    )


def _extract_kv_conv_norm_spec(
    proj: nn.Module,
    *,
    is_key: bool,
    b_size: int,
    s_len: int,
    conv_mask: torch.Tensor | None,
) -> tuple | None:
    """Validate and extract fused ``(ShortConv|DynamicShortConv) + (L2Clip|UnweightedRMSNorm)`` spec for K or V."""
    sconv = getattr(proj, "sconv", None)
    norm = getattr(proj, "norm", None)
    lin = getattr(proj, "linear", None)
    if (
        sconv is None
        or norm is None
        or lin is None
        or _has_hooks(proj)
        or _has_hooks(lin)
        or _has_hooks(sconv)
        or _has_hooks(norm)
    ):
        return None
    if conv_mask is not None and not (conv_mask.ndim == 2 and conv_mask.shape == (b_size, s_len)):
        return None
    positions = getattr(sconv, "document_positions", None)
    if positions is not None and not (
        positions.dim() == 2 and positions.shape[0] in (1, b_size) and positions.shape[1] == s_len
    ):
        return None
    base_lin = getattr(lin, "base_layer", lin)
    out_features = int(getattr(base_lin, "out_features", 0))
    d_dim = int(getattr(proj, "head_dim", 0))
    if (
        d_dim <= 0
        or d_dim > 256
        or d_dim != triton.next_power_of_2(d_dim)
        or out_features <= 0
        or out_features % d_dim != 0
    ):
        return None
    h_kv = out_features // d_dim

    if is_key:
        if not hasattr(norm, "threshold") or hasattr(norm, "scale") or hasattr(norm, "log_scale"):
            return None
        norm_param = float(norm.threshold)
    else:
        if not hasattr(norm, "eps") or hasattr(norm, "weight"):
            return None
        norm_param = float(norm.eps)

    if hasattr(sconv, "static_weight"):
        # DynamicShortConvolution
        sw = sconv.static_weight
        k_size = int(sconv.conv_kernel_size)
        if sw.requires_grad or hasattr(sw, "_local_tensor") or k_size > 8 or int(sconv.num_heads) != h_kv:
            return None
        seq_idx = _document_seq_idx(positions, b_size) if positions is not None else None
        return (True, h_kv, k_size, norm_param, sw, None, seq_idx)

    conv1d = getattr(sconv, "conv1d", None)
    if (
        conv1d is None
        or _has_hooks(conv1d)
        or conv1d.bias is not None
        or conv1d.weight.requires_grad
        or hasattr(conv1d.weight, "_local_tensor")
        or int(sconv.conv_kernel_size) > 8
    ):
        return None
    seq_idx = _document_seq_idx(positions, b_size) if positions is not None else None
    w_nomask, w_raw = _get_frozen_short_conv_weights(conv1d.weight)
    w_use = w_raw if conv_mask is not None else w_nomask
    return (False, h_kv, int(sconv.conv_kernel_size), norm_param, conv1d.weight, w_use, seq_idx)


def _extract_qrs_post_spec(
    attn: nn.Module,
    b_size: int,
    s_len: int,
    position_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[float, float, float, float]] | None:
    """Validate and extract frozen ``Q + R + Sink`` post-QKV spec (returns ``None`` to fall back safely)."""
    q_norm = attn.q_proj.norm
    r_norm = attn.relative_position_bias.norm
    if _has_hooks(q_norm) or _has_hooks(r_norm):
        return None
    q_scale = getattr(q_norm, "scale", None)
    r_scale = getattr(r_norm, "scale", None)
    if (
        q_scale is None
        or r_scale is None
        or q_scale.requires_grad
        or r_scale.requires_grad
        or hasattr(q_scale, "_local_tensor")
        or hasattr(r_scale, "_local_tensor")
    ):
        return None
    d_dim = int(q_scale.shape[1])
    d_rel = int(r_scale.shape[1])
    if (
        d_dim != triton.next_power_of_2(d_dim)
        or d_rel != triton.next_power_of_2(d_rel)
        or d_dim > 256
        or d_rel > 64
        or int(q_scale.shape[0]) != int(r_scale.shape[0])
    ):
        return None
    q_has_log = hasattr(q_norm, "log_scale")
    r_has_log = hasattr(r_norm, "log_scale")
    if q_has_log != r_has_log:
        return None
    if q_has_log:
        if (
            position_ids is None
            or position_ids.dim() != 2
            or position_ids.shape[0] not in (1, b_size)
            or position_ids.shape[1] != s_len
        ):
            return None
        q_alpha = float(q_norm.log_scale.log_scaling_alpha)
        q_floor = float(q_norm.log_scale.log_scaling_n_floor)
        if q_alpha != float(r_norm.log_scale.log_scaling_alpha) or q_floor != float(
            r_norm.log_scale.log_scaling_n_floor
        ):
            return None
        return (
            q_scale,
            r_scale,
            position_ids,
            (float(q_norm.l2_clip.threshold), float(r_norm.l2_clip.threshold), q_alpha, q_floor),
        )
    return q_scale, r_scale, None, (float(q_norm.threshold), float(r_norm.threshold), 0.0, 8192.0)


class _FusedPackedBaseAndLoraFn(torch.autograd.Function):
    """Fused 4-way/6-way frozen base GEMM + packed LoRA ``A`` GEMM + zero-pointwise cuBLAS ``addmm`` epilogue
    (forward and backward) when ``x``, ``w_cat``, and all active LoRA ``A``/``B`` weights share the same dtype
    and identical scaling."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat: torch.Tensor,
        splits: tuple[int, ...],
        lora_indices: tuple[int, ...],
        scaling: float,
        *ab_weights: torch.Tensor,
    ):
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1])
        base_all = torch.mm(x_2d, w_cat.t())

        n_lora = len(lora_indices)
        a_ws = ab_weights[0::2]
        b_ws = ab_weights[1::2]
        ranks = tuple(a.shape[0] for a in a_ws)

        if n_lora > 0:
            a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
            h_all = torch.mm(x_2d, a_cat.t())
            outs = fused_lora_fwd_b_add_inplace_packed(base_all, h_all, b_ws, splits, lora_indices, scaling)
        else:
            outs = list(base_all.split(splits, dim=-1))
            h_all = torch.empty(0, device=x.device, dtype=x.dtype)

        ctx.save_for_backward(x_2d, w_cat, h_all, *ab_weights)
        ctx.meta = (x_shape, splits, lora_indices, ranks, scaling)
        return tuple(o.reshape(*x_shape[:-1], s) for o, s in zip(outs, splits, strict=True))

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d, w_cat, h_all = saved[0], saved[1], saved[2]
        ab_weights = saved[3:]
        x_shape, splits, lora_indices, ranks, scaling = ctx.meta
        n_lora = len(lora_indices)
        a_ws = ab_weights[0::2]
        b_ws = ab_weights[1::2]

        dys = [g.reshape(-1, s) for g, s in zip(grad_outs, splits, strict=True)]
        dy_all = torch.cat(dys, dim=-1)
        need_dx = ctx.needs_input_grad[0]
        dx = torch.mm(dy_all, w_cat) if need_dx else None

        ab_grads: list[torch.Tensor | None] = [None] * (2 * n_lora)
        if n_lora > 0:
            h_list = h_all.split(ranks, dim=-1) if n_lora > 1 else (h_all,)
            z1 = dys[0][:1, :1]
            dh_list: list[torch.Tensor] = []
            for k, idx in enumerate(lora_indices):
                dy_i = dys[idx]
                h_i = h_list[k]
                a_i = a_ws[k]
                b_i = b_ws[k]
                need_da = ctx.needs_input_grad[5 + 2 * k]
                need_db = ctx.needs_input_grad[5 + 2 * k + 1]
                if need_db:
                    ab_grads[2 * k + 1] = torch.addmm(z1.expand(b_i.shape), dy_i.t(), h_i, beta=0.0, alpha=scaling)
                if need_da or need_dx:
                    dh_i = torch.mm(dy_i, b_i)
                    if need_da:
                        ab_grads[2 * k] = torch.addmm(z1.expand(a_i.shape), dh_i.t(), x_2d, beta=0.0, alpha=scaling)
                    if need_dx:
                        dh_list.append(dh_i)
            if need_dx:
                a_cat = torch.cat(a_ws, dim=0) if n_lora > 1 else a_ws[0]
                dh_all = torch.cat(dh_list, dim=-1) if n_lora > 1 else dh_list[0]
                dx = torch.addmm(dx, dh_all, a_cat, beta=1.0, alpha=scaling)

        dx_out = dx.reshape(x_shape) if dx is not None else None
        return (dx_out, None, None, None, None, *ab_grads)


def _apply_packed_base_and_lora(
    x: torch.Tensor,
    w_cat: torch.Tensor,
    splits: tuple[int, ...],
    loras: tuple[tuple[nn.Linear, nn.Linear, float] | None, ...],
) -> list[torch.Tensor]:
    """Run 1 fat frozen base GEMM + packed LoRA deltas (zero-pointwise ``addmm`` when dtypes & scales match)."""
    active_indices = tuple(i for i, spec in enumerate(loras) if spec is not None)
    if (
        active_indices
        and x.numel() > 0
        and not torch.compiler.is_compiling()
        and x.dtype == w_cat.dtype
        and all(
            loras[i][0].weight.dtype == x.dtype
            and loras[i][1].weight.dtype == x.dtype
            and loras[i][2] == loras[active_indices[0]][2]
            for i in active_indices
        )
    ):
        ab_weights: list[torch.Tensor] = []
        for i in active_indices:
            ab_weights.append(loras[i][0].weight)
            ab_weights.append(loras[i][1].weight)
        return list(
            _FusedPackedBaseAndLoraFn.apply(x, w_cat, splits, active_indices, loras[active_indices[0]][2], *ab_weights)
        )

    base_outs = list(F.linear(x, w_cat).split(splits, dim=-1))
    if not active_indices:
        return base_outs
    a_dtype = loras[active_indices[0]][0].weight.dtype
    if all(loras[i][0].weight.dtype == a_dtype for i in active_indices):
        x_lora = x if x.dtype == a_dtype else x.to(a_dtype)
        a_weights = [loras[i][0].weight for i in active_indices]
        ranks = [w.shape[0] for w in a_weights]
        if len(a_weights) > 1:
            h_all = F.linear(x_lora, torch.cat(a_weights, dim=0))
            h_list = h_all.split(ranks, dim=-1)
        else:
            h_list = (F.linear(x_lora, a_weights[0]),)
        for idx, h_i in zip(active_indices, h_list, strict=True):
            _, lora_b, scaling = loras[idx]
            out_i = base_outs[idx]
            base_outs[idx] = (out_i + F.linear(h_i, lora_b.weight) * scaling).to(out_i.dtype)
        return base_outs
    for idx in active_indices:
        lora_a, lora_b, scaling = loras[idx]
        x_lora = x if x.dtype == lora_a.weight.dtype else x.to(lora_a.weight.dtype)
        out_i = base_outs[idx]
        base_outs[idx] = (out_i + lora_b(lora_a(x_lora)) * scaling).to(out_i.dtype)
    return base_outs


def _should_use_fused_qkv_post(n_tokens: int) -> bool:
    """Fuse the post-QKV clip, norm and short convolution from ``HALO_FUSED_QKV_POST_MIN_TOKENS`` tokens on."""
    return _FUSED_L2_CLIP_ENABLED and n_tokens >= fused_qkv_post_min_tokens()


def _resolve_dense_fwd_call_site(attention, cache_offset: int) -> DenseFwdCallSite:
    """``attention``'s call site: its loop pass and its rank among the forward's layer calls in call order."""
    calls_per_layer = layer_passes(attention.config)
    loop_passes = calls_per_layer[attention.layer_idx]
    loop_pass = pass_of_cache_offset(attention.config, cache_offset) if loop_passes > 1 else 0
    return DenseFwdCallSite(
        is_interior=loop_passes > 1,
        loop_pass=loop_pass,
        loop_passes=loop_passes,
        visit=call_ordinal(calls_per_layer, attention.layer_idx, loop_pass),
        visits=sum(calls_per_layer),
    )


@contextlib.contextmanager
def _recorded_dense_fwd_call_site(attention, cache_offset: int) -> Iterator[None]:
    """Record ``attention``'s call site for ``resolve_dense_fwd_call_site`` for the length of its forward, so every
    wide dense projection it calls, packed or single, takes the same scope decision in the forward and in a
    checkpoint's recompute."""
    recorded = getattr(_model_local, "dense_fwd_call_site", None)
    if inkling_dense_fwd_nvfp4_mode() != "off":
        _model_local.dense_fwd_call_site = _resolve_dense_fwd_call_site(attention, cache_offset)
    try:
        yield
    finally:
        _model_local.dense_fwd_call_site = recorded


def resolve_dense_fwd_call_site(is_interior: bool = True) -> DenseFwdCallSite:
    """The call site the attention forward in progress recorded, else one that knows only ``is_interior``."""
    site = getattr(_model_local, "dense_fwd_call_site", None)
    return site if site is not None else DenseFwdCallSite(is_interior=is_interior)


def _packed_attention_forward(upstream, *, is_full: bool):
    """Packs frozen base projections ``[W_q; W_r; W_sink; W_ogate]`` (plus ``W_k, W_v`` on non-looped layers where
    Q/K/V share ``hidden_states``) into 1 fat GEMM + 1 packed LoRA ``A`` GEMM + fused sigmoid gate."""

    def run(self, *args, **kwargs):
        if not _PACKED_ATTN_PROJS_ENABLED:
            return upstream(self, *args, **kwargs)
        # Bind arguments cleanly for both SlidingAttention and FullAttention call signatures.
        if is_full:
            # (hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None, cache_offset=0, **kwargs)
            if args:
                return upstream(self, *args, **kwargs)
            hidden_states = kwargs.get("hidden_states")
            key_hidden_states = kwargs.get("key_hidden_states")
            value_hidden_states = kwargs.get("value_hidden_states")
            attention_mask = kwargs.get("attention_mask")
            relative_distance = kwargs.get("relative_distance")
            conv_mask = kwargs.get("conv_mask")
            cache = kwargs.get("cache")
            cache_offset = kwargs.get("cache_offset", 0)
            extra_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                not in (
                    "hidden_states",
                    "key_hidden_states",
                    "value_hidden_states",
                    "attention_mask",
                    "relative_distance",
                    "conv_mask",
                    "cache",
                    "cache_offset",
                )
            }
        else:
            # SlidingAttention: hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None, key_hidden_states=None, value_hidden_states=None, cache_offset=0
            if args:
                return upstream(self, *args, **kwargs)
            hidden_states = kwargs.get("hidden_states")
            attention_mask = kwargs.get("attention_mask")
            relative_distance = kwargs.get("relative_distance")
            conv_mask = kwargs.get("conv_mask")
            cache = kwargs.get("cache")
            key_hidden_states = kwargs.get("key_hidden_states")
            value_hidden_states = kwargs.get("value_hidden_states")
            cache_offset = kwargs.get("cache_offset", 0)
            if key_hidden_states is None:
                key_hidden_states = hidden_states
            if value_hidden_states is None:
                value_hidden_states = hidden_states
            extra_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                not in (
                    "hidden_states",
                    "attention_mask",
                    "relative_distance",
                    "conv_mask",
                    "cache",
                    "key_hidden_states",
                    "value_hidden_states",
                    "cache_offset",
                )
            }

        if (
            cache is not None
            or hidden_states is None
            or relative_distance is None
            or "position_ids" not in extra_kwargs
            or not getattr(self.relative_position_bias, "emits_compact_logits", False)
            or relative_distance.shape[-2] != relative_distance.shape[-1]
        ):
            return upstream(self, *args, **kwargs)

        same_qkv = (
            (key_hidden_states is hidden_states)
            and (value_hidden_states is hidden_states)
            and not getattr(self, "_halo_prefer_separate_kv", False)
        )
        packed = _get_packed_attn_projs(self, include_kv=same_qkv)
        if packed is None:
            return upstream(self, *args, **kwargs)

        w_cat, splits, loras = packed
        input_shape = hidden_states.shape[:-1]
        position_ids = extra_kwargs["position_ids"]
        rpb = self.relative_position_bias

        # Fused Post-QKV + Direct-Write dQKV backward (0.000% exact IEEE math, eliminates torch.cat + conv/copy round-trips).
        active_indices = tuple(i for i, spec in enumerate(loras) if spec is not None)
        lora_dtype_ok = not active_indices or (
            all(
                loras[i][0].weight.dtype == hidden_states.dtype
                and loras[i][1].weight.dtype == hidden_states.dtype
                and loras[i][2] == loras[active_indices[0]][2]
                for i in active_indices
            )
        )
        qrs_spec = (
            _extract_qrs_post_spec(self, input_shape[0], input_shape[1], position_ids)
            if (
                hidden_states.is_cuda
                and hidden_states.dim() == 3
                and _should_use_fused_qkv_post(input_shape[0] * input_shape[1])
                and hidden_states.numel() > 0
                and hidden_states.dtype == w_cat.dtype
                and lora_dtype_ok
                and not torch.compiler.is_compiling()
            )
            else None
        )

        used_fused_post = False
        if qrs_spec is not None:
            q_scale, r_scale, pos_arg, qrs_meta = qrs_spec
            b_size, s_len = input_shape[0], input_shape[1]
            conv_spec = None
            dw_k = None
            dw_v = None
            kv_ok = True
            if same_qkv:
                k_sp = _extract_kv_conv_norm_spec(
                    self.k_proj, is_key=True, b_size=b_size, s_len=s_len, conv_mask=conv_mask
                )
                v_sp = _extract_kv_conv_norm_spec(
                    self.v_proj, is_key=False, b_size=b_size, s_len=s_len, conv_mask=conv_mask
                )
                if (
                    k_sp is not None
                    and v_sp is not None
                    and k_sp[0] == v_sp[0]
                    and k_sp[1] == v_sp[1]
                    and k_sp[2] == v_sp[2]
                ):
                    is_dyn_kv, h_kv, k_size, k_thr, k_w, k_w_use, k_seq = k_sp
                    _, _, _, v_eps, v_w, v_w_use, v_seq = v_sp
                    if is_dyn_kv:
                        dw_k = (
                            self.k_proj.sconv.weight_proj(key_hidden_states).float().view(b_size, s_len, h_kv, k_size)
                        )
                        dw_v = (
                            self.v_proj.sconv.weight_proj(value_hidden_states)
                            .float()
                            .view(b_size, s_len, h_kv, k_size)
                        )
                    conv_spec = (
                        is_dyn_kv,
                        h_kv,
                        k_size,
                        k_thr,
                        v_eps,
                        k_w,
                        v_w,
                        k_w_use,
                        v_w_use,
                        k_seq,
                        v_seq,
                        conv_mask,
                    )
                else:
                    kv_ok = False

            if kv_ok:
                ab_weights: list[torch.Tensor] = []
                for i in active_indices:
                    ab_weights.append(loras[i][0].weight)
                    ab_weights.append(loras[i][1].weight)
                lora_scale = loras[active_indices[0]][2] if active_indices else 0.0
                query_states, rel_states, sinks, ogate_raw, key_states, value_states = _FusedPackedQKVPostFn.apply(
                    hidden_states,
                    w_cat,
                    splits,
                    active_indices,
                    lora_scale,
                    q_scale,
                    r_scale,
                    pos_arg,
                    conv_spec,
                    dw_k,
                    dw_v,
                    qrs_meta,
                    *ab_weights,
                )
                if not same_qkv:
                    k_sp = _extract_kv_conv_norm_spec(
                        self.k_proj, is_key=True, b_size=b_size, s_len=s_len, conv_mask=conv_mask
                    )
                    if k_sp is not None:
                        is_dyn_k, h_kv, k_size, k_thr, k_w, k_w_use, k_seq = k_sp
                        k_raw_s = self.k_proj.linear(key_hidden_states)
                        if is_dyn_k:
                            dw_k_s = (
                                self.k_proj.sconv.weight_proj(key_hidden_states)
                                .float()
                                .view(b_size, s_len, h_kv, k_size)
                            )
                            key_states = _FusedDynShortConvNormFn.apply(
                                k_raw_s, dw_k_s, k_w, k_seq, conv_mask, True, k_thr
                            )
                        else:
                            key_states = _FusedShortConvNormFn.apply(
                                k_raw_s, k_w_use, k_w, k_seq, conv_mask, True, h_kv, k_thr
                            )
                    else:
                        key_states = self.k_proj(
                            key_hidden_states,
                            cache=None,
                            conv_mask=conv_mask,
                            cache_offset=cache_offset,
                            **extra_kwargs,
                        )
                    v_sp = _extract_kv_conv_norm_spec(
                        self.v_proj, is_key=False, b_size=b_size, s_len=s_len, conv_mask=conv_mask
                    )
                    if v_sp is not None:
                        is_dyn_v, h_kv, k_size, v_eps, v_w, v_w_use, v_seq = v_sp
                        v_raw_s = self.v_proj.linear(value_hidden_states)
                        if is_dyn_v:
                            dw_v_s = (
                                self.v_proj.sconv.weight_proj(value_hidden_states)
                                .float()
                                .view(b_size, s_len, h_kv, k_size)
                            )
                            value_states = _FusedDynShortConvNormFn.apply(
                                v_raw_s, dw_v_s, v_w, v_seq, conv_mask, False, v_eps
                            )
                        else:
                            value_states = _FusedShortConvNormFn.apply(
                                v_raw_s, v_w_use, v_w, v_seq, conv_mask, False, h_kv, v_eps
                            )
                    else:
                        value_states = self.v_proj(
                            value_hidden_states,
                            cache=None,
                            conv_mask=conv_mask,
                            cache_offset=cache_offset,
                            **extra_kwargs,
                        )
                used_fused_post = True

        if not used_fused_post:
            outs = _apply_packed_base_and_lora(hidden_states, w_cat, splits, loras)

            q_raw, r_raw, sink_raw, ogate_raw = outs[0], outs[1], outs[2], outs[3]
            query_states = self.q_proj.norm(
                q_raw.view(*input_shape, -1, self.q_proj.head_dim), position_ids
            ).transpose(1, 2)

            if same_qkv:
                k_raw, v_raw = outs[4], outs[5]
                k_conv = self.k_proj.sconv(
                    k_raw,
                    key_hidden_states,
                    cache=None,
                    conv_mask=conv_mask,
                    cache_offset=cache_offset,
                    **extra_kwargs,
                )
                key_states = self.k_proj.norm(k_conv.view(*input_shape, -1, self.k_proj.head_dim)).transpose(1, 2)
                v_conv = self.v_proj.sconv(
                    v_raw,
                    value_hidden_states,
                    cache=None,
                    conv_mask=conv_mask,
                    cache_offset=cache_offset,
                    **extra_kwargs,
                )
                value_states = self.v_proj.norm(v_conv.view(*input_shape, -1, self.v_proj.head_dim)).transpose(1, 2)
            else:
                key_states = self.k_proj(
                    key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
                )
                value_states = self.v_proj(
                    value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
                )

            rel_states = rpb.norm(r_raw.view(*input_shape, rpb.num_heads, -1), position_ids)
            # Materialize the tiny [B, H, S, 1] sink tensor so saving it for attention backward does not pin the entire
            # 8600/6552-wide packed QKVRO projection output across all 48 layers (a cost that grows linearly with tokens).
            sinks = sink_raw.transpose(1, 2).unsqueeze(-1).contiguous()

        if can_use_factored_position_bias(rel_states, rpb.proj):
            position_bias = FactoredPositionBias(rel_states, rpb.proj)
        else:
            position_bias = (rel_states @ rpb.proj).transpose(1, 2)

        attention_interface = inkling2_loop_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, inkling2_loop_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            position_bias=position_bias,
            sinks=sinks,
            **extra_kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        if _FUSED_SIGMOID_GATE_ENABLED and attn_output.is_cuda and not torch.compiler.is_compiling():
            o_info = None if _has_hooks(self.o_proj.linear) else _extract_frozen_base_and_lora(self.o_proj.linear)
            if (
                o_info is not None
                and o_info[1] is not None
                and attn_output.numel() > 0
                and o_info[0].dtype
                == attn_output.dtype
                == ogate_raw.dtype
                == o_info[1][0].weight.dtype
                == o_info[1][1].weight.dtype
                and o_info[1][0].weight.shape[0] <= 64
            ):
                o_base_w, (o_lora_a, o_lora_b, o_scaling) = o_info
                pack_meta = (sum(splits), sum(splits[:3])) if used_fused_post else None
                attn_output = _FusedSigmoidGateLoraLinearFn.apply(
                    attn_output,
                    ogate_raw,
                    o_base_w,
                    o_lora_a.weight,
                    o_lora_b.weight,
                    o_scaling,
                    pack_meta,
                )
                return attn_output, attn_weights
            gated = _FusedSigmoidGate.apply(attn_output, ogate_raw)
        else:
            gated = (attn_output.float() * torch.sigmoid(ogate_raw.float())).to(attn_output.dtype)
        attn_output = self.o_proj.linear(gated)
        return attn_output, attn_weights

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        with _recorded_dense_fwd_call_site(self, kwargs.get("cache_offset", 0)):
            return run(self, *args, **kwargs)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_LAYER_SPECS = {
    "SlidingDecoderLayer": ("sliding", False),
    "FullDecoderLayer": ("full", False),
    "SlidingLoopDecoderLayer": ("sliding", True),
    "FullLoopDecoderLayer": ("full", True),
}


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    unweighted_norm = getattr(modeling, f"{prefix}UnweightedRMSNorm", None)
    if unweighted_norm is not None:
        verify_upstream_parameters(unweighted_norm.forward, ("self", "hidden_states"), "_unweighted_rms_norm_forward")
        patch_layer_forward(unweighted_norm, _unweighted_rms_norm_forward)
    l2_clip = getattr(modeling, f"{prefix}L2Clip", None)
    if l2_clip is not None:
        verify_upstream_parameters(l2_clip.forward, ("self", "hidden_states"), "_l2_clip_forward")
        patch_layer_forward(l2_clip, _l2_clip_forward)
        l2_clip._halo_compiled_wrapped = True
    scaled_l2 = getattr(modeling, f"{prefix}ScaledL2Clip", None)
    if scaled_l2 is not None:
        verify_upstream_parameters(
            scaled_l2.forward, ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
        )
        patch_layer_forward(scaled_l2, _scaled_l2_clip_forward)
    log_scaled_l2 = getattr(modeling, f"{prefix}LogScaledL2Clip", None)
    if log_scaled_l2 is not None:
        verify_upstream_parameters(
            log_scaled_l2.forward, ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
        )
        patch_layer_forward(log_scaled_l2, _log_scaled_l2_clip_forward)
    gated_out = getattr(modeling, f"{prefix}GatedOutputProjection", None)
    if gated_out is not None:
        verify_upstream_parameters(
            gated_out.forward, ("self", "attn_output", "hidden_states"), "_gated_output_projection_forward"
        )
        patch_layer_forward(gated_out, _gated_output_projection_forward)
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    # Mark both convolution classes so regional torch.compile does not shadow Theorem 2A/2C's exact Triton adjoints.
    cls("ShortConvolution")._halo_compiled_wrapped = True
    cls("DynamicShortConvolution")._halo_compiled_wrapped = True
    for name in decoder_layers:
        layer = cls(name)
        layer_kind, is_loop = _LAYER_SPECS[name]
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward, layer_kind=layer_kind, is_loop=is_loop))


def _activation_compressed_text_model_forward(upstream):
    """Wrap ``Inkling2LoopTextModel.forward`` with Theorem 1 simplex pass setup, Theorem 3 frozen-slot-0 tracking,
    and COAT FP8/NVFP4 ``saved_tensors_hooks`` when ``B*S`` exceeds the threshold (100% CUDA-Graph safe)."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        prev_in = getattr(_model_local, "in_text_model", False)
        prev_dead0 = getattr(_model_local, "dead_slot0", False)
        prev_simplex = getattr(_model_local, "simplex_ctx", None)
        prev_bs_chain = getattr(_model_local, "bs_chain", None)
        prev_u_chain = getattr(_model_local, "u_chain", None)
        _model_local.in_text_model = True
        _model_local.dead_slot0 = False
        _model_local.simplex_ctx = None
        _model_local.bs_chain = {}
        _model_local.u_chain = {}
        cache = args[3] if len(args) > 3 else kwargs.get("cache")
        use_cache_arg = args[5] if len(args) > 5 else kwargs.get("use_cache")
        eff_use_cache = bool(
            getattr(getattr(self, "config", None), "use_cache", False) if use_cache_arg is None else use_cache_arg
        )
        if getattr(self, "gradient_checkpointing", False) and self.training:
            eff_use_cache = False
        no_cache = cache is None and kwargs.get("past_key_values") is None and not eff_use_cache
        try:
            if (
                _FUSED_MSG_GATE_ENABLED
                and no_cache
                and not torch.compiler.is_compiling()
                and hasattr(self, "message_input")
                and hasattr(self, "layers")
                and hasattr(self, "config")
            ):
                loop_start = getattr(self.config, "loop_layer_index_start", None)
                loop_end = getattr(self.config, "loop_layer_index_end", None)
                if loop_start is not None and loop_end is not None and loop_end > loop_start:
                    loop_layers = self.layers[loop_start:loop_end]
                    pack = get_simplex_pass_weights(self.message_input, loop_layers)
                    if pack is not None:
                        reentrant_ckpt = tuple(
                            _layer_uses_reentrant_ckpt(layer)
                            and ((m := getattr(layer, "_halo_ckpt_pass_mask", None)) is None or any(m[1:]))
                            for layer in loop_layers
                        )
                        for idx, layer in enumerate(loop_layers):
                            layer._halo_simplex_layer_binding = (pack, idx)
                        _model_local.simplex_ctx = (id(self.message_input), pack, reentrant_ckpt)

            if (
                self.training
                and torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and not is_multi_rank_run()
                and no_cache
            ):
                input_ids = args[0] if len(args) > 0 else kwargs.get("input_ids")
                inputs_embeds = args[4] if len(args) > 4 else kwargs.get("inputs_embeds")
                if isinstance(input_ids, torch.Tensor) and input_ids.ndim >= 2:
                    num_tokens = input_ids.shape[0] * input_ids.shape[1]
                elif isinstance(inputs_embeds, torch.Tensor) and inputs_embeds.ndim >= 2:
                    num_tokens = inputs_embeds.shape[0] * inputs_embeds.shape[1]
                else:
                    num_tokens = 0
                if num_tokens > 0 and resolve_compression_mode(num_tokens) is not None:
                    with activation_compression_context(self, num_tokens):
                        return upstream(self, *args, **kwargs)
            return upstream(self, *args, **kwargs)
        finally:
            clear_bar_defer_pending()
            if isinstance(_model_local.bs_chain, dict):
                _model_local.bs_chain.clear()
            if isinstance(_model_local.u_chain, dict):
                _model_local.u_chain.clear()
            _model_local.in_text_model = prev_in
            _model_local.dead_slot0 = prev_dead0
            _model_local.simplex_ctx = prev_simplex
            _model_local.bs_chain = prev_bs_chain
            _model_local.u_chain = prev_u_chain

    forward._halo_act_compress_wrapped = True
    return forward


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    for attn_name, is_full in (("SlidingAttention", False), ("FullAttention", True)):
        attn_cls = getattr(inkling2_loop_modeling, f"Inkling2Loop{attn_name}", None)
        if attn_cls is not None and not getattr(attn_cls.forward, "_halo_packed_attn_projs", False):
            wrapped_attn = _packed_attention_forward(attn_cls.forward, is_full=is_full)
            wrapped_attn._halo_packed_attn_projs = True
            patch_layer_forward(attn_cls, wrapped_attn)
    for cls_name, has_mm in (
        ("Inkling2LoopForCausalLM", False),
        ("Inkling2LoopForConditionalGeneration", True),
    ):
        lm_cls = getattr(inkling2_loop_modeling, cls_name, None)
        if lm_cls is not None and not getattr(lm_cls.forward, "_halo_compacted_fp32_ce", False):
            wrapped = _compacted_causal_lm_forward(lm_cls.forward, has_mm_outputs=has_mm)
            wrapped._halo_compacted_fp32_ce = True
            patch_layer_forward(lm_cls, wrapped)
    text_model_cls = getattr(inkling2_loop_modeling, "Inkling2LoopTextModel", None)
    if text_model_cls is not None and not getattr(text_model_cls.forward, "_halo_act_compress_wrapped", False):
        patch_layer_forward(text_model_cls, _activation_compressed_text_model_forward(text_model_cls.forward))
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
