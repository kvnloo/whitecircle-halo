"""Dedicated SM120 Triton FlashAttention kernels for Inkling-2 relative position bias and softmax sinks.

Split fwd/bwd_dq/bwd_dkdv kernels eliminate FlexAttention register spills and d_bias atomic storms while
supporting native batched execution, fused sinks, O(1) bounds caching, and rank-16 factored bias."""

from __future__ import annotations

import logging
import weakref
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.env import env_flag, env_str
from halo.hardware import is_sm120_gpu

logger = logging.getLogger(__name__)

_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_SUPPORTED_FACTORED_D_REL = (16,)
_BOUNDS_CACHE_MAX = 8
# Maps key -> (weakref_to_pos, first_k, last_q)
_bounds_cache: dict[tuple, tuple[weakref.ref, torch.Tensor, torch.Tensor]] = {}
# Capture-scoped bounds cache (populated on Layer 0 inside torch.cuda.graph capture and cleared immediately after).
_capture_bounds_cache: dict[tuple, tuple[weakref.ref, torch.Tensor, torch.Tensor]] = {}
# Maps key -> (weakref_to_mask, valid_i8) so 48 layers share one int8 mask conversion per step.
_valid_mask_cache: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}
_capture_valid_mask_cache: dict[tuple, tuple[weakref.ref, torch.Tensor]] = {}
# Max transient bias tensor size (bytes) for hybrid recompute-bias in factored attention (2 GiB covers <= 32k).
_FACTORED_RECOMPUTE_BWD_MAX_BIAS_BYTES = 2 * (1024**3)


class FactoredPositionBias(NamedTuple):
    """Unmaterialized rank-16 relative position bias ``(rel_states [B, S, H, D_rel], proj [D_rel, EXTENT])``.

    Eliminates ``[B, H, S, EXTENT]`` bias/d_bias HBM materialization (-2.3 GiB @ 1k, -18.4 GiB @ 1024x8)
    and all 96 ``rel_states @ proj`` / ``d_bias @ proj.T`` GEMMs per step.
    """

    rel_states: torch.Tensor
    proj: torch.Tensor


_FACTORED_BIAS_AUTO_MIN_TOKENS = 4096


def _factored_bias_mode() -> str:
    return (env_str("HALO_INKLING2_FACTORED_BIAS", "auto") or "auto").strip().lower()


def can_use_factored_position_bias(rel_states: torch.Tensor, proj: torch.Tensor) -> bool:
    """Whether ``(rel_states, proj)`` can bypass ``[B, H, S, EXTENT]`` materialization on SM120.

    Default ``HALO_INKLING2_FACTORED_BIAS="auto"`` activates for ``B * S >= 4096`` (saving 9–37 GiB
    VRAM on 4k/8k/16k and ``batch=max`` with zero ``1024x1`` overhead); ``"1"``/``"0"`` force on/off.
    """
    mode = _factored_bias_mode()
    if mode in ("0", "false", "off", "no"):
        return False
    if not env_flag("HALO_INKLING2_TRITON_ATTN", True):
        return False
    if not rel_states.is_cuda or not proj.is_cuda or not is_sm120_gpu(rel_states.device):
        return False
    if torch.compiler.is_compiling():
        return False
    if rel_states.dtype not in (torch.bfloat16, torch.float16) or proj.dtype != rel_states.dtype:
        return False
    if rel_states.dim() != 4 or proj.dim() != 2:
        return False
    if mode == "auto" and (rel_states.shape[0] * rel_states.shape[1]) < _FACTORED_BIAS_AUTO_MIN_TOKENS:
        return False
    d_rel = rel_states.shape[-1]
    if d_rel not in _SUPPORTED_FACTORED_D_REL or proj.shape[0] != d_rel or proj.shape[1] <= 0:
        return False
    return not (proj.requires_grad or hasattr(proj, "_local_tensor"))


def can_use_inkling2_relative_triton_factored(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
) -> bool:
    """Whether ``inkling2_relative_triton_factored_attention`` applies to this call."""
    if not can_use_factored_position_bias(rel_states, proj):
        return False
    if not query.is_cuda or query.dtype != rel_states.dtype:
        return False
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    head_dim = query.shape[-1]
    if head_dim not in _SUPPORTED_HEAD_DIMS or key.shape[-1] != head_dim or value.shape[-1] != head_dim:
        return False
    if query.shape[1] % key.shape[1] != 0:
        return False
    b, h, s, _ = query.shape
    return rel_states.shape[0] == b and rel_states.shape[1] == s and rel_states.shape[2] == h


def clear_capture_bounds_cache() -> None:
    """Release any capture-scoped ``(first_k, last_q)`` and ``valid`` mask tensors after CUDA Graph capture."""
    _capture_bounds_cache.clear()
    _capture_valid_mask_cache.clear()


def get_valid_mask(attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    """O(1)-cached ``(attention_mask != 0).to(torch.int8).contiguous()`` shared across all 48 layers."""
    if attention_mask is None:
        return None
    if torch.compiler.is_compiling():
        return (attention_mask != 0).to(torch.int8).contiguous()
    capturing = attention_mask.is_cuda and torch.cuda.is_current_stream_capturing()
    cache = _capture_valid_mask_cache if capturing else _valid_mask_cache
    key = (id(attention_mask), attention_mask.data_ptr(), attention_mask._version, tuple(attention_mask.shape))
    entry = cache.get(key)
    if entry is not None and entry[0]() is attention_mask:
        return entry[1]
    valid = (attention_mask != 0).to(torch.int8).contiguous()
    if len(cache) >= _BOUNDS_CACHE_MAX:
        cache.clear()
    cache[key] = (weakref.ref(attention_mask), valid)
    return valid

# Zero-spill SM120 (99 KiB SMEM, 188 SMs) tile configs: (BLOCK_M, BLOCK_N, num_warps, num_stages)
DEFAULT_SM120_FWD_CFG = (64, 32, 8, 2)
# 1.5x occupancy (12 warps/SM, REG<=156, STACK:0) on sliding layers (D<=128): +14..22% on 1024x8, +8..14% on 1k/4k.
DEFAULT_SM120_FWD_SLIDING_CFG = (32, 16, 4, 2)
DEFAULT_SM120_BWD_DQ_CFG = (32, 32, 4, 2)
DEFAULT_SM120_BWD_DKDV_CFG = (32, 32, 4, 2)
# 1.5x occupancy (12 warps/SM, REG<=146, STACK:0, bit-exact) when 32x32 grid underfills 188 SMs (e.g. 1024x1: 128->256).
DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG = (32, 16, 4, 2)
_SM120_DKDV_SMALL_GRID_SM_THRESHOLD = 188


def _resolve_sm120_fwd_cfg(
    fwd_cfg: tuple[int, int, int, int],
    head_dim: int,
    window_fits_extent: bool,
) -> tuple[int, int, int, int]:
    """Select the 1.5x-occupancy ``(32, 16, 4, 2)`` forward tile on sliding layers (``D <= 128``)."""
    if fwd_cfg == DEFAULT_SM120_FWD_CFG and window_fits_extent and head_dim <= 128:
        return DEFAULT_SM120_FWD_SLIDING_CFG
    return fwd_cfg


def _resolve_sm120_dkdv_cfg(
    bwd_dkdv_cfg: tuple[int, int, int, int],
    batch: int,
    h_kv: int,
    seq_len: int,
    head_dim: int,
) -> tuple[int, int, int, int]:
    """Select the bit-exact 1.5x-occupancy ``(32, 16, 4, 2)`` dKdV tile when the 32-col grid underfills 188 SMs."""
    if (
        bwd_dkdv_cfg == DEFAULT_SM120_BWD_DKDV_CFG
        and head_dim <= 128
        and triton.cdiv(seq_len, 32) * batch * h_kv < _SM120_DKDV_SMALL_GRID_SM_THRESHOLD
    ):
        return DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG
    return bwd_dkdv_cfg


def can_use_inkling2_relative_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
) -> bool:
    """Whether ``inkling2_relative_triton_attention`` applies to this call."""
    if not env_flag("HALO_INKLING2_TRITON_ATTN", True):
        return False
    if not query.is_cuda or not is_sm120_gpu(query.device):
        return False
    if query.dtype not in (torch.bfloat16, torch.float16):
        return False
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    head_dim = query.shape[-1]
    if head_dim not in _SUPPORTED_HEAD_DIMS or key.shape[-1] != head_dim or value.shape[-1] != head_dim:
        return False
    if query.shape[1] % key.shape[1] != 0:
        return False
    return position_bias.shape[-1] > 0


def compute_key_query_bounds(
    position_ids: torch.Tensor,
    window: int | None,
    batch: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-query ``first_k[B, S]`` and per-key ``last_q[B, S]`` int32 bounds.

    Pure tensor ops, zero D2H syncs, zero dynamic shapes (100% CUDA-Graph & torch.compile safe).
    """
    device = position_ids.device
    pos = position_ids.expand(batch, length)
    index = torch.arange(length, device=device, dtype=torch.int32)

    is_start = pos == 0
    doc_start = torch.where(is_start, index, 0).cummax(dim=-1).values
    first_k = torch.maximum(doc_start, index - (window - 1)) if window is not None else doc_start

    if length > 1:
        next_starts = torch.where(is_start[:, 1:], index[1:], length)
        next_doc_start = torch.flip(
            torch.cummin(torch.flip(next_starts, dims=[-1]), dim=-1).values,
            dims=[-1],
        )
        doc_last = torch.cat(
            [next_doc_start - 1, torch.full((batch, 1), length - 1, device=device, dtype=torch.int32)],
            dim=-1,
        )
    else:
        doc_last = torch.zeros((batch, 1), device=device, dtype=torch.int32)

    last_q = torch.minimum(doc_last, index + (window - 1)) if window is not None else doc_last

    return first_k.contiguous(), last_q.contiguous()


def get_key_query_bounds(
    position_ids: torch.Tensor,
    window: int | None,
    batch: int,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(1)-cached bounds across all layers sharing ``position_ids``.

    During CUDA Graph capture, caches into the capture-scoped ``_capture_bounds_cache`` so Layer 0 computes
    ``(first_k, last_q)`` inside the graph once per window type and all remaining layers reuse it.
    """
    if torch.compiler.is_compiling():
        return compute_key_query_bounds(position_ids, window, batch, length)

    capturing = position_ids.is_cuda and torch.cuda.is_current_stream_capturing()
    cache = _capture_bounds_cache if capturing else _bounds_cache
    key = (id(position_ids), position_ids.data_ptr(), position_ids._version, window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0]() is position_ids:
        return entry[1], entry[2]

    first_k, last_q = compute_key_query_bounds(position_ids, window, batch, length)
    if len(cache) >= _BOUNDS_CACHE_MAX:
        cache.clear()
    cache[key] = (weakref.ref(position_ids), first_k, last_q)
    return first_k, last_q


@triton.jit
def _inkling2_attn_fwd_kernel(
    Q, K, V, Bias, Sinks, Out, LSE,
    FirstK, Valid,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_bb, stride_bh, stride_bm, stride_be,
    stride_sb, stride_sh, stride_sm,
    stride_ob, stride_om, stride_oh, stride_od,
    stride_lb, stride_lh, stride_lm,
    stride_fb, stride_fm,
    stride_mb, stride_mn,
    S, EXTENT,
    SM_SCALE,
    H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    WINDOW_FITS_EXTENT: tl.constexpr,
    BIAS_CONTIG_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Reverse-CTA causal scheduling: launch longest query blocks first for balanced SM waves.
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)
    h_kv = h // GQA_GROUPS

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < S

    q = tl.load(
        Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )

    fk_base = FirstK + b * stride_fb
    first_k = tl.load(fk_base + offs_m * stride_fm, mask=mask_m, other=S)
    lo_k = tl.load(fk_base + q_start * stride_fm)

    # Fused sink online softmax init: m_i = sink * LOG2E, l_i = 1.0
    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = SM_SCALE * LOG2E
    sink = tl.load(Sinks + b * stride_sb + h * stride_sh + offs_m * stride_sm, mask=mask_m, other=0.0).to(tl.float32)
    m_i = sink * LOG2E
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh
    bias_base = Bias + b * stride_bb + h * stride_bh
    valid_base = Valid + b * stride_mb
    bias_row_off = offs_m * stride_bm

    k_begin = (lo_k // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(q_start + BLOCK_M, S)

    for start_n in range(k_begin, k_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S

        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale

        dist = (offs_m[:, None] - offs_n[None, :]).to(tl.int32)
        valid_qk = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_k[:, None]) & mask_n[None, :]
        if HAS_VALID_MASK:
            v_mask = tl.load(valid_base + offs_n * stride_mn, mask=mask_n, other=0) > 0
            valid_qk = valid_qk & v_mask[None, :]

        if WINDOW_FITS_EXTENT:
            bias_mask = valid_qk & mask_m[:, None]
            safe_dist = tl.where(bias_mask, dist, 0)
            if BIAS_CONTIG_E:
                bias_off = bias_row_off[:, None] + safe_dist
            else:
                bias_off = bias_row_off[:, None] + safe_dist * stride_be
            rel = tl.load(bias_base + bias_off, mask=bias_mask, other=0.0).to(tl.float32)
            qk = qk + rel * LOG2E
        elif (q_start - (start_n + BLOCK_N - 1)) < EXTENT:
            bias_mask = valid_qk & mask_m[:, None] & (dist < EXTENT)
            safe_dist = tl.where(bias_mask, dist, 0)
            if BIAS_CONTIG_E:
                bias_off = bias_row_off[:, None] + safe_dist
            else:
                bias_off = bias_row_off[:, None] + safe_dist * stride_be
            rel = tl.load(bias_base + bias_off, mask=bias_mask, other=0.0).to(tl.float32)
            qk = qk + rel * LOG2E
        qk = tl.where(valid_qk, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc, out_dtype=tl.float32)
        m_i = m_ij

    out = (acc / l_i[:, None]).to(Out.dtype.element_ty)
    lse2 = m_i + tl.math.log2(l_i)

    tl.store(
        Out + b * stride_ob + offs_m[:, None] * stride_om + h * stride_oh + offs_d[None, :] * stride_od,
        out,
        mask=mask_m[:, None],
    )
    tl.store(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm, lse2, mask=mask_m)


@triton.jit
def _inkling2_attn_bwd_preprocess_kernel(
    Out, dO, Sinks, LSE, Delta, dSinks,
    stride_ob, stride_om, stride_oh, stride_od,
    stride_dob, stride_dom, stride_doh, stride_dod,
    stride_sb, stride_sh, stride_sm,
    stride_lb, stride_lh, stride_lm,
    stride_db, stride_dh, stride_dm,
    stride_dsb, stride_dsh, stride_dsm,
    S,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPUTE_DSINKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < S

    o = tl.load(
        Out + b * stride_ob + offs_m[:, None] * stride_om + h * stride_oh + offs_d[None, :] * stride_od,
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        dO + b * stride_dob + offs_m[:, None] * stride_dom + h * stride_doh + offs_d[None, :] * stride_dod,
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + b * stride_db + h * stride_dh + offs_m * stride_dm, delta, mask=mask_m)

    if COMPUTE_DSINKS:
        LOG2E: tl.constexpr = 1.4426950408889634
        sink = tl.load(Sinks + b * stride_sb + h * stride_sh + offs_m * stride_sm, mask=mask_m, other=0.0).to(tl.float32)
        lse2 = tl.load(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0).to(tl.float32)
        p_sink = tl.math.exp2(sink * LOG2E - lse2)
        dsink = (-p_sink * delta).to(dSinks.dtype.element_ty)
        tl.store(dSinks + b * stride_dsb + h * stride_dsh + offs_m * stride_dsm, dsink, mask=mask_m)


@triton.jit
def _inkling2_attn_bwd_dq_kernel(
    Q, K, V, Bias, dO, LSE, Delta, dQ, dBias,
    FirstK, Valid,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_bb, stride_bh, stride_bm, stride_be,
    stride_dob, stride_dom, stride_doh, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_delb, stride_delh, stride_delm,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
    stride_dbb, stride_dbh, stride_dbm, stride_dbe,
    stride_fb, stride_fm,
    stride_mb, stride_mn,
    S, EXTENT,
    SM_SCALE,
    H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    WINDOW_FITS_EXTENT: tl.constexpr,
    WRITE_DBIAS: tl.constexpr,
    BIAS_CONTIG_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)
    h_kv = h // GQA_GROUPS

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < S

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = SM_SCALE * LOG2E

    q = tl.load(
        Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )
    do = tl.load(
        dO + b * stride_dob + offs_m[:, None] * stride_dom + h * stride_doh + offs_d[None, :] * stride_dod,
        mask=mask_m[:, None],
        other=0.0,
    )
    lse2 = tl.load(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)
    Di = tl.load(Delta + b * stride_delb + h * stride_delh + offs_m * stride_delm, mask=mask_m, other=0.0)

    fk_base = FirstK + b * stride_fb
    first_k = tl.load(fk_base + offs_m * stride_fm, mask=mask_m, other=S)
    lo_k = tl.load(fk_base + q_start * stride_fm)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh
    bias_base = Bias + b * stride_bb + h * stride_bh
    dbias_base = dBias + b * stride_dbb + h * stride_dbh
    valid_base = Valid + b * stride_mb
    bias_row_off = offs_m * stride_bm
    dbias_row_off = offs_m * stride_dbm

    k_begin = (lo_k // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(q_start + BLOCK_M, S)

    for start_n in range(k_begin, k_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S

        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale

        dist = (offs_m[:, None] - offs_n[None, :]).to(tl.int32)
        valid_qk = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_k[:, None]) & mask_n[None, :]
        if HAS_VALID_MASK:
            v_mask = tl.load(valid_base + offs_n * stride_mn, mask=mask_n, other=0) > 0
            valid_qk = valid_qk & v_mask[None, :]

        if WINDOW_FITS_EXTENT:
            bias_mask = valid_qk & mask_m[:, None]
            safe_dist = tl.where(bias_mask, dist, 0)
            if BIAS_CONTIG_E:
                rel = tl.load(bias_base + bias_row_off[:, None] + safe_dist, mask=bias_mask, other=0.0).to(tl.float32)
            else:
                rel = tl.load(
                    bias_base + bias_row_off[:, None] + safe_dist * stride_be,
                    mask=bias_mask,
                    other=0.0,
                ).to(tl.float32)
            qk = qk + rel * LOG2E
        elif (q_start - (start_n + BLOCK_N - 1)) < EXTENT:
            bias_mask_ext = valid_qk & mask_m[:, None] & (dist < EXTENT)
            safe_dist_ext = tl.where(bias_mask_ext, dist, 0)
            if BIAS_CONTIG_E:
                rel = tl.load(bias_base + bias_row_off[:, None] + safe_dist_ext, mask=bias_mask_ext, other=0.0).to(tl.float32)
            else:
                rel = tl.load(
                    bias_base + bias_row_off[:, None] + safe_dist_ext * stride_be,
                    mask=bias_mask_ext,
                    other=0.0,
                ).to(tl.float32)
            qk = qk + rel * LOG2E
        p = tl.where(valid_qk, tl.math.exp2(qk - lse2[:, None]), 0.0)

        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        ds = p * (dp - Di[:, None])

        if WRITE_DBIAS:
            if WINDOW_FITS_EXTENT:
                tl.store(
                    dbias_base + dbias_row_off[:, None] + safe_dist,
                    ds.to(dBias.dtype.element_ty),
                    mask=bias_mask,
                )
            elif (q_start - (start_n + BLOCK_N - 1)) < EXTENT:
                bias_mask_w = valid_qk & mask_m[:, None] & (dist < EXTENT)
                safe_dist_w = tl.where(bias_mask_w, dist, 0)
                tl.store(
                    dbias_base + dbias_row_off[:, None] + safe_dist_w,
                    ds.to(dBias.dtype.element_ty),
                    mask=bias_mask_w,
                )

        dq = tl.dot(ds.to(k.dtype), k, dq, out_dtype=tl.float32)

    dq = (dq * SM_SCALE).to(dQ.dtype.element_ty)
    tl.store(
        dQ + b * stride_dqb + h * stride_dqh + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq,
        mask=mask_m[:, None],
    )


@triton.jit
def _inkling2_attn_bwd_dkdv_kernel(
    Q, K, V, Bias, dO, LSE, Delta, dK, dV,
    FirstK, LastQ, Valid,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_bb, stride_bh, stride_bm, stride_be,
    stride_dob, stride_dom, stride_doh, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_delb, stride_delh, stride_delm,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    stride_fb, stride_fm,
    stride_lqb, stride_lqn,
    stride_mb, stride_mn,
    S, EXTENT,
    SM_SCALE,
    H_KV: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    WINDOW_FITS_EXTENT: tl.constexpr,
    BIAS_CONTIG_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bhkv = tl.program_id(1)
    b = (pid_bhkv // H_KV).to(tl.int64)
    h_kv = (pid_bhkv % H_KV).to(tl.int64)

    k_start = pid_n * BLOCK_N
    offs_n = k_start + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < S

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = SM_SCALE * LOG2E

    k = tl.load(
        K + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=mask_n[:, None],
        other=0.0,
    )
    v = tl.load(
        V + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=mask_n[:, None],
        other=0.0,
    )

    if HAS_VALID_MASK:
        v_mask = tl.load(Valid + b * stride_mb + offs_n * stride_mn, mask=mask_n, other=0) > 0
    else:
        v_mask = mask_n

    last_n = tl.minimum(k_start + BLOCK_N - 1, S - 1)
    hi_q = tl.load(LastQ + b * stride_lqb + last_n * stride_lqn)
    q_begin = (k_start // BLOCK_M) * BLOCK_M
    q_end = tl.minimum(hi_q + 1, S)

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    fk_base = FirstK + b * stride_fb

    for g in range(0, GQA_GROUPS):
        h = h_kv * GQA_GROUPS + g
        q_base = Q + b * stride_qb + h * stride_qh
        do_base = dO + b * stride_dob + h * stride_doh
        bias_base = Bias + b * stride_bb + h * stride_bh
        lse_base = LSE + b * stride_lb + h * stride_lh
        del_base = Delta + b * stride_delb + h * stride_delh

        for start_m in range(q_begin, q_end, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < S

            # Register recycling: load Q/lse2/first_k first, defer dO/Di until after QK^T/bias/exp2 die (STACK:0).
            q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
            lse2 = tl.load(lse_base + offs_m * stride_lm, mask=mask_m, other=0.0)
            first_k = tl.load(fk_base + offs_m * stride_fm, mask=mask_m, other=S)

            qkT = tl.dot(k, tl.trans(q), out_dtype=tl.float32) * qk_scale

            distT = (offs_m[None, :] - offs_n[:, None]).to(tl.int32)
            valid_kq = (offs_n[:, None] <= offs_m[None, :]) & (offs_n[:, None] >= first_k[None, :]) & mask_m[None, :] & v_mask[:, None]
            if WINDOW_FITS_EXTENT:
                bias_mask = valid_kq & mask_n[:, None]
                safe_distT = tl.where(bias_mask, distT, 0)
                bias_col_off = offs_m * stride_bm
                if BIAS_CONTIG_E:
                    relT = tl.load(bias_base + bias_col_off[None, :] + safe_distT, mask=bias_mask, other=0.0).to(tl.float32)
                else:
                    relT = tl.load(
                        bias_base + bias_col_off[None, :] + safe_distT * stride_be,
                        mask=bias_mask,
                        other=0.0,
                    ).to(tl.float32)
                qkT = qkT + relT * LOG2E
            elif (start_m - (k_start + BLOCK_N - 1)) < EXTENT:
                bias_mask = valid_kq & mask_n[:, None] & (distT < EXTENT)
                safe_distT = tl.where(bias_mask, distT, 0)
                bias_col_off = offs_m * stride_bm
                if BIAS_CONTIG_E:
                    relT = tl.load(bias_base + bias_col_off[None, :] + safe_distT, mask=bias_mask, other=0.0).to(tl.float32)
                else:
                    relT = tl.load(
                        bias_base + bias_col_off[None, :] + safe_distT * stride_be,
                        mask=bias_mask,
                        other=0.0,
                    ).to(tl.float32)
                qkT = qkT + relT * LOG2E
            pT = tl.where(valid_kq, tl.math.exp2(qkT - lse2[None, :]), 0.0)

            do = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
            Di = tl.load(del_base + offs_m * stride_delm, mask=mask_m, other=0.0)

            dv = tl.dot(pT.to(do.dtype), do, dv, out_dtype=tl.float32)
            dpT = tl.dot(v, tl.trans(do), out_dtype=tl.float32)
            dsT = pT * (dpT - Di[None, :])
            dk = tl.dot(dsT.to(q.dtype), q, dk, out_dtype=tl.float32)

    dk = (dk * SM_SCALE).to(dK.dtype.element_ty)
    dv = dv.to(dV.dtype.element_ty)
    tl.store(
        dK + b * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk,
        mask=mask_n[:, None],
    )
    tl.store(
        dV + b * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv,
        mask=mask_n[:, None],
    )


class _Inkling2RelativeTritonFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_bias: torch.Tensor,
        sinks: torch.Tensor,
        first_k: torch.Tensor,
        last_q: torch.Tensor,
        valid: torch.Tensor | None,
        scaling: float,
        window_fits_extent: bool,
        fwd_cfg: tuple[int, int, int, int],
        bwd_dq_cfg: tuple[int, int, int, int],
        bwd_dkdv_cfg: tuple[int, int, int, int],
    ) -> torch.Tensor:
        B, H, S, D = query.shape
        H_KV = key.shape[1]
        E = position_bias.shape[-1]
        gqa_groups = H // H_KV
        sinks_3d = sinks.squeeze(-1)

        if query.stride(-1) != 1:
            query = query.contiguous()
        if key.stride(-1) != 1:
            key = key.contiguous()
        if value.stride(-1) != 1:
            value = value.contiguous()
        if position_bias.stride(-1) != 1:
            position_bias = position_bias.contiguous()

        out = torch.empty((B, S, H, D), device=query.device, dtype=query.dtype)
        lse = torch.empty((B, H, S), device=query.device, dtype=torch.float32)

        has_valid = valid is not None
        valid_buf = valid if has_valid else first_k

        bm, bn, nw, ns = _resolve_sm120_fwd_cfg(fwd_cfg, D, window_fits_extent)
        fwd_extra = {"maxnreg": 168} if (bm, bn, nw, ns) == DEFAULT_SM120_FWD_SLIDING_CFG else {}
        grid = (triton.cdiv(S, bm), B * H)
        _inkling2_attn_fwd_kernel[grid](
            query, key, value, position_bias, sinks_3d, out, lse,
            first_k, valid_buf,
            query.stride(0), query.stride(1), query.stride(2), query.stride(3),
            key.stride(0), key.stride(1), key.stride(2), key.stride(3),
            value.stride(0), value.stride(1), value.stride(2), value.stride(3),
            position_bias.stride(0), position_bias.stride(1), position_bias.stride(2), position_bias.stride(3),
            sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            first_k.stride(0), first_k.stride(1),
            valid_buf.stride(0), valid_buf.stride(1),
            S, E,
            scaling,
            H=H,
            GQA_GROUPS=gqa_groups,
            HEAD_DIM=D,
            HAS_VALID_MASK=has_valid,
            WINDOW_FITS_EXTENT=window_fits_extent,
            BIAS_CONTIG_E=position_bias.stride(3) == 1,
            BLOCK_M=bm,
            BLOCK_N=bn,
            num_warps=nw,
            num_stages=ns,
            **fwd_extra,
        )

        ctx.save_for_backward(query, key, value, position_bias, sinks_3d, out, lse, first_k, last_q, valid)
        ctx.scaling = scaling
        ctx.window_fits_extent = window_fits_extent
        ctx.bwd_dq_cfg = bwd_dq_cfg
        ctx.bwd_dkdv_cfg = bwd_dkdv_cfg
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, position_bias, sinks_3d, out, lse, first_k, last_q, valid = ctx.saved_tensors
        B, H, S, D = query.shape
        H_KV = key.shape[1]
        E = position_bias.shape[-1]
        gqa_groups = H // H_KV
        has_valid = valid is not None
        valid_buf = valid if has_valid else first_k

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        needs_dq, needs_dk, needs_dv, needs_dbias, needs_dsinks = ctx.needs_input_grad[:5]

        delta = torch.empty((B, H, S), device=query.device, dtype=torch.float32)
        if needs_dsinks:
            grad_sinks_3d = torch.empty((B, S, H), device=query.device, dtype=sinks_3d.dtype).transpose(1, 2)
        else:
            grad_sinks_3d = delta

        pre_bm = 64
        _inkling2_attn_bwd_preprocess_kernel[(triton.cdiv(S, pre_bm), B * H)](
            out, grad_out, sinks_3d, lse, delta, grad_sinks_3d,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
            sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            delta.stride(0), delta.stride(1), delta.stride(2),
            grad_sinks_3d.stride(0), grad_sinks_3d.stride(1), grad_sinks_3d.stride(2),
            S,
            H=H,
            HEAD_DIM=D,
            COMPUTE_DSINKS=needs_dsinks,
            BLOCK_M=pre_bm,
            num_warps=4,
            num_stages=1,
        )
        grad_sinks = grad_sinks_3d.unsqueeze(-1) if needs_dsinks else None

        grad_q = None
        grad_bias = None
        if needs_dq or needs_dbias:
            grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype)
            if needs_dbias:
                grad_bias = torch.zeros((B, S, H, E), device=query.device, dtype=position_bias.dtype).transpose(1, 2)
            else:
                grad_bias = position_bias
            bm, bn, nw, ns = ctx.bwd_dq_cfg
            _inkling2_attn_bwd_dq_kernel[(triton.cdiv(S, bm), B * H)](
                query, key, value, position_bias, grad_out, lse, delta, grad_q, grad_bias,
                first_k, valid_buf,
                query.stride(0), query.stride(1), query.stride(2), query.stride(3),
                key.stride(0), key.stride(1), key.stride(2), key.stride(3),
                value.stride(0), value.stride(1), value.stride(2), value.stride(3),
                position_bias.stride(0), position_bias.stride(1), position_bias.stride(2), position_bias.stride(3),
                grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                delta.stride(0), delta.stride(1), delta.stride(2),
                grad_q.stride(0), grad_q.stride(1), grad_q.stride(2), grad_q.stride(3),
                grad_bias.stride(0), grad_bias.stride(1), grad_bias.stride(2), grad_bias.stride(3),
                first_k.stride(0), first_k.stride(1),
                valid_buf.stride(0), valid_buf.stride(1),
                S, E,
                ctx.scaling,
                H=H,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=D,
                HAS_VALID_MASK=has_valid,
                WINDOW_FITS_EXTENT=ctx.window_fits_extent,
                WRITE_DBIAS=needs_dbias,
                BIAS_CONTIG_E=position_bias.stride(3) == 1,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )
            if not needs_dq:
                grad_q = None
            if not needs_dbias:
                grad_bias = None

        grad_k = None
        grad_v = None
        if needs_dk or needs_dv:
            grad_k = torch.empty((B, H_KV, S, D), device=query.device, dtype=key.dtype)
            grad_v = torch.empty((B, H_KV, S, D), device=query.device, dtype=value.dtype)
            bm, bn, nw, ns = _resolve_sm120_dkdv_cfg(ctx.bwd_dkdv_cfg, B, H_KV, S, D)
            dkdv_extra = {"maxnreg": 168} if (bm, bn, nw, ns) == DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG else {}
            _inkling2_attn_bwd_dkdv_kernel[(triton.cdiv(S, bn), B * H_KV)](
                query, key, value, position_bias, grad_out, lse, delta, grad_k, grad_v,
                first_k, last_q, valid_buf,
                query.stride(0), query.stride(1), query.stride(2), query.stride(3),
                key.stride(0), key.stride(1), key.stride(2), key.stride(3),
                value.stride(0), value.stride(1), value.stride(2), value.stride(3),
                position_bias.stride(0), position_bias.stride(1), position_bias.stride(2), position_bias.stride(3),
                grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                delta.stride(0), delta.stride(1), delta.stride(2),
                grad_k.stride(0), grad_k.stride(1), grad_k.stride(2), grad_k.stride(3),
                grad_v.stride(0), grad_v.stride(1), grad_v.stride(2), grad_v.stride(3),
                first_k.stride(0), first_k.stride(1),
                last_q.stride(0), last_q.stride(1),
                valid_buf.stride(0), valid_buf.stride(1),
                S, E,
                ctx.scaling,
                H_KV=H_KV,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=D,
                HAS_VALID_MASK=has_valid,
                WINDOW_FITS_EXTENT=ctx.window_fits_extent,
                BIAS_CONTIG_E=position_bias.stride(3) == 1,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
                **dkdv_extra,
            )
            if not needs_dk:
                grad_k = None
            if not needs_dv:
                grad_v = None

        return grad_q, grad_k, grad_v, grad_bias, grad_sinks, None, None, None, None, None, None, None, None


def inkling2_relative_triton_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    sliding_window: int | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    fwd_cfg: tuple[int, int, int, int] = DEFAULT_SM120_FWD_CFG,
    bwd_dq_cfg: tuple[int, int, int, int] = DEFAULT_SM120_BWD_DQ_CFG,
    bwd_dkdv_cfg: tuple[int, int, int, int] = DEFAULT_SM120_BWD_DKDV_CFG,
) -> torch.Tensor:
    """Drop-in fused-sink relative-bias causal/sliding/packed attention returning ``[B, S, H, D]``."""
    B, H, S, D = query.shape
    if position_ids is None:
        position_ids = torch.arange(S, device=query.device, dtype=torch.int32).unsqueeze(0)
    first_k, last_q = get_key_query_bounds(position_ids, sliding_window, B, S)
    valid = get_valid_mask(attention_mask)
    extent = position_bias.shape[-1]
    window_fits_extent = (sliding_window is not None and sliding_window <= extent) or (extent >= S)
    return _Inkling2RelativeTritonFn.apply(
        query,
        key,
        value,
        position_bias,
        sinks,
        first_k,
        last_q,
        valid,
        float(scaling),
        bool(window_fits_extent),
        fwd_cfg,
        bwd_dq_cfg,
        bwd_dkdv_cfg,
    )


def warm_inkling2_relative_triton_kernels(calls, *, dtype: torch.dtype, device: torch.device) -> None:
    """Pre-compile the SM120 Triton kernels for each attention signature (sub-second)."""
    seq = 128
    position_ids = torch.arange(seq, device=device, dtype=torch.int32).unsqueeze(0)
    mode = _factored_bias_mode()
    warm_factored = mode in ("1", "true", "on", "yes", "auto")
    warm_standard = mode not in ("1", "true", "on", "yes")
    for call in sorted(calls, key=str):
        if call.head_dim not in _SUPPORTED_HEAD_DIMS or call.heads % call.kv_heads != 0:
            continue
        q = torch.zeros((1, seq, call.heads, call.head_dim), device=device, dtype=dtype).transpose(1, 2).detach().requires_grad_()
        k = torch.zeros((1, seq, call.kv_heads, call.head_dim), device=device, dtype=dtype).transpose(1, 2).detach().requires_grad_()
        v = torch.zeros((1, seq, call.kv_heads, call.head_dim), device=device, dtype=dtype).transpose(1, 2).detach().requires_grad_()
        sinks = torch.zeros((1, seq, call.heads), device=device, dtype=dtype).transpose(1, 2).unsqueeze(-1).detach().requires_grad_()
        if warm_standard:
            bias = torch.zeros((1, seq, call.heads, call.extent), device=device, dtype=dtype).transpose(1, 2).detach().requires_grad_()
            out = inkling2_relative_triton_attention(
                q, k, v, bias, sinks, call.scaling, sliding_window=call.extent, position_ids=position_ids
            )
            out.sum().backward()
        if warm_factored:
            rel_states = torch.zeros((1, seq, call.heads, 16), device=device, dtype=dtype, requires_grad=True)
            proj = torch.zeros((16, call.extent), device=device, dtype=dtype)
            out = inkling2_relative_triton_factored_attention(
                q, k, v, rel_states, proj, sinks, call.scaling, sliding_window=call.extent, position_ids=position_ids
            )
            out.sum().backward()
    logger.info(f"Compiled SM120 Triton kernels for {len(calls)} inkling2_relative_flex signature(s) (factored_mode={mode})")


# ---------------------------------------------------------------------------
# Tier 5c: Rank-16 Factored Relative Position Bias Fusion (Tensor Core + tl.gather)
# ---------------------------------------------------------------------------

DEFAULT_SM120_FACTORED_FWD_CFG = (32, 32, 8, 2)
DEFAULT_SM120_FACTORED_BWD_DQ_CFG = (32, 16, 8, 2)
DEFAULT_SM120_FACTORED_BWD_DKDV_CFG = (32, 32, 8, 2)


@triton.jit
def _inkling2_attn_factored_fwd_kernel(
    Q, K, V, R, P, Sinks, Out, LSE,
    FirstK, Valid,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rm, stride_rh, stride_rr,
    stride_pr, stride_pe,
    stride_sb, stride_sh, stride_sm,
    stride_ob, stride_om, stride_oh, stride_od,
    stride_lb, stride_lh, stride_lm,
    stride_fb, stride_fm,
    stride_mb, stride_mn,
    S, EXTENT,
    SM_SCALE,
    H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    SLICE: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)
    h_kv = h // GQA_GROUPS

    q_start = pid_m * BLOCK_M
    local_m = tl.arange(0, BLOCK_M)
    offs_m = q_start + local_m
    offs_d = tl.arange(0, HEAD_DIM)
    offs_r = tl.arange(0, D_REL)
    offs_s = tl.arange(0, SLICE)
    local_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < S

    q = tl.load(Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    r_tile = tl.load(R + b * stride_rb + h * stride_rh + offs_m[:, None] * stride_rm + offs_r[None, :] * stride_rr, mask=mask_m[:, None], other=0.0)
    gather_idx = local_m[:, None] + (BLOCK_N - 1) - local_n[None, :]

    sink_val = tl.load(Sinks + b * stride_sb + h * stride_sh + offs_m * stride_sm, mask=mask_m, other=0.0).to(tl.float32)
    first_k = tl.load(FirstK + b * stride_fb + offs_m * stride_fm, mask=mask_m, other=S)
    min_k = tl.min(first_k, axis=0)
    max_k_excl = tl.minimum(q_start + BLOCK_M, S)

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale_log2 = SM_SCALE * LOG2E
    m_i = sink_val * LOG2E
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh
    k_start = (min_k // BLOCK_N) * BLOCK_N

    for start_n in range(k_start, max_k_excl, BLOCK_N):
        offs_n = start_n + local_n
        mask_n = offs_n < S
        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * qk_scale_log2

        d_base = q_start - (start_n + BLOCK_N - 1)
        d_offs = d_base + offs_s
        d_mask = (d_offs >= 0) & (d_offs < EXTENT)
        p_slice = tl.load(P + offs_r[:, None] * stride_pr + d_offs[None, :] * stride_pe, mask=d_mask[None, :], other=0.0)
        b_toep = tl.dot(r_tile, p_slice)
        bias = tl.gather(b_toep, gather_idx, axis=1)
        qk = qk + bias * LOG2E

        valid = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_k[:, None]) & mask_n[None, :] & mask_m[:, None]
        if HAS_VALID_MASK:
            valid_k = tl.load(Valid + b * stride_mb + offs_n * stride_mn, mask=mask_n, other=0) != 0
            valid = valid & valid_k[None, :]
        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p_w = tl.where(valid, tl.math.exp2(qk - m_ij[:, None]), 0.0)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p_w, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p_w.to(v.dtype), v, acc)
        m_i = m_ij

    inv_l = 1.0 / l_i
    out = (acc * inv_l[:, None]).to(Out.dtype.element_ty)
    lse = m_i + tl.math.log2(l_i)
    tl.store(Out + b * stride_ob + offs_m[:, None] * stride_om + h * stride_oh + offs_d[None, :] * stride_od, out, mask=mask_m[:, None])
    tl.store(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm, lse, mask=mask_m)


@triton.jit
def _inkling2_attn_factored_bwd_dq_dr_kernel(
    Q, K, V, R, P, DO, LSE, Delta, DQ, DR,
    FirstK, Valid,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rm, stride_rh, stride_rr,
    stride_pr, stride_pe,
    stride_dob, stride_dom, stride_doh, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_delb, stride_delh, stride_delm,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
    stride_drb, stride_drm, stride_drh, stride_drr,
    stride_fb, stride_fm,
    stride_mb, stride_mn,
    S, EXTENT,
    SM_SCALE,
    H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    SLICE: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    WRITE_DR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)
    h_kv = h // GQA_GROUPS

    q_start = pid_m * BLOCK_M
    local_m = tl.arange(0, BLOCK_M)
    offs_m = q_start + local_m
    offs_d = tl.arange(0, HEAD_DIM)
    offs_r = tl.arange(0, D_REL)
    offs_s = tl.arange(0, SLICE)
    local_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < S

    q = tl.load(Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    r_tile = tl.load(R + b * stride_rb + h * stride_rh + offs_m[:, None] * stride_rm + offs_r[None, :] * stride_rr, mask=mask_m[:, None], other=0.0)
    do = tl.load(DO + b * stride_dob + offs_m[:, None] * stride_dom + h * stride_doh + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
    lse = tl.load(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)
    delta = tl.load(Delta + b * stride_delb + h * stride_delh + offs_m * stride_delm, mask=mask_m, other=0.0)
    first_k = tl.load(FirstK + b * stride_fb + offs_m * stride_fm, mask=mask_m, other=S)

    min_k = tl.min(first_k, axis=0)
    max_k_excl = tl.minimum(q_start + BLOCK_M, S)

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale_log2 = SM_SCALE * LOG2E
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    if WRITE_DR:
        dr = tl.zeros([BLOCK_M, D_REL], dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh
    k_start = (min_k // BLOCK_N) * BLOCK_N

    for start_n in range(k_start, max_k_excl, BLOCK_N):
        offs_n = start_n + local_n
        mask_n = offs_n < S
        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
        d_base = q_start - (start_n + BLOCK_N - 1)
        d_offs = d_base + offs_s
        d_mask = (d_offs >= 0) & (d_offs < EXTENT)
        p_slice = tl.load(P + offs_r[:, None] * stride_pr + d_offs[None, :] * stride_pe, mask=d_mask[None, :], other=0.0)
        b_toep = tl.dot(r_tile, p_slice)
        bias = tl.gather(b_toep, local_m[:, None] + (BLOCK_N - 1) - local_n[None, :], axis=1)
        qk = qk + bias * LOG2E

        valid = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_k[:, None]) & mask_n[None, :] & mask_m[:, None]
        if HAS_VALID_MASK:
            valid_k = tl.load(Valid + b * stride_mb + offs_n * stride_mn, mask=mask_n, other=0) != 0
            valid = valid & valid_k[None, :]
        p_w = tl.where(valid, tl.math.exp2(qk - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = tl.where(valid, p_w * (dp - delta[:, None]), 0.0)
        dq = tl.dot(ds.to(k.dtype), k, dq)

        if WRITE_DR:
            inv_n = local_m[:, None] + (BLOCK_N - 1) - offs_s[None, :]
            inv_valid = (inv_n >= 0) & (inv_n < BLOCK_N)
            ds_shifted = tl.where(inv_valid, tl.gather(ds, tl.where(inv_valid, inv_n, 0), axis=1), 0.0)
            dr = tl.dot(ds_shifted.to(p_slice.dtype), tl.trans(p_slice), dr)

    dq = (dq * SM_SCALE).to(DQ.dtype.element_ty)
    tl.store(DQ + b * stride_dqb + h * stride_dqh + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd, dq, mask=mask_m[:, None])
    if WRITE_DR:
        tl.store(DR + b * stride_drb + offs_m[:, None] * stride_drm + h * stride_drh + offs_r[None, :] * stride_drr, dr.to(DR.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _inkling2_attn_factored_bwd_dkdv_kernel(
    Q, K, V, R, P, DO, LSE, Delta, DK, DV,
    FirstK, LastQ, Valid,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rm, stride_rh, stride_rr,
    stride_pr, stride_pe,
    stride_dob, stride_dom, stride_doh, stride_dod,
    stride_lb, stride_lh, stride_lm,
    stride_delb, stride_delh, stride_delm,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    stride_fb, stride_fm,
    stride_lqb, stride_lqm,
    stride_mb, stride_mn,
    S, EXTENT,
    SM_SCALE,
    H_KV: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    SLICE: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = (tl.num_programs(0) - 1) - tl.program_id(0)
    pid_bh_kv = tl.program_id(1)
    b = (pid_bh_kv // H_KV).to(tl.int64)
    h_kv = (pid_bh_kv % H_KV).to(tl.int64)

    k_start = pid_n * BLOCK_N
    local_n = tl.arange(0, BLOCK_N)
    offs_n = k_start + local_n
    local_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_r = tl.arange(0, D_REL)
    offs_s = tl.arange(0, SLICE)
    mask_n = offs_n < S

    k = tl.load(K + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    v = tl.load(V + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
    last_q = tl.load(LastQ + b * stride_lqb + offs_n * stride_lqm, mask=mask_n, other=-1)
    max_q_excl = tl.minimum(tl.max(last_q, axis=0) + 1, S)
    if HAS_VALID_MASK:
        valid_k = tl.load(Valid + b * stride_mb + offs_n * stride_mn, mask=mask_n, other=0) != 0

    gather_idx = local_m[:, None] + (BLOCK_N - 1) - local_n[None, :]
    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale_log2 = SM_SCALE * LOG2E

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    q_start_init = (k_start // BLOCK_M) * BLOCK_M
    for g in range(GQA_GROUPS):
        h = h_kv * GQA_GROUPS + g
        q_base = Q + b * stride_qb + h * stride_qh
        r_base = R + b * stride_rb + h * stride_rh
        do_base = DO + b * stride_dob + h * stride_doh
        lse_base = LSE + b * stride_lb + h * stride_lh
        delta_base = Delta + b * stride_delb + h * stride_delh

        for start_m in range(q_start_init, max_q_excl, BLOCK_M):
            offs_m = start_m + local_m
            mask_m = offs_m < S
            q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
            r_tile = tl.load(r_base + offs_m[:, None] * stride_rm + offs_r[None, :] * stride_rr, mask=mask_m[:, None], other=0.0)
            do = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
            lse = tl.load(lse_base + offs_m * stride_lm, mask=mask_m, other=0.0)
            delta = tl.load(delta_base + offs_m * stride_delm, mask=mask_m, other=0.0)
            first_k = tl.load(FirstK + b * stride_fb + offs_m * stride_fm, mask=mask_m, other=S)

            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            d_base = start_m - (k_start + BLOCK_N - 1)
            d_offs = d_base + offs_s
            d_mask = (d_offs >= 0) & (d_offs < EXTENT)
            p_slice = tl.load(P + offs_r[:, None] * stride_pr + d_offs[None, :] * stride_pe, mask=d_mask[None, :], other=0.0)
            b_toep = tl.dot(r_tile, p_slice)
            bias = tl.gather(b_toep, gather_idx, axis=1)
            qk = qk + bias * LOG2E

            valid = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_k[:, None]) & mask_n[None, :] & mask_m[:, None]
            if HAS_VALID_MASK:
                valid = valid & valid_k[None, :]
            p_w = tl.where(valid, tl.math.exp2(qk - lse[:, None]), 0.0)
            dv = tl.dot(tl.trans(p_w.to(do.dtype)), do, dv)
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(valid, p_w * (dp - delta[:, None]), 0.0)
            dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)

    dk = (dk * SM_SCALE).to(DK.dtype.element_ty)
    tl.store(DK + b * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd, dk, mask=mask_n[:, None])
    tl.store(DV + b * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd, dv.to(DV.dtype.element_ty), mask=mask_n[:, None])


class _Inkling2RelativeTritonFactoredFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor,
        first_k: torch.Tensor,
        last_q: torch.Tensor,
        valid: torch.Tensor | None,
        scaling: float,
        window_fits_extent: bool,
        fwd_cfg: tuple[int, int, int, int],
        bwd_dq_cfg: tuple[int, int, int, int],
        bwd_dkdv_cfg: tuple[int, int, int, int],
    ) -> torch.Tensor:
        B, H, S, D = query.shape
        H_KV = key.shape[1]
        gqa_groups = H // H_KV
        D_REL, E = proj.shape
        proj_c = proj if proj.stride(1) == 1 else proj.contiguous()
        sinks_3d = sinks.squeeze(-1)

        if query.stride(-1) != 1:
            query = query.contiguous()
        if key.stride(-1) != 1:
            key = key.contiguous()
        if value.stride(-1) != 1:
            value = value.contiguous()

        out = torch.empty((B, S, H, D), device=query.device, dtype=query.dtype)
        lse = torch.empty((B, H, S), device=query.device, dtype=torch.float32)

        has_valid = valid is not None
        valid_buf = valid if has_valid else first_k

        # Transient-bias forward: materializes [B, H, S, E] bias for this layer ONLY, runs the fast zero-spill
        # (64, 32, 8, 2) non-factored kernel (with distant-tile bias skip for S > EXTENT), and immediately drops
        # bias so ONLY rank-16 rel_states is saved across all 48 layers (preserving 100% of the -18..-36 GiB VRAM win!).
        bias_bytes = B * H * S * E * rel_states.element_size()
        use_recompute = (
            env_flag("HALO_INKLING2_FACTORED_RECOMPUTE_BWD", True)
            and bias_bytes <= _FACTORED_RECOMPUTE_BWD_MAX_BIAS_BYTES
        )
        if use_recompute:
            rel_c = rel_states if rel_states.is_contiguous() else rel_states.contiguous()
            bias_bsh = (rel_c.reshape(-1, D_REL) @ proj_c).view(B, S, H, E)
            bias = bias_bsh.transpose(1, 2)
            bm, bn, nw, ns = _resolve_sm120_fwd_cfg(DEFAULT_SM120_FWD_CFG, D, window_fits_extent)
            fwd_extra = {"maxnreg": 168} if (bm, bn, nw, ns) == DEFAULT_SM120_FWD_SLIDING_CFG else {}
            _inkling2_attn_fwd_kernel[(triton.cdiv(S, bm), B * H)](
                query, key, value, bias, sinks_3d, out, lse,
                first_k, valid_buf,
                query.stride(0), query.stride(1), query.stride(2), query.stride(3),
                key.stride(0), key.stride(1), key.stride(2), key.stride(3),
                value.stride(0), value.stride(1), value.stride(2), value.stride(3),
                bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
                sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                first_k.stride(0), first_k.stride(1),
                valid_buf.stride(0), valid_buf.stride(1),
                S, E,
                scaling,
                H=H,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=D,
                HAS_VALID_MASK=has_valid,
                WINDOW_FITS_EXTENT=window_fits_extent,
                BIAS_CONTIG_E=True,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
                **fwd_extra,
            )
            del bias_bsh, bias
        else:
            bm, bn, nw, ns = fwd_cfg
            slice_w = triton.next_power_of_2(bm + bn - 1)
            _inkling2_attn_factored_fwd_kernel[(triton.cdiv(S, bm), B * H)](
                query, key, value, rel_states, proj_c, sinks_3d, out, lse,
                first_k, valid_buf,
                query.stride(0), query.stride(1), query.stride(2), query.stride(3),
                key.stride(0), key.stride(1), key.stride(2), key.stride(3),
                value.stride(0), value.stride(1), value.stride(2), value.stride(3),
                rel_states.stride(0), rel_states.stride(1), rel_states.stride(2), rel_states.stride(3),
                proj_c.stride(0), proj_c.stride(1),
                sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                first_k.stride(0), first_k.stride(1),
                valid_buf.stride(0), valid_buf.stride(1),
                S, E,
                scaling,
                H=H,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=D,
                D_REL=D_REL,
                SLICE=slice_w,
                HAS_VALID_MASK=has_valid,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )

        ctx.save_for_backward(
            query, key, value, rel_states, proj_c, sinks_3d, out, lse, first_k, last_q,
            valid if has_valid else torch.empty(0, device=query.device, dtype=torch.int8),
        )
        ctx.has_valid = has_valid
        ctx.scaling = scaling
        ctx.window_fits_extent = window_fits_extent
        ctx.bwd_dq_cfg = bwd_dq_cfg
        ctx.bwd_dkdv_cfg = bwd_dkdv_cfg
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, rel_states, proj_c, sinks_3d, out, lse, first_k, last_q, valid_saved = ctx.saved_tensors
        B, H, S, D = query.shape
        H_KV = key.shape[1]
        gqa_groups = H // H_KV
        D_REL, E = proj_c.shape
        has_valid = ctx.has_valid
        valid_buf = valid_saved if has_valid else first_k

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        needs_dq = ctx.needs_input_grad[0]
        needs_dk = ctx.needs_input_grad[1]
        needs_dv = ctx.needs_input_grad[2]
        needs_dr = ctx.needs_input_grad[3]
        needs_dsinks = ctx.needs_input_grad[5]

        delta = torch.empty((B, H, S), device=query.device, dtype=torch.float32)
        grad_sinks_3d = torch.empty((B, H, S), device=query.device, dtype=sinks_3d.dtype) if needs_dsinks else delta

        pre_bm = 64
        _inkling2_attn_bwd_preprocess_kernel[(triton.cdiv(S, pre_bm), B * H)](
            out, grad_out, sinks_3d, lse, delta, grad_sinks_3d,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
            sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2),
            lse.stride(0), lse.stride(1), lse.stride(2),
            delta.stride(0), delta.stride(1), delta.stride(2),
            grad_sinks_3d.stride(0), grad_sinks_3d.stride(1), grad_sinks_3d.stride(2),
            S,
            H=H,
            HEAD_DIM=D,
            COMPUTE_DSINKS=needs_dsinks,
            BLOCK_M=pre_bm,
            num_warps=4,
            num_stages=1,
        )
        grad_sinks = grad_sinks_3d.unsqueeze(-1) if needs_dsinks else None

        # Hybrid recompute-bias backward: recomputes transient [B, H, S, E] bias once per layer (0 saved VRAM across
        # 48 layers -> preserves full -18.4 GiB savings!) and dispatches the zero-spill (32, 32, 4, 2) non-factored
        # bwd_dq & bwd_dkdv kernels, avoiding factored bwd_dq_dr's (32, 16) register-spill cliff (~3.2x faster bwd_dq).
        bias_bytes = B * H * S * E * rel_states.element_size()
        use_recompute_bwd = (
            env_flag("HALO_INKLING2_FACTORED_RECOMPUTE_BWD", True)
            and (needs_dq or needs_dr or needs_dk or needs_dv)
            and bias_bytes <= _FACTORED_RECOMPUTE_BWD_MAX_BIAS_BYTES
        )

        grad_q = None
        grad_r = None
        grad_k = None
        grad_v = None

        if use_recompute_bwd:
            rel_c = rel_states if rel_states.is_contiguous() else rel_states.contiguous()
            bias_bsh = (rel_c.reshape(-1, D_REL) @ proj_c).view(B, S, H, E)
            bias = bias_bsh.transpose(1, 2)

            if needs_dq or needs_dr:
                grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype)
                if needs_dr:
                    grad_bias_bsh = torch.zeros((B, S, H, E), device=query.device, dtype=rel_states.dtype)
                    grad_bias = grad_bias_bsh.transpose(1, 2)
                else:
                    grad_bias_bsh = None
                    grad_bias = bias
                bm, bn, nw, ns = DEFAULT_SM120_BWD_DQ_CFG
                _inkling2_attn_bwd_dq_kernel[(triton.cdiv(S, bm), B * H)](
                    query, key, value, bias, grad_out, lse, delta, grad_q, grad_bias,
                    first_k, valid_buf,
                    query.stride(0), query.stride(1), query.stride(2), query.stride(3),
                    key.stride(0), key.stride(1), key.stride(2), key.stride(3),
                    value.stride(0), value.stride(1), value.stride(2), value.stride(3),
                    bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
                    grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                    lse.stride(0), lse.stride(1), lse.stride(2),
                    delta.stride(0), delta.stride(1), delta.stride(2),
                    grad_q.stride(0), grad_q.stride(1), grad_q.stride(2), grad_q.stride(3),
                    grad_bias.stride(0), grad_bias.stride(1), grad_bias.stride(2), grad_bias.stride(3),
                    first_k.stride(0), first_k.stride(1),
                    valid_buf.stride(0), valid_buf.stride(1),
                    S, E,
                    ctx.scaling,
                    H=H,
                    GQA_GROUPS=gqa_groups,
                    HEAD_DIM=D,
                    HAS_VALID_MASK=has_valid,
                    WINDOW_FITS_EXTENT=ctx.window_fits_extent,
                    WRITE_DBIAS=needs_dr,
                    BIAS_CONTIG_E=True,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    num_warps=nw,
                    num_stages=ns,
                )
                if needs_dr:
                    grad_r = (grad_bias_bsh.reshape(-1, E) @ proj_c.t()).view(B, S, H, D_REL)
                del grad_bias_bsh, grad_bias
                if not needs_dq:
                    grad_q = None

            if needs_dk or needs_dv:
                grad_k = torch.empty((B, H_KV, S, D), device=query.device, dtype=key.dtype)
                grad_v = torch.empty((B, H_KV, S, D), device=query.device, dtype=value.dtype)
                bm, bn, nw, ns = _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, B, H_KV, S, D)
                dkdv_extra = {"maxnreg": 168} if (bm, bn, nw, ns) == DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG else {}
                _inkling2_attn_bwd_dkdv_kernel[(triton.cdiv(S, bn), B * H_KV)](
                    query, key, value, bias, grad_out, lse, delta, grad_k, grad_v,
                    first_k, last_q, valid_buf,
                    query.stride(0), query.stride(1), query.stride(2), query.stride(3),
                    key.stride(0), key.stride(1), key.stride(2), key.stride(3),
                    value.stride(0), value.stride(1), value.stride(2), value.stride(3),
                    bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
                    grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                    lse.stride(0), lse.stride(1), lse.stride(2),
                    delta.stride(0), delta.stride(1), delta.stride(2),
                    grad_k.stride(0), grad_k.stride(1), grad_k.stride(2), grad_k.stride(3),
                    grad_v.stride(0), grad_v.stride(1), grad_v.stride(2), grad_v.stride(3),
                    first_k.stride(0), first_k.stride(1),
                    last_q.stride(0), last_q.stride(1),
                    valid_buf.stride(0), valid_buf.stride(1),
                    S, E,
                    ctx.scaling,
                    H_KV=H_KV,
                    GQA_GROUPS=gqa_groups,
                    HEAD_DIM=D,
                    HAS_VALID_MASK=has_valid,
                    WINDOW_FITS_EXTENT=ctx.window_fits_extent,
                    BIAS_CONTIG_E=True,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    num_warps=nw,
                    num_stages=ns,
                    **dkdv_extra,
                )
                if not needs_dk:
                    grad_k = None
                if not needs_dv:
                    grad_v = None

            del bias_bsh, bias
            return grad_q, grad_k, grad_v, grad_r, None, grad_sinks, None, None, None, None, None, None, None, None

        if needs_dq or needs_dr:
            grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype)
            grad_r = torch.empty_like(rel_states) if needs_dr else rel_states
            bm, bn, nw, ns = ctx.bwd_dq_cfg
            slice_w = triton.next_power_of_2(bm + bn - 1)
            _inkling2_attn_factored_bwd_dq_dr_kernel[(triton.cdiv(S, bm), B * H)](
                query, key, value, rel_states, proj_c, grad_out, lse, delta, grad_q, grad_r,
                first_k, valid_buf,
                query.stride(0), query.stride(1), query.stride(2), query.stride(3),
                key.stride(0), key.stride(1), key.stride(2), key.stride(3),
                value.stride(0), value.stride(1), value.stride(2), value.stride(3),
                rel_states.stride(0), rel_states.stride(1), rel_states.stride(2), rel_states.stride(3),
                proj_c.stride(0), proj_c.stride(1),
                grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                delta.stride(0), delta.stride(1), delta.stride(2),
                grad_q.stride(0), grad_q.stride(1), grad_q.stride(2), grad_q.stride(3),
                grad_r.stride(0), grad_r.stride(1), grad_r.stride(2), grad_r.stride(3),
                first_k.stride(0), first_k.stride(1),
                valid_buf.stride(0), valid_buf.stride(1),
                S, E,
                ctx.scaling,
                H=H,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=D,
                D_REL=D_REL,
                SLICE=slice_w,
                HAS_VALID_MASK=has_valid,
                WRITE_DR=needs_dr,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )
            if not needs_dq:
                grad_q = None
            if not needs_dr:
                grad_r = None

        if needs_dk or needs_dv:
            grad_k = torch.empty((B, H_KV, S, D), device=query.device, dtype=key.dtype)
            grad_v = torch.empty((B, H_KV, S, D), device=query.device, dtype=value.dtype)
            bm, bn, nw, ns = ctx.bwd_dkdv_cfg
            slice_w = triton.next_power_of_2(bm + bn - 1)
            _inkling2_attn_factored_bwd_dkdv_kernel[(triton.cdiv(S, bn), B * H_KV)](
                query, key, value, rel_states, proj_c, grad_out, lse, delta, grad_k, grad_v,
                first_k, last_q, valid_buf,
                query.stride(0), query.stride(1), query.stride(2), query.stride(3),
                key.stride(0), key.stride(1), key.stride(2), key.stride(3),
                value.stride(0), value.stride(1), value.stride(2), value.stride(3),
                rel_states.stride(0), rel_states.stride(1), rel_states.stride(2), rel_states.stride(3),
                proj_c.stride(0), proj_c.stride(1),
                grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
                lse.stride(0), lse.stride(1), lse.stride(2),
                delta.stride(0), delta.stride(1), delta.stride(2),
                grad_k.stride(0), grad_k.stride(1), grad_k.stride(2), grad_k.stride(3),
                grad_v.stride(0), grad_v.stride(1), grad_v.stride(2), grad_v.stride(3),
                first_k.stride(0), first_k.stride(1),
                last_q.stride(0), last_q.stride(1),
                valid_buf.stride(0), valid_buf.stride(1),
                S, E,
                ctx.scaling,
                H_KV=H_KV,
                GQA_GROUPS=gqa_groups,
                HEAD_DIM=D,
                D_REL=D_REL,
                SLICE=slice_w,
                HAS_VALID_MASK=has_valid,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )
            if not needs_dk:
                grad_k = None
            if not needs_dv:
                grad_v = None

        return grad_q, grad_k, grad_v, grad_r, None, grad_sinks, None, None, None, None, None, None, None, None


def inkling2_relative_triton_factored_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    sliding_window: int | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    fwd_cfg: tuple[int, int, int, int] = DEFAULT_SM120_FACTORED_FWD_CFG,
    bwd_dq_cfg: tuple[int, int, int, int] = DEFAULT_SM120_FACTORED_BWD_DQ_CFG,
    bwd_dkdv_cfg: tuple[int, int, int, int] = DEFAULT_SM120_FACTORED_BWD_DKDV_CFG,
) -> torch.Tensor:
    """Rank-16 factored relative-bias SM120 Triton attention returning ``[B, S, H, D]``."""
    B, _, S, _ = query.shape
    if position_ids is None:
        position_ids = torch.arange(S, device=query.device, dtype=torch.int32).unsqueeze(0)
    first_k, last_q = get_key_query_bounds(position_ids, sliding_window, B, S)
    valid = get_valid_mask(attention_mask)
    extent = proj.shape[-1]
    window_fits_extent = (sliding_window is not None and sliding_window <= extent) or (extent >= S)
    return _Inkling2RelativeTritonFactoredFn.apply(
        query,
        key,
        value,
        rel_states,
        proj,
        sinks,
        first_k,
        last_q,
        valid,
        float(scaling),
        bool(window_fits_extent),
        fwd_cfg,
        bwd_dq_cfg,
        bwd_dkdv_cfg,
    )
