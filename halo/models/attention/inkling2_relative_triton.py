"""Dedicated SM120 Triton FlashAttention kernels for Inkling-2 relative position bias and softmax sinks.

Split fwd/bwd_dq/bwd_dkdv kernels eliminate FlexAttention register spills and d_bias atomic storms while
supporting native batched execution, fused sinks, O(1) bounds caching, and rank-16 factored bias."""

from __future__ import annotations

import contextlib
import logging
import weakref
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.env import (
    INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ,
    env_flag,
    env_str,
    inkling_attn_dq_interior_fast_enabled,
    inkling_attn_full_dqdr_min_seq,
    inkling_attn_fwd_interior_fast_enabled,
    inkling_nvfp4_attn_layer_policy,
)
from halo.hardware import is_sm120_gpu
from halo.models.attention.sm120_cute_dq_dr import (
    WARPSPEC_DQDR_AUTO_MIN_SEQ,
    can_use_sm120_cute_dq_dr,
    can_use_sm120_warpspec_factored_dq_dr,
    cute_dq_dr_mode,
    launch_sm120_cute_dq_dr,
    launch_sm120_warpspec_factored_dq_dr,
    warm_sm120_cute_dq_dr,
    warm_sm120_warpspec_factored_dq_dr,
    warpspec_dqdr_mode,
)
from halo.models.attention.sm120_nvfp4_warpspec_attn import (
    can_use_sm120_nvfp4_warpspec_attn,
    launch_sm120_nvfp4_warpspec_bwd,
    launch_sm120_nvfp4_warpspec_fwd,
    nvfp4_warpspec_attn_mode,
    nvfp4_warpspec_reuse_max_seq,
    warm_sm120_nvfp4_warpspec_attn,
)
from halo.models.attention.sm120_warpspec_factored_bwd_dq import (
    can_use_sm120_warpspec_factored_bwd_dq,
    cute_full_dq_mode,
    launch_sm120_warpspec_factored_bwd_dq,
    warm_sm120_warpspec_factored_bwd_dq,
)
from halo.models.attention.sm120_warpspec_factored_dkdv import (
    can_use_sm120_warpspec_factored_dkdv,
    launch_sm120_warpspec_factored_dkdv,
    warm_sm120_warpspec_factored_dkdv,
    warpspec_dkdv_mode,
)
from halo.models.attention.sm120_warpspec_fwd import (
    can_use_sm120_warpspec_factored_fwd,
    can_use_sm120_warpspec_fwd,
    launch_sm120_warpspec_factored_fwd,
    launch_sm120_warpspec_fwd,
    warm_sm120_warpspec_factored_fwd,
    warm_sm120_warpspec_fwd,
    warpspec_factored_fwd_mode,
)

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
# Save the forward causal-panel bias when it is at most 64 MiB, which skips the backward rebuild. Its size grows
# linearly with tokens (96 MiB at 2,048 tokens and 1.5 GiB at 32,768, at batch 1 and extent 1,024), and a larger
# one stays strictly transient to preserve the full VRAM saving.
_FACTORED_SAVE_BIAS_MAX_BYTES = 64 * (1024**2)


class FactoredPositionBias(NamedTuple):
    """Unmaterialized rank-16 relative position bias ``(rel_states [B, S, H, D_rel], proj [D_rel, EXTENT])``.

    Eliminates the ``[B, H, S, EXTENT]`` bias/d_bias HBM materialization (``B*H*S*EXTENT`` elements each)
    and replaces dense bias/d_bias GEMMs + ``zeros_like`` with causal-panel in-place kernels.
    """

    rel_states: torch.Tensor
    proj: torch.Tensor


_FACTORED_BIAS_AUTO_MIN_TOKENS = 1024


def _factored_bias_mode() -> str:
    return (env_str("HALO_INKLING2_FACTORED_BIAS", "auto") or "auto").strip().lower()


def _reuse_ds_mode() -> str:
    """Return normalized mode for ``HALO_INKLING2_REUSE_DS`` (``auto``/``on``/``off``)."""
    raw = (env_str("HALO_INKLING2_REUSE_DS", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("1", "true", "on", "yes"):
        return "on"
    return "auto"


def _reuse_ds_enabled() -> bool:
    """In-place ring ``dS`` reuse from ``bwd_dkdv`` into pure ``dQ = scale * dS @ K`` (``auto`` default).

    ``auto``/``on``/``1``/``true``/``yes`` activates whenever circular-slot ``RING_BIAS`` and
    ``WINDOW_FITS_EXTENT`` are active (automatically off below ``2048`` tokens under default
    ``HALO_INKLING2_RING_BIAS="auto"``, where the linear-bias path is used); ``0``/``off``/``false``/``no`` disables.
    """
    return _reuse_ds_mode() != "off"


def _factored_dkdv_ds_enabled() -> bool:
    """On-the-fly rank-16 ``R @ P`` inside ring ``bwd_dkdv(WRITE_DS=True)`` (``auto`` default).

    When active (transient backward bias with ``use_ds_reuse=True``), skips backward ``bias_prod``
    entirely and writes ring BF16 ``dS`` directly via coalesced ``STG.E.128``; ``0``/``off`` disables.
    """
    raw = (env_str("HALO_INKLING2_FACTORED_DKDV_DS", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return False
    return raw in ("auto", "1", "true", "on", "yes")


_RING_BIAS_AUTO_MIN_TOKENS = 2048
_VALID_RING_BIAS_MODES = frozenset({"auto", "off", "slot", "asc", "scatter"})


def ring_bias_mode() -> str:
    """Circular-slot relative-bias layout mode (``auto`` default; ``off``/``slot``/``asc``/``scatter``)."""
    raw = (env_str("HALO_INKLING2_RING_BIAS", "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "none", "off"):
        return "off"
    if raw in ("1", "true", "on", "yes"):
        return "slot"
    return raw if raw in _VALID_RING_BIAS_MODES else "auto"


def can_use_ring_bias_layout(extent: int, block_n: int) -> bool:
    """True iff ``extent`` is a power of 2 >= ``block_n`` so tile ``(k_start + offs_n) & (E-1)`` never wraps."""
    return extent > 0 and (extent & (extent - 1)) == 0 and extent >= block_n


def resolve_ring_bias_mode(n_tokens: int, extent: int, block_n: int) -> str:
    """Resolve effective circular-slot ring layout mode for ``(n_tokens, extent, block_n)``."""
    mode = ring_bias_mode()
    if mode == "auto":
        mode = "slot" if n_tokens >= _RING_BIAS_AUTO_MIN_TOKENS else "off"
    if mode == "off" or not can_use_ring_bias_layout(extent, block_n):
        return "off"
    return mode


def can_use_factored_position_bias(rel_states: torch.Tensor, proj: torch.Tensor) -> bool:
    """Whether ``(rel_states, proj)`` can bypass ``[B, H, S, EXTENT]`` materialization on SM120.

    Default ``HALO_INKLING2_FACTORED_BIAS="auto"`` activates for ``B * S >= 1024`` (enabling causal-panel
    bias production, zero-memset in-place ``dBias`` reuse, and masked ``dR`` contraction at any sequence length);
    ``"1"``/``"0"`` force on/off.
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
# 1.5x occupancy (12 warps/SM, REG<=156, STACK:0, bit-exact) on non-ring sliding layers (D<=128).
DEFAULT_SM120_FWD_SLIDING_CFG = (32, 16, 4, 2)
# Coalesced-ring SM120 forward tiles (STACK:0, 100% LDGSTS):
# - 32x32_4w2s (REG=148, 3 CTAs/SM): +30..43% on ring layers with S <= 2048 (sliding and full) and on full layers at longer S.
# - 32x64_4w2s (REG=176, 2 CTAs/SM): +56..70% on ring sliding layers with S >= 4096.
DEFAULT_SM120_FWD_RING_32X32_CFG = (32, 32, 4, 2)
DEFAULT_SM120_FWD_RING_32X64_CFG = (32, 64, 4, 2)
_SM120_RING_LONG_SEQ_THRESHOLD = 4096
DEFAULT_SM120_BWD_DQ_CFG = (32, 32, 4, 2)
# Larger 64x64_8w2s ring bwd_dq tile (REG=248, STACK:0, bit-exact) for S > E full attention (+8..12% on such layers).
DEFAULT_SM120_BWD_DQ_FULL_RING_CFG = (64, 64, 8, 2)
# 2x occupancy (16 warps/SM, REG=98, STACK:0, 100% LDGSTS.E.BYPASS.128 dS+K) pure ring dQ = scale * dS @ K kernel.
DEFAULT_SM120_BWD_DQ_FROM_DS_CFG = (32, 64, 4, 2)
DEFAULT_SM120_BWD_DQ_FROM_DS_SMALL_E_CFG = (32, 32, 4, 2)
DEFAULT_SM120_BWD_DQ_FROM_DS_D256_CFG = (32, 32, 8, 2)
# Zero-spill on-the-fly rank-16 R @ P ring bwd_dkdv(WRITE_DS=True) tile (REG=255, STACK:0, LDG.E.U16=0).
DEFAULT_SM120_FACTORED_BWD_DKDV_DS_CFG = (32, 32, 4, 2)
DEFAULT_SM120_BWD_DKDV_CFG = (32, 32, 4, 2)
# 1.5x occupancy (12 warps/SM, REG<=146, STACK:0, bit-exact) when the 32x32 grid underfills the 188 SMs (the 32x16 tile doubles its CTAs).
DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG = (32, 16, 4, 2)
# Larger 64x64_8w2s ring dKdV tile for S>=4096 when 64-col grid still saturates 188 SMs (+5..12% on such layers).
DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG = (64, 64, 8, 2)
_SM120_DKDV_SMALL_GRID_SM_THRESHOLD = 188


def _resolve_sm120_dq_from_ds_cfg(head_dim: int, extent: int) -> tuple[int, int, int, int]:
    """Select the zero-spill high-occupancy tile config for ``_inkling2_attn_bwd_dq_from_ds_kernel``."""
    if head_dim > 128:
        return DEFAULT_SM120_BWD_DQ_FROM_DS_D256_CFG
    if extent < DEFAULT_SM120_BWD_DQ_FROM_DS_CFG[1]:
        return DEFAULT_SM120_BWD_DQ_FROM_DS_SMALL_E_CFG
    return DEFAULT_SM120_BWD_DQ_FROM_DS_CFG


def _resolve_sm120_fwd_cfg(
    fwd_cfg: tuple[int, int, int, int],
    head_dim: int,
    window_fits_extent: bool,
    *,
    ring_bias: bool = False,
    seq_len: int = 0,
    extent: int = 0,
) -> tuple[int, int, int, int]:
    """Select the optimal SM120 zero-spill forward tile config (ring-aware for ``D <= 128``)."""
    if fwd_cfg == DEFAULT_SM120_FWD_CFG and head_dim <= 128:
        if ring_bias:
            if (
                window_fits_extent
                and seq_len >= _SM120_RING_LONG_SEQ_THRESHOLD
                and extent >= DEFAULT_SM120_FWD_RING_32X64_CFG[1]
            ):
                return DEFAULT_SM120_FWD_RING_32X64_CFG
            if extent >= DEFAULT_SM120_FWD_RING_32X32_CFG[1]:
                return DEFAULT_SM120_FWD_RING_32X32_CFG
        if window_fits_extent:
            return DEFAULT_SM120_FWD_SLIDING_CFG
    return fwd_cfg


def _resolve_sm120_dq_cfg(
    bwd_dq_cfg: tuple[int, int, int, int],
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    *,
    ring_bias: bool = False,
    window_fits_extent: bool = True,
    extent: int = 0,
) -> tuple[int, int, int, int]:
    """Select optimal SM120 zero-spill ``bwd_dq`` tile config (64x64_8w2s on ``S > E`` full ring attention)."""
    if (
        bwd_dq_cfg == DEFAULT_SM120_BWD_DQ_CFG
        and ring_bias
        and (not window_fits_extent)
        and head_dim <= 128
        and extent >= DEFAULT_SM120_BWD_DQ_FULL_RING_CFG[1]
        and triton.cdiv(seq_len, DEFAULT_SM120_BWD_DQ_FULL_RING_CFG[0]) * batch * heads
        >= _SM120_DKDV_SMALL_GRID_SM_THRESHOLD
    ):
        return DEFAULT_SM120_BWD_DQ_FULL_RING_CFG
    return bwd_dq_cfg


def _resolve_sm120_dkdv_cfg(
    bwd_dkdv_cfg: tuple[int, int, int, int],
    batch: int,
    h_kv: int,
    seq_len: int,
    head_dim: int,
    *,
    ring_bias: bool = False,
    extent: int = 0,
) -> tuple[int, int, int, int]:
    """Select the optimal SM120 dKdV tile config (small-grid 32x16, default 32x32, or long-seq ring 64x64)."""
    if bwd_dkdv_cfg == DEFAULT_SM120_BWD_DKDV_CFG and head_dim <= 128:
        if triton.cdiv(seq_len, 32) * batch * h_kv < _SM120_DKDV_SMALL_GRID_SM_THRESHOLD:
            return DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG
        if (
            ring_bias
            and seq_len >= _SM120_RING_LONG_SEQ_THRESHOLD
            and extent >= DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG[1]
            and triton.cdiv(seq_len, 64) * batch * h_kv >= _SM120_DKDV_SMALL_GRID_SM_THRESHOLD
        ):
            return DEFAULT_SM120_BWD_DKDV_LONG_SEQ_CFG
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
    Q,
    K,
    V,
    Bias,
    Sinks,
    Out,
    LSE,
    FirstK,
    Valid,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_be,
    stride_sb,
    stride_sh,
    stride_sm,
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_fb,
    stride_fm,
    stride_mb,
    stride_mn,
    S,
    EXTENT,
    SM_SCALE,
    H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    WINDOW_FITS_EXTENT: tl.constexpr,
    BIAS_CONTIG_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RING_BIAS: tl.constexpr = False,
    INTERIOR_FAST: tl.constexpr = False,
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
    if INTERIOR_FAST and not HAS_VALID_MASK:
        hi_first_k = tl.max(tl.where(mask_m, first_k, 0), axis=0)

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

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
        )
        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale

        dist = (offs_m[:, None] - offs_n[None, :]).to(tl.int32)
        if INTERIOR_FAST and not HAS_VALID_MASK:
            interior = (
                (q_start + BLOCK_M <= S)
                & (start_n + BLOCK_N <= S)
                & (start_n + BLOCK_N - 1 <= q_start)
                & (start_n >= hi_first_k)
            )
        else:
            interior = False
        if interior:
            valid_qk = tl.full((BLOCK_M, BLOCK_N), True, tl.int1)
        else:
            valid_qk = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_k[:, None]) & mask_n[None, :]
        if HAS_VALID_MASK:
            v_mask = tl.load(valid_base + offs_n * stride_mn, mask=mask_n, other=0) > 0
            valid_qk = valid_qk & v_mask[None, :]

        if WINDOW_FITS_EXTENT:
            if RING_BIAS:
                slot_start = tl.multiple_of(start_n & (EXTENT - 1), BLOCK_N)
                offs_slot = slot_start + tl.arange(0, BLOCK_N)
                rel = tl.load(
                    bias_base + bias_row_off[:, None] + offs_slot[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
            else:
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
            if RING_BIAS:
                slot_start = tl.multiple_of(start_n & (EXTENT - 1), BLOCK_N)
                offs_slot = slot_start + tl.arange(0, BLOCK_N)
                rel = tl.load(
                    bias_base + bias_row_off[:, None] + offs_slot[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                rel = tl.where(bias_mask, rel, 0.0)
            else:
                safe_dist = tl.where(bias_mask, dist, 0)
                if BIAS_CONTIG_E:
                    bias_off = bias_row_off[:, None] + safe_dist
                else:
                    bias_off = bias_row_off[:, None] + safe_dist * stride_be
                rel = tl.load(bias_base + bias_off, mask=bias_mask, other=0.0).to(tl.float32)
            qk = qk + rel * LOG2E
        if not interior:
            qk = tl.where(valid_qk, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0
        )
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
    Out,
    dO,
    Sinks,
    LSE,
    Delta,
    dSinks,
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_sb,
    stride_sh,
    stride_sm,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_db,
    stride_dh,
    stride_dm,
    stride_dsb,
    stride_dsh,
    stride_dsm,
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
        sink = tl.load(Sinks + b * stride_sb + h * stride_sh + offs_m * stride_sm, mask=mask_m, other=0.0).to(
            tl.float32
        )
        lse2 = tl.load(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0).to(tl.float32)
        p_sink = tl.math.exp2(sink * LOG2E - lse2)
        dsink = (-p_sink * delta).to(dSinks.dtype.element_ty)
        tl.store(dSinks + b * stride_dsb + h * stride_dsh + offs_m * stride_dsm, dsink, mask=mask_m)


@triton.jit
def _inkling2_attn_bwd_dq_kernel(
    Q,
    K,
    V,
    Bias,
    dO,
    LSE,
    Delta,
    dQ,
    dBias,
    FirstK,
    Valid,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_be,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_delb,
    stride_delh,
    stride_delm,
    stride_dqb,
    stride_dqh,
    stride_dqm,
    stride_dqd,
    stride_dbb,
    stride_dbh,
    stride_dbm,
    stride_dbe,
    stride_fb,
    stride_fm,
    stride_mb,
    stride_mn,
    S,
    EXTENT,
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
    INPLACE_ZERO_MASKED: tl.constexpr = False,
    RING_BIAS: tl.constexpr = False,
    INTERIOR_FAST: tl.constexpr = False,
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
    if (RING_BIAS and WRITE_DBIAS and INPLACE_ZERO_MASKED) or (INTERIOR_FAST and not HAS_VALID_MASK):
        hi_first_k = tl.max(tl.where(mask_m, first_k, 0), axis=0)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh
    bias_base = Bias + b * stride_bb + h * stride_bh
    dbias_base = dBias + b * stride_dbb + h * stride_dbh
    valid_base = Valid + b * stride_mb
    bias_row_off = offs_m * stride_bm
    if not INPLACE_ZERO_MASKED:
        dbias_row_off = offs_m * stride_dbm

    k_begin = (lo_k // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(q_start + BLOCK_M, S)

    for start_n in range(k_begin, k_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
        )
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0
        )

        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale

        dist = (offs_m[:, None] - offs_n[None, :]).to(tl.int32)
        if INTERIOR_FAST and not HAS_VALID_MASK:
            interior = (
                (q_start + BLOCK_M <= S)
                & (start_n + BLOCK_N <= S)
                & (start_n + BLOCK_N - 1 <= q_start)
                & (start_n >= hi_first_k)
            )
        else:
            interior = False
        if interior:
            valid_qk = tl.full((BLOCK_M, BLOCK_N), True, tl.int1)
        else:
            valid_qk = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_k[:, None]) & mask_n[None, :]
        if HAS_VALID_MASK:
            v_mask = tl.load(valid_base + offs_n * stride_mn, mask=mask_n, other=0) > 0
            valid_qk = valid_qk & v_mask[None, :]

        if RING_BIAS:
            slot_start = tl.multiple_of(start_n & (EXTENT - 1), BLOCK_N)
            offs_slot = slot_start + tl.arange(0, BLOCK_N)

        if WINDOW_FITS_EXTENT:
            bias_mask = valid_qk & mask_m[:, None]
            if RING_BIAS:
                # Guard with always-true extent check so Triton keeps Bias as LDG.E.128 instead of
                # cp.async.cg (LDGSTS bypass-L1), which stalls 6x against in-place STG.E.128 on dBias==Bias.
                if (q_start - (start_n + BLOCK_N - 1)) < EXTENT:
                    rel = tl.load(
                        bias_base + bias_row_off[:, None] + offs_slot[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    qk = qk + rel * LOG2E
            else:
                safe_dist = tl.where(bias_mask, dist, 0)
                if BIAS_CONTIG_E:
                    rel = tl.load(bias_base + bias_row_off[:, None] + safe_dist, mask=bias_mask, other=0.0).to(
                        tl.float32
                    )
                else:
                    rel = tl.load(
                        bias_base + bias_row_off[:, None] + safe_dist * stride_be,
                        mask=bias_mask,
                        other=0.0,
                    ).to(tl.float32)
                qk = qk + rel * LOG2E
        elif (q_start - (start_n + BLOCK_N - 1)) < EXTENT:
            bias_mask_ext = valid_qk & mask_m[:, None] & (dist < EXTENT)
            if RING_BIAS:
                rel = tl.load(
                    bias_base + bias_row_off[:, None] + offs_slot[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                qk = tl.where(bias_mask_ext, qk + rel * LOG2E, qk)
            else:
                safe_dist_ext = tl.where(bias_mask_ext, dist, 0)
                if BIAS_CONTIG_E:
                    rel = tl.load(bias_base + bias_row_off[:, None] + safe_dist_ext, mask=bias_mask_ext, other=0.0).to(
                        tl.float32
                    )
                else:
                    rel = tl.load(
                        bias_base + bias_row_off[:, None] + safe_dist_ext * stride_be,
                        mask=bias_mask_ext,
                        other=0.0,
                    ).to(tl.float32)
                qk = qk + rel * LOG2E
        p = tl.math.exp2(qk - lse2[:, None]) if interior else tl.where(valid_qk, tl.math.exp2(qk - lse2[:, None]), 0.0)

        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
        ds = p * (dp - Di[:, None])

        if WRITE_DBIAS:
            if INPLACE_ZERO_MASKED:
                # Overwrite EVERY reachable in-extent column (ds is already exact 0.0 where valid_qk is False
                # because p == 0.0) so aliasing dBias == Bias never leaks stale forward bias values.
                if WINDOW_FITS_EXTENT:
                    if RING_BIAS:
                        if (start_n + BLOCK_N - 1 <= q_start) & (start_n >= hi_first_k):
                            tl.store(
                                dbias_base + bias_row_off[:, None] + offs_slot[None, :],
                                ds.to(dBias.dtype.element_ty),
                                mask=mask_m[:, None],
                            )
                        else:
                            # Recompute store_mask inside else so LLVM keeps the interior STG.E.128 unmerged.
                            store_mask = (
                                (offs_n[None, :] <= offs_m[:, None])
                                & (offs_n[None, :] >= first_k[:, None])
                                & mask_n[None, :]
                                & mask_m[:, None]
                            )
                            tl.store(
                                dbias_base + bias_row_off[:, None] + offs_slot[None, :],
                                ds.to(dBias.dtype.element_ty),
                                mask=store_mask,
                            )
                    elif HAS_VALID_MASK:
                        store_mask = (
                            (offs_n[None, :] <= offs_m[:, None])
                            & (offs_n[None, :] >= first_k[:, None])
                            & mask_n[None, :]
                            & mask_m[:, None]
                        )
                        safe_store_dist = tl.where(store_mask, dist, 0)
                        tl.store(
                            dbias_base + bias_row_off[:, None] + safe_store_dist,
                            ds.to(dBias.dtype.element_ty),
                            mask=store_mask,
                        )
                    else:
                        tl.store(
                            dbias_base + bias_row_off[:, None] + safe_dist,
                            ds.to(dBias.dtype.element_ty),
                            mask=bias_mask,
                        )
                elif (q_start - (start_n + BLOCK_N - 1)) < EXTENT:
                    if RING_BIAS:
                        if (
                            (start_n + BLOCK_N - 1 <= q_start)
                            & (start_n >= hi_first_k)
                            & ((q_start + BLOCK_M - 1 - start_n) < EXTENT)
                        ):
                            tl.store(
                                dbias_base + bias_row_off[:, None] + offs_slot[None, :],
                                ds.to(dBias.dtype.element_ty),
                                mask=mask_m[:, None],
                            )
                        else:
                            store_mask = (
                                (offs_n[None, :] <= offs_m[:, None])
                                & (offs_n[None, :] >= first_k[:, None])
                                & mask_n[None, :]
                                & mask_m[:, None]
                                & (dist < EXTENT)
                            )
                            tl.store(
                                dbias_base + bias_row_off[:, None] + offs_slot[None, :],
                                ds.to(dBias.dtype.element_ty),
                                mask=store_mask,
                            )
                    else:
                        store_mask = (
                            (offs_n[None, :] <= offs_m[:, None])
                            & (offs_n[None, :] >= first_k[:, None])
                            & mask_n[None, :]
                            & mask_m[:, None]
                            & (dist < EXTENT)
                        )
                        safe_store_dist = tl.where(store_mask, dist, 0)
                        tl.store(
                            dbias_base + bias_row_off[:, None] + safe_store_dist,
                            ds.to(dBias.dtype.element_ty),
                            mask=store_mask,
                        )
            else:
                if WINDOW_FITS_EXTENT:
                    if RING_BIAS:
                        tl.store(
                            dbias_base + dbias_row_off[:, None] + offs_slot[None, :],
                            ds.to(dBias.dtype.element_ty),
                            mask=bias_mask,
                        )
                    else:
                        tl.store(
                            dbias_base + dbias_row_off[:, None] + safe_dist,
                            ds.to(dBias.dtype.element_ty),
                            mask=bias_mask,
                        )
                elif (q_start - (start_n + BLOCK_N - 1)) < EXTENT:
                    bias_mask_w = valid_qk & mask_m[:, None] & (dist < EXTENT)
                    if RING_BIAS:
                        tl.store(
                            dbias_base + dbias_row_off[:, None] + offs_slot[None, :],
                            ds.to(dBias.dtype.element_ty),
                            mask=bias_mask_w,
                        )
                    else:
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
    Q,
    K,
    V,
    Bias,
    dO,
    LSE,
    Delta,
    dK,
    dV,
    FirstK,
    LastQ,
    Valid,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_be,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_delb,
    stride_delh,
    stride_delm,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dkd,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    stride_dvd,
    stride_fb,
    stride_fm,
    stride_lqb,
    stride_lqn,
    stride_mb,
    stride_mn,
    S,
    EXTENT,
    SM_SCALE,
    H_KV: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    WINDOW_FITS_EXTENT: tl.constexpr,
    BIAS_CONTIG_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RING_BIAS: tl.constexpr = False,
    WRITE_DS: tl.constexpr = False,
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
    if RING_BIAS:
        slot_start = tl.multiple_of(k_start & (EXTENT - 1), BLOCK_N)
        offs_slot = slot_start + tl.arange(0, BLOCK_N)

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
            q = tl.load(
                q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
            )
            lse2 = tl.load(lse_base + offs_m * stride_lm, mask=mask_m, other=0.0)
            first_k = tl.load(fk_base + offs_m * stride_fm, mask=mask_m, other=S)

            if WRITE_DS and WINDOW_FITS_EXTENT and RING_BIAS:
                qkT = tl.dot(k, tl.trans(q), out_dtype=tl.float32) * qk_scale
                valid_kq = (
                    (offs_n[:, None] <= offs_m[None, :])
                    & (offs_n[:, None] >= first_k[None, :])
                    & mask_m[None, :]
                    & v_mask[:, None]
                )
                bias_col_off = offs_m * stride_bm
                # Guard with always-true extent check so Triton keeps Bias as LDG.E.128 instead of
                # cp.async.cg (LDGSTS bypass-L1), avoiding in-place stall against STG.E.128 on Bias!
                if (start_m - (k_start + BLOCK_N - 1)) < EXTENT:
                    rel_mn = tl.load(
                        bias_base + bias_col_off[:, None] + offs_slot[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    relT = tl.trans(rel_mn)
                    qkT = qkT + relT * LOG2E
            else:
                qkT = tl.dot(k, tl.trans(q), out_dtype=tl.float32) * qk_scale

                distT = (offs_m[None, :] - offs_n[:, None]).to(tl.int32)
                valid_kq = (
                    (offs_n[:, None] <= offs_m[None, :])
                    & (offs_n[:, None] >= first_k[None, :])
                    & mask_m[None, :]
                    & v_mask[:, None]
                )
                if WINDOW_FITS_EXTENT:
                    bias_col_off = offs_m * stride_bm
                    if RING_BIAS:
                        rel_mn = tl.load(
                            bias_base + bias_col_off[:, None] + offs_slot[None, :],
                            mask=mask_m[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        relT = tl.trans(rel_mn)
                    else:
                        bias_mask = valid_kq & mask_n[:, None]
                        safe_distT = tl.where(bias_mask, distT, 0)
                        if BIAS_CONTIG_E:
                            relT = tl.load(
                                bias_base + bias_col_off[None, :] + safe_distT, mask=bias_mask, other=0.0
                            ).to(tl.float32)
                        else:
                            relT = tl.load(
                                bias_base + bias_col_off[None, :] + safe_distT * stride_be,
                                mask=bias_mask,
                                other=0.0,
                            ).to(tl.float32)
                    qkT = qkT + relT * LOG2E
                elif (start_m - (k_start + BLOCK_N - 1)) < EXTENT:
                    bias_mask = valid_kq & mask_n[:, None] & (distT < EXTENT)
                    bias_col_off = offs_m * stride_bm
                    if RING_BIAS:
                        rel_mn = tl.load(
                            bias_base + bias_col_off[:, None] + offs_slot[None, :],
                            mask=mask_m[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        relT = tl.where(bias_mask, tl.trans(rel_mn), 0.0)
                    else:
                        safe_distT = tl.where(bias_mask, distT, 0)
                        if BIAS_CONTIG_E:
                            relT = tl.load(
                                bias_base + bias_col_off[None, :] + safe_distT, mask=bias_mask, other=0.0
                            ).to(tl.float32)
                        else:
                            relT = tl.load(
                                bias_base + bias_col_off[None, :] + safe_distT * stride_be,
                                mask=bias_mask,
                                other=0.0,
                            ).to(tl.float32)
                    qkT = qkT + relT * LOG2E
            pT = tl.where(valid_kq, tl.math.exp2(qkT - lse2[None, :]), 0.0)

            do = tl.load(
                do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
            )
            Di = tl.load(del_base + offs_m * stride_delm, mask=mask_m, other=0.0)

            dv = tl.dot(pT.to(do.dtype), do, dv, out_dtype=tl.float32)
            dpT = tl.dot(v, tl.trans(do), out_dtype=tl.float32)
            dsT = pT * (dpT - Di[None, :])
            dsT_low = dsT.to(q.dtype)
            dk = tl.dot(dsT_low, q, dk, out_dtype=tl.float32)
            if WRITE_DS and WINDOW_FITS_EXTENT and RING_BIAS:
                # Overwrite EVERY in-window ring slot [first_k[q], q] (including invalid/padded keys where
                # pT == 0 -> dsT == 0.0) in-place in Bias via coalesced STG.E.128 on interior tiles!
                ds_mn = tl.trans(dsT_low).to(Bias.dtype.element_ty)
                hi_fk = tl.load(fk_base + tl.minimum(start_m + BLOCK_M - 1, S - 1) * stride_fm)
                st_row_off = offs_m * stride_bm
                if (k_start + BLOCK_N <= S) & (k_start + BLOCK_N - 1 <= start_m) & (k_start >= hi_fk):
                    tl.store(
                        bias_base + st_row_off[:, None] + offs_slot[None, :],
                        ds_mn,
                        mask=mask_m[:, None],
                    )
                else:
                    # Recompute store_mask inside else so LLVM keeps the interior STG.E.128 unmerged.
                    store_mask = (
                        (offs_n[None, :] <= offs_m[:, None])
                        & (offs_n[None, :] >= first_k[:, None])
                        & mask_n[None, :]
                        & mask_m[:, None]
                    )
                    tl.store(
                        bias_base + st_row_off[:, None] + offs_slot[None, :],
                        ds_mn,
                        mask=store_mask,
                    )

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


@triton.jit
def _inkling2_attn_bwd_dq_from_ds_kernel(
    dS,
    K,
    dQ,
    FirstK,
    stride_dsb,
    stride_dsh,
    stride_dsm,
    stride_dse,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_dqb,
    stride_dqh,
    stride_dqm,
    stride_dqd,
    stride_fb,
    stride_fm,
    S,
    EXTENT,
    SM_SCALE,
    H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Pure ``dQ = SM_SCALE * dS @ K`` backward kernel on circular-slot ring ``dS`` written by ``bwd_dkdv``."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)
    h_kv = h // GQA_GROUPS

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < S

    fk_base = FirstK + b * stride_fb
    first_k = tl.load(fk_base + offs_m * stride_fm, mask=mask_m, other=S)
    lo_k = tl.load(fk_base + q_start * stride_fm)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    ds_base = dS + b * stride_dsb + h * stride_dsh
    ds_row_off = offs_m * stride_dsm

    k_begin = (lo_k // BLOCK_N) * BLOCK_N
    k_end = tl.minimum(q_start + BLOCK_M, S)

    for start_n in range(k_begin, k_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < S
        slot_start = tl.multiple_of(start_n & (EXTENT - 1), BLOCK_N)
        offs_slot = slot_start + tl.arange(0, BLOCK_N)

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
        )
        ds = tl.load(ds_base + ds_row_off[:, None] + offs_slot[None, :], mask=mask_m[:, None], other=0.0)
        load_mask = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_k[:, None])
            & mask_n[None, :]
            & mask_m[:, None]
        )
        ds = tl.where(load_mask, ds, 0.0)
        dq = tl.dot(ds.to(k.dtype), k, dq, out_dtype=tl.float32)

    dq = (dq * SM_SCALE).to(dQ.dtype.element_ty)
    tl.store(
        dQ + b * stride_dqb + h * stride_dqh + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq,
        mask=mask_m[:, None],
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
            query,
            key,
            value,
            position_bias,
            sinks_3d,
            out,
            lse,
            first_k,
            valid_buf,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query.stride(3),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key.stride(3),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            value.stride(3),
            position_bias.stride(0),
            position_bias.stride(1),
            position_bias.stride(2),
            position_bias.stride(3),
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            first_k.stride(0),
            first_k.stride(1),
            valid_buf.stride(0),
            valid_buf.stride(1),
            S,
            E,
            scaling,
            H=H,
            GQA_GROUPS=gqa_groups,
            HEAD_DIM=D,
            HAS_VALID_MASK=has_valid,
            WINDOW_FITS_EXTENT=window_fits_extent,
            BIAS_CONTIG_E=position_bias.stride(3) == 1,
            BLOCK_M=bm,
            BLOCK_N=bn,
            INTERIOR_FAST=inkling_attn_fwd_interior_fast_enabled(),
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
            out,
            grad_out,
            sinks_3d,
            lse,
            delta,
            grad_sinks_3d,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            grad_out.stride(3),
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            grad_sinks_3d.stride(0),
            grad_sinks_3d.stride(1),
            grad_sinks_3d.stride(2),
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
                query,
                key,
                value,
                position_bias,
                grad_out,
                lse,
                delta,
                grad_q,
                grad_bias,
                first_k,
                valid_buf,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                key.stride(3),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                value.stride(3),
                position_bias.stride(0),
                position_bias.stride(1),
                position_bias.stride(2),
                position_bias.stride(3),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                grad_out.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                grad_q.stride(0),
                grad_q.stride(1),
                grad_q.stride(2),
                grad_q.stride(3),
                grad_bias.stride(0),
                grad_bias.stride(1),
                grad_bias.stride(2),
                grad_bias.stride(3),
                first_k.stride(0),
                first_k.stride(1),
                valid_buf.stride(0),
                valid_buf.stride(1),
                S,
                E,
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
                INTERIOR_FAST=inkling_attn_dq_interior_fast_enabled(S),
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
                query,
                key,
                value,
                position_bias,
                grad_out,
                lse,
                delta,
                grad_k,
                grad_v,
                first_k,
                last_q,
                valid_buf,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                key.stride(3),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                value.stride(3),
                position_bias.stride(0),
                position_bias.stride(1),
                position_bias.stride(2),
                position_bias.stride(3),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                grad_out.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                delta.stride(0),
                delta.stride(1),
                delta.stride(2),
                grad_k.stride(0),
                grad_k.stride(1),
                grad_k.stride(2),
                grad_k.stride(3),
                grad_v.stride(0),
                grad_v.stride(1),
                grad_v.stride(2),
                grad_v.stride(3),
                first_k.stride(0),
                first_k.stride(1),
                last_q.stride(0),
                last_q.stride(1),
                valid_buf.stride(0),
                valid_buf.stride(1),
                S,
                E,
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
    warmed_warpspec: set[tuple[int, int]] = set()
    for call in sorted(calls, key=str):
        if call.head_dim not in _SUPPORTED_HEAD_DIMS or call.heads % call.kv_heads != 0:
            continue
        q = (
            torch.zeros((1, seq, call.heads, call.head_dim), device=device, dtype=dtype)
            .transpose(1, 2)
            .detach()
            .requires_grad_()
        )
        k = (
            torch.zeros((1, seq, call.kv_heads, call.head_dim), device=device, dtype=dtype)
            .transpose(1, 2)
            .detach()
            .requires_grad_()
        )
        v = (
            torch.zeros((1, seq, call.kv_heads, call.head_dim), device=device, dtype=dtype)
            .transpose(1, 2)
            .detach()
            .requires_grad_()
        )
        sinks = (
            torch.zeros((1, seq, call.heads), device=device, dtype=dtype)
            .transpose(1, 2)
            .unsqueeze(-1)
            .detach()
            .requires_grad_()
        )
        if warm_standard:
            bias = (
                torch.zeros((1, seq, call.heads, call.extent), device=device, dtype=dtype)
                .transpose(1, 2)
                .detach()
                .requires_grad_()
            )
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
            ws_key = (call.head_dim, call.heads // call.kv_heads)
            if ws_key not in warmed_warpspec:
                warm_sm120_nvfp4_warpspec_attn(
                    dtype=dtype,
                    head_dim=call.head_dim,
                    d_rel=16,
                    gqa_groups=call.heads // call.kv_heads,
                    device=device,
                )
                warmed_warpspec.add(ws_key)
                warm_sm120_warpspec_fwd(
                    dtype=dtype,
                    head_dim=call.head_dim,
                    gqa_groups=call.heads // call.kv_heads,
                    device=device,
                )
                warm_sm120_warpspec_factored_fwd(
                    dtype=dtype,
                    head_dim=call.head_dim,
                    d_rel=16,
                    gqa_groups=call.heads // call.kv_heads,
                    device=device,
                )
                full_dq_m = cute_full_dq_mode()
                ws_dqdr_m = warpspec_dqdr_mode()
                warm_sm120_warpspec_factored_dkdv(
                    dtype=dtype,
                    head_dim=call.head_dim,
                    d_rel=16,
                    gqa_groups=call.heads // call.kv_heads,
                    device=device,
                )
                warm_sm120_cute_dq_dr(
                    dtype=dtype,
                    head_dim=call.head_dim,
                    d_rel=16,
                    num_heads=call.heads,
                    gqa_groups=call.heads // call.kv_heads,
                    device=device,
                )
                if full_dq_m == "on" or (full_dq_m == "auto" and ws_dqdr_m != "on"):
                    warm_sm120_warpspec_factored_bwd_dq(
                        dtype=dtype,
                        head_dim=call.head_dim,
                        d_rel=16,
                        gqa_groups=call.heads // call.kv_heads,
                        device=device,
                    )
                if ws_dqdr_m != "off":
                    warm_sm120_warpspec_factored_dq_dr(
                        dtype=dtype,
                        head_dim=call.head_dim,
                        d_rel=16,
                        gqa_groups=call.heads // call.kv_heads,
                        device=device,
                    )
    logger.info(
        f"Compiled SM120 Triton kernels for {len(calls)} inkling2_relative_flex signature(s) (factored_mode={mode})"
    )


# ---------------------------------------------------------------------------
# Tier 5c: Rank-16 Factored Relative Position Bias Fusion (Tensor Core + tl.gather)
# ---------------------------------------------------------------------------

DEFAULT_SM120_FACTORED_FWD_CFG = (32, 32, 8, 2)
DEFAULT_SM120_FACTORED_BWD_DQ_CFG = (32, 16, 8, 2)
DEFAULT_SM120_FACTORED_BWD_DKDV_CFG = (32, 32, 8, 2)


@triton.jit
def _inkling2_attn_factored_fwd_kernel(
    Q,
    K,
    V,
    R,
    P,
    Sinks,
    Out,
    LSE,
    FirstK,
    Valid,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_rb,
    stride_rm,
    stride_rh,
    stride_rr,
    stride_pr,
    stride_pe,
    stride_sb,
    stride_sh,
    stride_sm,
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_fb,
    stride_fm,
    stride_mb,
    stride_mn,
    S,
    EXTENT,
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

    q = tl.load(
        Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )
    r_tile = tl.load(
        R + b * stride_rb + h * stride_rh + offs_m[:, None] * stride_rm + offs_r[None, :] * stride_rr,
        mask=mask_m[:, None],
        other=0.0,
    )
    gather_idx = local_m[:, None] + (BLOCK_N - 1) - local_n[None, :]

    sink_val = tl.load(Sinks + b * stride_sb + h * stride_sh + offs_m * stride_sm, mask=mask_m, other=0.0).to(
        tl.float32
    )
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
        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
        )
        qk = tl.dot(q, tl.trans(k)) * qk_scale_log2

        d_base = q_start - (start_n + BLOCK_N - 1)
        d_offs = d_base + offs_s
        d_mask = (d_offs >= 0) & (d_offs < EXTENT)
        p_slice = tl.load(
            P + offs_r[:, None] * stride_pr + d_offs[None, :] * stride_pe, mask=d_mask[None, :], other=0.0
        )
        b_toep = tl.dot(r_tile, p_slice)
        bias = tl.gather(b_toep, gather_idx, axis=1)
        qk = qk + bias * LOG2E

        valid = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_k[:, None])
            & mask_n[None, :]
            & mask_m[:, None]
        )
        if HAS_VALID_MASK:
            valid_k = tl.load(Valid + b * stride_mb + offs_n * stride_mn, mask=mask_n, other=0) != 0
            valid = valid & valid_k[None, :]
        qk = tl.where(valid, qk, -1.0e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p_w = tl.where(valid, tl.math.exp2(qk - m_ij[:, None]), 0.0)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p_w, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0
        )
        acc = tl.dot(p_w.to(v.dtype), v, acc)
        m_i = m_ij

    inv_l = 1.0 / l_i
    out = (acc * inv_l[:, None]).to(Out.dtype.element_ty)
    lse = m_i + tl.math.log2(l_i)
    tl.store(
        Out + b * stride_ob + offs_m[:, None] * stride_om + h * stride_oh + offs_d[None, :] * stride_od,
        out,
        mask=mask_m[:, None],
    )
    tl.store(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm, lse, mask=mask_m)


@triton.jit
def _inkling2_attn_factored_bwd_dq_dr_kernel(
    Q,
    K,
    V,
    R,
    P,
    DO,
    LSE,
    Delta,
    DQ,
    DR,
    FirstK,
    Valid,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_rb,
    stride_rm,
    stride_rh,
    stride_rr,
    stride_pr,
    stride_pe,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_delb,
    stride_delh,
    stride_delm,
    stride_dqb,
    stride_dqh,
    stride_dqm,
    stride_dqd,
    stride_drb,
    stride_drm,
    stride_drh,
    stride_drr,
    stride_fb,
    stride_fm,
    stride_mb,
    stride_mn,
    S,
    EXTENT,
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

    q = tl.load(
        Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )
    r_tile = tl.load(
        R + b * stride_rb + h * stride_rh + offs_m[:, None] * stride_rm + offs_r[None, :] * stride_rr,
        mask=mask_m[:, None],
        other=0.0,
    )
    do = tl.load(
        DO + b * stride_dob + offs_m[:, None] * stride_dom + h * stride_doh + offs_d[None, :] * stride_dod,
        mask=mask_m[:, None],
        other=0.0,
    )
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
        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0
        )
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0
        )

        qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
        d_base = q_start - (start_n + BLOCK_N - 1)
        d_offs = d_base + offs_s
        d_mask = (d_offs >= 0) & (d_offs < EXTENT)
        p_slice = tl.load(
            P + offs_r[:, None] * stride_pr + d_offs[None, :] * stride_pe, mask=d_mask[None, :], other=0.0
        )
        b_toep = tl.dot(r_tile, p_slice)
        bias = tl.gather(b_toep, local_m[:, None] + (BLOCK_N - 1) - local_n[None, :], axis=1)
        qk = qk + bias * LOG2E

        valid = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_k[:, None])
            & mask_n[None, :]
            & mask_m[:, None]
        )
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
    tl.store(
        DQ + b * stride_dqb + h * stride_dqh + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq,
        mask=mask_m[:, None],
    )
    if WRITE_DR:
        tl.store(
            DR + b * stride_drb + offs_m[:, None] * stride_drm + h * stride_drh + offs_r[None, :] * stride_drr,
            dr.to(DR.dtype.element_ty),
            mask=mask_m[:, None],
        )


@triton.jit
def _inkling2_attn_factored_bwd_dkdv_kernel(
    Q,
    K,
    V,
    R,
    P,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    FirstK,
    LastQ,
    Valid,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_rb,
    stride_rm,
    stride_rh,
    stride_rr,
    stride_pr,
    stride_pe,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_dod,
    stride_lb,
    stride_lh,
    stride_lm,
    stride_delb,
    stride_delh,
    stride_delm,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dkd,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    stride_dvd,
    stride_fb,
    stride_fm,
    stride_lqb,
    stride_lqm,
    stride_mb,
    stride_mn,
    S,
    EXTENT,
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
            q = tl.load(
                q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0
            )
            r_tile = tl.load(
                r_base + offs_m[:, None] * stride_rm + offs_r[None, :] * stride_rr, mask=mask_m[:, None], other=0.0
            )
            do = tl.load(
                do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0
            )
            lse = tl.load(lse_base + offs_m * stride_lm, mask=mask_m, other=0.0)
            delta = tl.load(delta_base + offs_m * stride_delm, mask=mask_m, other=0.0)
            first_k = tl.load(FirstK + b * stride_fb + offs_m * stride_fm, mask=mask_m, other=S)

            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            d_base = start_m - (k_start + BLOCK_N - 1)
            d_offs = d_base + offs_s
            d_mask = (d_offs >= 0) & (d_offs < EXTENT)
            p_slice = tl.load(
                P + offs_r[:, None] * stride_pr + d_offs[None, :] * stride_pe, mask=d_mask[None, :], other=0.0
            )
            b_toep = tl.dot(r_tile, p_slice)
            bias = tl.gather(b_toep, gather_idx, axis=1)
            qk = qk + bias * LOG2E

            valid = (
                (offs_n[None, :] <= offs_m[:, None])
                & (offs_n[None, :] >= first_k[:, None])
                & mask_n[None, :]
                & mask_m[:, None]
            )
            if HAS_VALID_MASK:
                valid = valid & valid_k[None, :]
            p_w = tl.where(valid, tl.math.exp2(qk - lse[:, None]), 0.0)
            dv = tl.dot(tl.trans(p_w.to(do.dtype)), do, dv)
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(valid, p_w * (dp - delta[:, None]), 0.0)
            dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)

    dk = (dk * SM_SCALE).to(DK.dtype.element_ty)
    tl.store(
        DK + b * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk,
        mask=mask_n[:, None],
    )
    tl.store(
        DV + b * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(DV.dtype.element_ty),
        mask=mask_n[:, None],
    )


@triton.jit
def _inkling2_attn_factored_bwd_dkdv_write_ds_kernel(
    Q,
    K,
    V,
    R,
    P,
    dO,
    LSE,
    Delta,
    dK,
    dV,
    dS,
    FirstK,
    LastQ,
    Valid,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_rb,
    stride_rm,
    stride_rh,
    stride_pr,
    stride_dob,
    stride_dom,
    stride_doh,
    stride_lb,
    stride_lh,
    stride_delb,
    stride_delh,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    stride_dsb,
    stride_dsh,
    stride_dsm,
    stride_fb,
    stride_lqb,
    stride_mb,
    S,
    EXTENT,
    SM_SCALE,
    H_KV: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    SLICE: tl.constexpr,
    HAS_VALID_MASK: tl.constexpr,
    WINDOW_FITS_EXTENT: tl.constexpr,
    WRITE_DS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """On-the-fly rank-16 ``R @ P`` ring ``bwd_dkdv(WRITE_DS=True)`` (ZERO Bias HBM reads, ``STACK:0``, ``LDG.E.U16:0``).

    Uses 16-byte-aligned ``d_base = start_m - k_start - BLOCK_N`` (with ``SLICE = BLOCK_M + BLOCK_N``) so ``P``
    loads via 128-bit ``LDGSTS``, and computes BF16-rounded relative bias before loading ``Q``/``lse2``/``first_k``
    for zero-spill register recycling while writing ring BF16 ``dS`` via coalesced ``STG.E.128``.
    """
    pid_n = tl.program_id(0)
    pid_bhkv = tl.program_id(1)
    b = (pid_bhkv // H_KV).to(tl.int64)
    h_kv = (pid_bhkv % H_KV).to(tl.int64)

    k_start = pid_n * BLOCK_N
    local_n = tl.arange(0, BLOCK_N)
    offs_n = k_start + local_n
    local_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_r = tl.arange(0, D_REL)
    offs_s = tl.arange(0, SLICE)
    mask_n = offs_n < S

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = SM_SCALE * LOG2E

    k = tl.load(
        K + b * stride_kb + h_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :],
        mask=mask_n[:, None],
        other=0.0,
    )
    v = tl.load(
        V + b * stride_vb + h_kv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :],
        mask=mask_n[:, None],
        other=0.0,
    )

    if HAS_VALID_MASK:  # noqa: SIM108
        v_mask = tl.load(Valid + b * stride_mb + offs_n, mask=mask_n, other=0) > 0
    else:
        v_mask = mask_n

    last_n = tl.minimum(k_start + BLOCK_N - 1, S - 1)
    hi_q = tl.load(LastQ + b * stride_lqb + last_n)
    q_begin = (k_start // BLOCK_M) * BLOCK_M
    q_end = tl.minimum(hi_q + 1, S)

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    fk_base = FirstK + b * stride_fb
    if WRITE_DS and WINDOW_FITS_EXTENT:
        slot_start = tl.multiple_of(k_start & (EXTENT - 1), BLOCK_N)
        offs_slot = tl.max_contiguous(slot_start + local_n, BLOCK_N)

    for g in range(0, GQA_GROUPS):
        h = h_kv * GQA_GROUPS + g
        q_base = Q + b * stride_qb + h * stride_qh
        r_base = R + b * stride_rb + h * stride_rh
        do_base = dO + b * stride_dob + h * stride_doh
        ds_base = dS + b * stride_dsb + h * stride_dsh
        lse_base = LSE + b * stride_lb + h * stride_lh
        del_base = Delta + b * stride_delb + h * stride_delh

        for start_m in range(q_begin, q_end, BLOCK_M):
            offs_m = start_m + local_m
            mask_m = offs_m < S

            # Compute BF16 relative bias BEFORE loading Q/lse2/first_k so peak live regs stay <= 255 (STACK:0).
            if WINDOW_FITS_EXTENT:
                r_tile = tl.load(
                    r_base + offs_m[:, None] * tl.multiple_of(stride_rm, D_REL) + offs_r[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                )
                d_base = start_m - k_start - BLOCK_N
                d_offs = tl.max_contiguous(tl.multiple_of(d_base, 32) + offs_s, SLICE)
                d_mask = (d_offs >= 0) & (d_offs < EXTENT)
                p_slice = tl.load(
                    P + offs_r[:, None] * tl.multiple_of(stride_pr, 32) + d_offs[None, :],
                    mask=d_mask[None, :],
                    other=0.0,
                )
                b_toep = tl.dot(r_tile, p_slice, out_dtype=tl.float32).to(r_tile.dtype)
                gather_idx = (local_m[:, None] + BLOCK_N - local_n[None, :]).to(tl.int16)
                rel_mn = tl.gather(b_toep, gather_idx, axis=1)

            q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse2 = tl.load(lse_base + offs_m, mask=mask_m, other=0.0)
            first_k = tl.load(fk_base + offs_m, mask=mask_m, other=S)

            qkT = tl.dot(k, tl.trans(q), out_dtype=tl.float32) * qk_scale
            valid_kq = (
                (offs_n[:, None] <= offs_m[None, :])
                & (offs_n[:, None] >= first_k[None, :])
                & mask_m[None, :]
                & v_mask[:, None]
            )

            if WINDOW_FITS_EXTENT:
                qkT = qkT + tl.trans(rel_mn.to(tl.float32)) * LOG2E
            elif (start_m - (k_start + BLOCK_N - 1)) < EXTENT:
                r_tile = tl.load(
                    r_base + offs_m[:, None] * tl.multiple_of(stride_rm, D_REL) + offs_r[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                )
                d_base = start_m - k_start - BLOCK_N
                d_offs = tl.max_contiguous(tl.multiple_of(d_base, 32) + offs_s, SLICE)
                d_mask = (d_offs >= 0) & (d_offs < EXTENT)
                p_slice = tl.load(
                    P + offs_r[:, None] * tl.multiple_of(stride_pr, 32) + d_offs[None, :],
                    mask=d_mask[None, :],
                    other=0.0,
                )
                b_toep = tl.dot(r_tile, p_slice, out_dtype=tl.float32).to(r_tile.dtype)
                gather_idx = (local_m[:, None] + BLOCK_N - local_n[None, :]).to(tl.int16)
                rel_mn = tl.gather(b_toep, gather_idx, axis=1)
                qkT = qkT + tl.trans(rel_mn.to(tl.float32)) * LOG2E

            pT = tl.where(valid_kq, tl.math.exp2(qkT - lse2[None, :]), 0.0)

            do = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            Di = tl.load(del_base + offs_m, mask=mask_m, other=0.0)

            dv = tl.dot(pT.to(do.dtype), do, dv, out_dtype=tl.float32)
            dpT = tl.dot(v, tl.trans(do), out_dtype=tl.float32)
            dsT = pT * (dpT - Di[None, :])
            dsT_low = dsT.to(q.dtype)
            dk = tl.dot(dsT_low, q, dk, out_dtype=tl.float32)

            if WRITE_DS and WINDOW_FITS_EXTENT:
                ds_mn = tl.trans(dsT_low).to(dS.dtype.element_ty)
                hi_fk = tl.load(fk_base + tl.minimum(start_m + BLOCK_M - 1, S - 1))
                st_row_off = offs_m * stride_dsm
                if (k_start + BLOCK_N <= S) & (k_start + BLOCK_N - 1 <= start_m) & (k_start >= hi_fk):
                    tl.store(ds_base + st_row_off[:, None] + offs_slot[None, :], ds_mn, mask=mask_m[:, None])
                else:
                    store_mask = (
                        (offs_n[None, :] <= offs_m[:, None])
                        & (offs_n[None, :] >= first_k[:, None])
                        & mask_n[None, :]
                        & mask_m[:, None]
                    )
                    tl.store(ds_base + st_row_off[:, None] + offs_slot[None, :], ds_mn, mask=store_mask)

    dk = (dk * SM_SCALE).to(dK.dtype.element_ty)
    dv = dv.to(dV.dtype.element_ty)
    tl.store(
        dK + b * stride_dkb + h_kv * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :],
        dk,
        mask=mask_n[:, None],
    )
    tl.store(
        dV + b * stride_dvb + h_kv * stride_dvh + offs_n[:, None] * stride_dvn + offs_d[None, :],
        dv,
        mask=mask_n[:, None],
    )


@triton.jit
def _causal_panel_bias_prod_kernel(
    R,
    P,
    Bias,
    FirstK,
    stride_rb,
    stride_rh,
    stride_rr,
    stride_pr,
    stride_pe,
    stride_bb,
    stride_bh,
    stride_be,
    stride_fb,
    stride_fm,
    S,
    E,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Compute ``Bias[b, s, h, d] = R[b, s, h, :] @ P[:, d]`` for reachable distance columns only.

    Operates on contiguous flattened ``[S * H, D_REL]`` row tiles with reverse-CTA scheduling so longest
    panels launch first and ``R`` loads once per CTA; skips unreachable out-of-window / cross-doc columns.
    """
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)

    total_rows = S * H
    row_start = pid_m * BLOCK_M
    offs_row = row_start + tl.arange(0, BLOCK_M)
    mask_row = offs_row < total_rows
    offs_s = offs_row // H
    offs_r = tl.arange(0, D_REL)

    r_ptrs = R + b * stride_rb + offs_row[:, None].to(tl.int64) * stride_rh + offs_r[None, :] * stride_rr
    r_tile = tl.load(r_ptrs, mask=mask_row[:, None], other=0.0)

    fk = tl.load(FirstK + b * stride_fb + offs_s * stride_fm, mask=mask_row, other=S)
    row_max_d = tl.where(mask_row, tl.minimum(offs_s - fk, E - 1), -1)
    panel_e_limit = tl.max(row_max_d, axis=0) + 1

    b_row_ptrs = Bias + b * stride_bb + offs_row[:, None].to(tl.int64) * stride_bh
    offs_e_base = tl.arange(0, BLOCK_E)

    for e_start in range(0, panel_e_limit, BLOCK_E):
        offs_e = e_start + offs_e_base
        mask_e = offs_e < E
        p_tile = tl.load(
            P + offs_r[:, None] * stride_pr + offs_e[None, :] * stride_pe,
            mask=mask_e[None, :],
            other=0.0,
        )
        out = tl.dot(r_tile, p_tile, out_dtype=tl.float32).to(Bias.dtype.element_ty)
        tl.store(
            b_row_ptrs + offs_e[None, :] * stride_be,
            out,
            mask=mask_row[:, None] & mask_e[None, :],
        )


@triton.jit
def _causal_panel_dr_contract_kernel(
    dBias,
    P,
    dR,
    FirstK,
    stride_dbb,
    stride_dbh,
    stride_dbe,
    stride_pr,
    stride_pe,
    stride_drb,
    stride_drh,
    stride_drr,
    stride_fb,
    stride_fm,
    S,
    E,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Compute ``dR[b, s, h, :] = sum_{d=0}^{min(s - first_k[b,s], E-1)} dBias[b, s, h, d] * P[:, d]^T``.

    Reads ONLY reachable distance columns per row tile (masked by exact ``s - first_k[b, s]``), so stale
    out-of-window / cross-document / unreachable entries in an in-place reused ``bias`` buffer are never read.
    """
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)

    total_rows = S * H
    row_start = pid_m * BLOCK_M
    offs_row = row_start + tl.arange(0, BLOCK_M)
    mask_row = offs_row < total_rows
    offs_s = offs_row // H
    offs_r = tl.arange(0, D_REL)

    fk = tl.load(FirstK + b * stride_fb + offs_s * stride_fm, mask=mask_row, other=S)
    row_max_d = tl.where(mask_row, tl.minimum(offs_s - fk, E - 1), -1)
    panel_e_limit = tl.max(row_max_d, axis=0) + 1

    db_row_ptrs = dBias + b * stride_dbb + offs_row[:, None].to(tl.int64) * stride_dbh
    offs_e_base = tl.arange(0, BLOCK_E)

    dr_acc = tl.zeros([BLOCK_M, D_REL], dtype=tl.float32)

    for e_start in range(0, panel_e_limit, BLOCK_E):
        offs_e = e_start + offs_e_base
        mask_e = offs_e < E
        mask_db = mask_row[:, None] & (offs_e[None, :] <= row_max_d[:, None])
        db_tile = tl.load(db_row_ptrs + offs_e[None, :] * stride_dbe, mask=mask_db, other=0.0)
        p_t = tl.load(
            P + offs_r[None, :] * stride_pr + offs_e[:, None] * stride_pe,
            mask=mask_e[:, None],
            other=0.0,
        )
        dr_acc = tl.dot(db_tile, p_t, dr_acc, out_dtype=tl.float32)

    dr_ptrs = dR + b * stride_drb + offs_row[:, None].to(tl.int64) * stride_drh + offs_r[None, :] * stride_drr
    tl.store(dr_ptrs, dr_acc.to(dR.dtype.element_ty), mask=mask_row[:, None])


@triton.jit
def _causal_panel_bias_prod_ring_slot_kernel(
    R,
    P,
    Bias,
    FirstK,
    stride_rb,
    stride_rs,
    stride_rh,
    stride_rr,
    stride_pr,
    stride_pe,
    stride_bb,
    stride_bs,
    stride_bh,
    stride_be,
    stride_fb,
    stride_fm,
    S,
    E,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Ring-layout bias producer iterating aligned slot tiles ``slot_start = 0, BLOCK_E, ...`` per query ``s``.

    Writes 100% aligned coalesced 128-bit ``Bias[b, s, h, slot]`` for ``d = (s - slot) & (E - 1) <= max_d``
    while looking up ``P[:, d]`` from 32 KiB L1 cache (power-of-2 ``E >= BLOCK_E``).
    """
    s = (tl.num_programs(0) - 1) - tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    s64 = s.to(tl.int64)

    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    offs_r = tl.arange(0, D_REL)
    r_ptrs = (
        R + b * stride_rb + s64 * stride_rs + offs_h[:, None].to(tl.int64) * stride_rh + offs_r[None, :] * stride_rr
    )
    r_tile = tl.load(r_ptrs, mask=mask_h[:, None], other=0.0)

    fk = tl.load(FirstK + b * stride_fb + s64 * stride_fm)
    e_mask = E - 1
    max_d = tl.minimum(s - fk, e_mask)
    s_mod = s & e_mask

    b_base = Bias + b * stride_bb + s64 * stride_bs + offs_h[:, None].to(tl.int64) * stride_bh
    offs_e_base = tl.arange(0, BLOCK_E)

    for slot_start in range(0, E, BLOCK_E):
        in_tile = (s_mod >= slot_start) & (s_mod < slot_start + BLOCK_E)
        min_d = tl.where(in_tile, 0, (s - (slot_start + BLOCK_E - 1)) & e_mask)
        if min_d <= max_d:
            offs_slot = tl.multiple_of(slot_start, BLOCK_E) + offs_e_base
            d_slot = (s - offs_slot) & e_mask
            p_tile = tl.load(P + offs_r[:, None] * stride_pr + d_slot[None, :] * stride_pe)
            out = tl.dot(r_tile, p_tile, out_dtype=tl.float32).to(Bias.dtype.element_ty)
            tl.store(b_base + offs_slot[None, :] * stride_be, out, mask=mask_h[:, None])


@triton.jit
def _causal_panel_dr_contract_ring_slot_kernel(
    dBias,
    P,
    dR,
    FirstK,
    stride_dbb,
    stride_dbs,
    stride_dbh,
    stride_dbe,
    stride_pr,
    stride_pe,
    stride_drb,
    stride_drs,
    stride_drh,
    stride_drr,
    stride_fb,
    stride_fm,
    S,
    E,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Ring-layout ``dBias -> dR`` contraction iterating aligned slot tiles per query ``s`` (128-bit coalesced)."""
    s = (tl.num_programs(0) - 1) - tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    s64 = s.to(tl.int64)

    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    offs_r = tl.arange(0, D_REL)

    fk = tl.load(FirstK + b * stride_fb + s64 * stride_fm)
    e_mask = E - 1
    max_d = tl.minimum(s - fk, e_mask)
    s_mod = s & e_mask

    db_base = dBias + b * stride_dbb + s64 * stride_dbs + offs_h[:, None].to(tl.int64) * stride_dbh
    offs_e_base = tl.arange(0, BLOCK_E)
    dr_acc = tl.zeros([BLOCK_H, D_REL], dtype=tl.float32)

    for slot_start in range(0, E, BLOCK_E):
        in_tile = (s_mod >= slot_start) & (s_mod < slot_start + BLOCK_E)
        min_d = tl.where(in_tile, 0, (s - (slot_start + BLOCK_E - 1)) & e_mask)
        if min_d <= max_d:
            offs_slot = tl.multiple_of(slot_start, BLOCK_E) + offs_e_base
            d_slot = (s - offs_slot) & e_mask
            db_tile = tl.load(db_base + offs_slot[None, :] * stride_dbe, mask=mask_h[:, None], other=0.0)
            db_tile = tl.where(d_slot[None, :] <= max_d, db_tile, 0.0)
            p_tile = tl.load(P + offs_r[:, None] * stride_pr + d_slot[None, :] * stride_pe)
            dr_acc = tl.dot(db_tile, tl.trans(p_tile), dr_acc, out_dtype=tl.float32)

    dr_ptrs = (
        dR
        + b * stride_drb
        + s64 * stride_drs
        + offs_h[:, None].to(tl.int64) * stride_drh
        + offs_r[None, :] * stride_drr
    )
    tl.store(dr_ptrs, dr_acc.to(dR.dtype.element_ty), mask=mask_h[:, None])


@triton.jit
def _causal_panel_bias_prod_ring_dtile_kernel(
    R,
    P,
    Bias,
    FirstK,
    stride_rb,
    stride_rh,
    stride_rr,
    stride_pr,
    stride_pe,
    stride_bb,
    stride_bh,
    stride_be,
    stride_fb,
    stride_fm,
    S,
    E,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    ASCENDING_SLOT: tl.constexpr,
):
    """Ring-layout ``128x128`` distance-tiled producer scattering to ``slot = (s - d) & (E - 1)``."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)

    total_rows = S * H
    row_start = pid_m * BLOCK_M
    offs_row = row_start + tl.arange(0, BLOCK_M)
    mask_row = offs_row < total_rows
    offs_s = offs_row // H
    offs_r = tl.arange(0, D_REL)

    r_ptrs = R + b * stride_rb + offs_row[:, None].to(tl.int64) * stride_rh + offs_r[None, :] * stride_rr
    r_tile = tl.load(r_ptrs, mask=mask_row[:, None], other=0.0)

    fk = tl.load(FirstK + b * stride_fb + offs_s * stride_fm, mask=mask_row, other=S)
    e_mask = E - 1
    row_max_d = tl.where(mask_row, tl.minimum(offs_s - fk, e_mask), -1)
    panel_e_limit = tl.max(row_max_d, axis=0) + 1

    b_row_ptrs = Bias + b * stride_bb + offs_row[:, None].to(tl.int64) * stride_bh
    offs_e_base = tl.arange(0, BLOCK_E)

    for e_start in range(0, panel_e_limit, BLOCK_E):
        offs_e = e_start + (BLOCK_E - 1) - offs_e_base if ASCENDING_SLOT else e_start + offs_e_base
        mask_e = offs_e < E
        p_tile = tl.load(
            P + offs_r[:, None] * stride_pr + offs_e[None, :] * stride_pe,
            mask=mask_e[None, :],
            other=0.0,
        )
        out = tl.dot(r_tile, p_tile, out_dtype=tl.float32).to(Bias.dtype.element_ty)
        slots = (offs_s[:, None] - offs_e[None, :]) & e_mask
        mask_store = mask_row[:, None] & (offs_e[None, :] <= row_max_d[:, None])
        tl.store(b_row_ptrs + slots * stride_be, out, mask=mask_store)


@triton.jit
def _causal_panel_dr_contract_ring_dtile_kernel(
    dBias,
    P,
    dR,
    FirstK,
    stride_dbb,
    stride_dbh,
    stride_dbe,
    stride_pr,
    stride_pe,
    stride_drb,
    stride_drh,
    stride_drr,
    stride_fb,
    stride_fm,
    S,
    E,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    ASCENDING_SLOT: tl.constexpr,
):
    """Ring-layout ``64x128`` distance-tiled ``dBias -> dR`` contraction gathering from ``slot = (s - d) & (E - 1)``."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)

    total_rows = S * H
    row_start = pid_m * BLOCK_M
    offs_row = row_start + tl.arange(0, BLOCK_M)
    mask_row = offs_row < total_rows
    offs_s = offs_row // H
    offs_r = tl.arange(0, D_REL)

    fk = tl.load(FirstK + b * stride_fb + offs_s * stride_fm, mask=mask_row, other=S)
    e_mask = E - 1
    row_max_d = tl.where(mask_row, tl.minimum(offs_s - fk, e_mask), -1)
    panel_e_limit = tl.max(row_max_d, axis=0) + 1

    db_row_ptrs = dBias + b * stride_dbb + offs_row[:, None].to(tl.int64) * stride_dbh
    offs_e_base = tl.arange(0, BLOCK_E)
    dr_acc = tl.zeros([BLOCK_M, D_REL], dtype=tl.float32)

    for e_start in range(0, panel_e_limit, BLOCK_E):
        offs_e = e_start + (BLOCK_E - 1) - offs_e_base if ASCENDING_SLOT else e_start + offs_e_base
        mask_e = offs_e < E
        mask_db = mask_row[:, None] & (offs_e[None, :] <= row_max_d[:, None])
        slots = (offs_s[:, None] - offs_e[None, :]) & e_mask
        db_tile = tl.load(db_row_ptrs + slots * stride_dbe, mask=mask_db, other=0.0)
        p_t = tl.load(
            P + offs_r[None, :] * stride_pr + offs_e[:, None] * stride_pe,
            mask=mask_e[:, None],
            other=0.0,
        )
        dr_acc = tl.dot(db_tile, p_t, dr_acc, out_dtype=tl.float32)

    dr_ptrs = dR + b * stride_drb + offs_row[:, None].to(tl.int64) * stride_drh + offs_r[None, :] * stride_drr
    tl.store(dr_ptrs, dr_acc.to(dR.dtype.element_ty), mask=mask_row[:, None])


def _launch_causal_panel_bias_prod(
    rel_c: torch.Tensor,
    proj_c: torch.Tensor,
    bias_bsh: torch.Tensor,
    first_k: torch.Tensor,
    *,
    ring_mode: str = "off",
) -> None:
    """Launch SM120 zero-spill causal-panel bias producer on contiguous ``[B, S, H, ...]`` (distance or ring)."""
    b, s, h, d_rel = rel_c.shape
    e = proj_c.shape[1]
    if ring_mode == "slot":
        block_h = max(16, triton.next_power_of_2(h))
        block_e = min(128, e)
        _causal_panel_bias_prod_ring_slot_kernel[(s, b)](
            rel_c,
            proj_c,
            bias_bsh,
            first_k,
            rel_c.stride(0),
            rel_c.stride(1),
            rel_c.stride(2),
            rel_c.stride(3),
            proj_c.stride(0),
            proj_c.stride(1),
            bias_bsh.stride(0),
            bias_bsh.stride(1),
            bias_bsh.stride(2),
            bias_bsh.stride(3),
            first_k.stride(0),
            first_k.stride(1),
            s,
            e,
            H=h,
            D_REL=d_rel,
            BLOCK_H=block_h,
            BLOCK_E=block_e,
            num_warps=4,
            num_stages=2,
        )
        return
    if ring_mode in ("asc", "scatter"):
        bm = 64
        block_e = min(128, e)
        _causal_panel_bias_prod_ring_dtile_kernel[(triton.cdiv(s * h, bm), b)](
            rel_c,
            proj_c,
            bias_bsh,
            first_k,
            rel_c.stride(0),
            rel_c.stride(2),
            rel_c.stride(3),
            proj_c.stride(0),
            proj_c.stride(1),
            bias_bsh.stride(0),
            bias_bsh.stride(2),
            bias_bsh.stride(3),
            first_k.stride(0),
            first_k.stride(1),
            s,
            e,
            H=h,
            D_REL=d_rel,
            BLOCK_M=bm,
            BLOCK_E=block_e,
            ASCENDING_SLOT=(ring_mode == "asc"),
            num_warps=4,
            num_stages=2,
        )
        return
    bm = 128
    _causal_panel_bias_prod_kernel[(triton.cdiv(s * h, bm), b)](
        rel_c,
        proj_c,
        bias_bsh,
        first_k,
        rel_c.stride(0),
        rel_c.stride(2),
        rel_c.stride(3),
        proj_c.stride(0),
        proj_c.stride(1),
        bias_bsh.stride(0),
        bias_bsh.stride(2),
        bias_bsh.stride(3),
        first_k.stride(0),
        first_k.stride(1),
        s,
        e,
        H=h,
        D_REL=d_rel,
        BLOCK_M=bm,
        BLOCK_E=128,
        num_warps=4,
        num_stages=2,
    )


def _launch_causal_panel_dr_contract(
    dbias_bsh: torch.Tensor,
    proj_c: torch.Tensor,
    grad_r: torch.Tensor,
    first_k: torch.Tensor,
    *,
    ring_mode: str = "off",
) -> None:
    """Launch SM120 zero-spill masked ``dBias -> dR`` contraction on contiguous buffers (distance or ring)."""
    b, s, h, e = dbias_bsh.shape
    d_rel = proj_c.shape[0]
    if ring_mode == "slot":
        block_h = max(16, triton.next_power_of_2(h))
        block_e = min(128, e)
        _causal_panel_dr_contract_ring_slot_kernel[(s, b)](
            dbias_bsh,
            proj_c,
            grad_r,
            first_k,
            dbias_bsh.stride(0),
            dbias_bsh.stride(1),
            dbias_bsh.stride(2),
            dbias_bsh.stride(3),
            proj_c.stride(0),
            proj_c.stride(1),
            grad_r.stride(0),
            grad_r.stride(1),
            grad_r.stride(2),
            grad_r.stride(3),
            first_k.stride(0),
            first_k.stride(1),
            s,
            e,
            H=h,
            D_REL=d_rel,
            BLOCK_H=block_h,
            BLOCK_E=block_e,
            num_warps=4,
            num_stages=2,
        )
        return
    if ring_mode in ("asc", "scatter"):
        bm = 64
        block_e = min(128, e)
        _causal_panel_dr_contract_ring_dtile_kernel[(triton.cdiv(s * h, bm), b)](
            dbias_bsh,
            proj_c,
            grad_r,
            first_k,
            dbias_bsh.stride(0),
            dbias_bsh.stride(2),
            dbias_bsh.stride(3),
            proj_c.stride(0),
            proj_c.stride(1),
            grad_r.stride(0),
            grad_r.stride(2),
            grad_r.stride(3),
            first_k.stride(0),
            first_k.stride(1),
            s,
            e,
            H=h,
            D_REL=d_rel,
            BLOCK_M=bm,
            BLOCK_E=block_e,
            ASCENDING_SLOT=(ring_mode == "asc"),
            num_warps=4,
            num_stages=2,
        )
        return
    bm = 64
    _causal_panel_dr_contract_kernel[(triton.cdiv(s * h, bm), b)](
        dbias_bsh,
        proj_c,
        grad_r,
        first_k,
        dbias_bsh.stride(0),
        dbias_bsh.stride(2),
        dbias_bsh.stride(3),
        proj_c.stride(0),
        proj_c.stride(1),
        grad_r.stride(0),
        grad_r.stride(2),
        grad_r.stride(3),
        first_k.stride(0),
        first_k.stride(1),
        s,
        e,
        H=h,
        D_REL=d_rel,
        BLOCK_M=bm,
        BLOCK_E=128,
        num_warps=4,
        num_stages=2,
    )


def _nvfp4_layer_allowed(layer_idx: int | None, window_fits_extent: bool) -> bool:
    """Select eligible NVFP4 layers; unknown logical indices stay BF16 for selective policies."""
    policy = inkling_nvfp4_attn_layer_policy()
    return not (
        (policy == "sliding_only" and (layer_idx is None or layer_idx % 6 == 5 or not window_fits_extent))
        or (policy == "skip_ends" and (layer_idx is None or layer_idx in (0, 46, 47)))
        or (policy == "full_only" and (layer_idx is None or layer_idx % 6 != 5))
    )


def resolve_warpspec_dqdr_min_seq(window_fits_extent: bool) -> int:
    """Per-row sequence length from which ``HALO_INKLING2_WARPSPEC_DQDR=auto`` routes a layer to the warp-spec factored
    ``dQ + dR``: ``8192``, or on a full-attention layer ``HALO_ATTN_FULL_DQDR_MIN_SEQ``, never above ``8192``.
    """
    if not window_fits_extent:
        return min(inkling_attn_full_dqdr_min_seq(), WARPSPEC_DQDR_AUTO_MIN_SEQ)
    return WARPSPEC_DQDR_AUTO_MIN_SEQ


def resolve_warpspec_dqdr_interior_fast(window_fits_extent: bool, seq_len: int) -> bool:
    """Whether the warp-spec factored ``dQ + dR`` skips its in-band ``dQ`` checks on a row of ``seq_len``:
    ``HALO_INKLING_ATTN_DQ_INTERIOR_FAST`` read at that length, or at ``INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ`` on a row
    that ``resolve_warpspec_dqdr_min_seq`` takes below that length. Resolve it once per backward: the eligibility check
    under capture and the launch must pick the same compiled variant.
    """
    if resolve_warpspec_dqdr_min_seq(window_fits_extent) <= seq_len < INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ:
        return inkling_attn_dq_interior_fast_enabled(INKLING_DQ_INTERIOR_FAST_AUTO_MIN_SEQ)
    return inkling_attn_dq_interior_fast_enabled(seq_len)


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
        layer_idx: int | None,
        fwd_cfg: tuple[int, int, int, int],
        bwd_dq_cfg: tuple[int, int, int, int],
        bwd_dkdv_cfg: tuple[int, int, int, int],
        ds_extent: int = 0,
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

        if can_use_sm120_nvfp4_warpspec_attn(
            query, key, value, rel_states, proj_c, sinks_3d, first_k, valid
        ) and _nvfp4_layer_allowed(layer_idx, window_fits_extent):
            nvfp4_qk = (
                window_fits_extent
                if inkling_nvfp4_attn_layer_policy() == "hybrid_full_pvbwd"
                else nvfp4_warpspec_attn_mode() == "all"
            )
            dev_ctx = torch.cuda.device(query.device) if query.is_cuda else contextlib.nullcontext()
            with dev_ctx:
                fwd_prep = launch_sm120_nvfp4_warpspec_fwd(
                    query,
                    key,
                    value,
                    rel_states,
                    proj_c,
                    sinks_3d,
                    first_k,
                    valid,
                    out,
                    lse,
                    scaling,
                    window_fits_extent=window_fits_extent,
                    nvfp4_qk=nvfp4_qk,
                )
            ctx.save_for_backward(
                query,
                key,
                value,
                rel_states,
                proj_c,
                sinks_3d,
                out,
                lse,
                first_k,
                last_q,
                valid if has_valid else torch.empty(0, device=query.device, dtype=torch.int8),
                torch.empty(0, device=query.device, dtype=rel_states.dtype),
                *(fwd_prep if nvfp4_warpspec_reuse_max_seq() >= S else ()),
            )
            ctx.has_valid = has_valid
            ctx.has_saved_bias = False
            ctx.used_nvfp4_warpspec = True
            ctx.nvfp4_qk = nvfp4_qk
            ctx.ring_mode = "off"
            ctx.scaling = scaling
            ctx.window_fits_extent = window_fits_extent
            ctx.bwd_dq_cfg = bwd_dq_cfg
            ctx.bwd_dkdv_cfg = bwd_dkdv_cfg
            return out

        ctx.used_nvfp4_warpspec = False

        # Causal-panel transient-bias forward: computes only reachable bias columns (0..max_d) in a single
        # zero-spill Triton kernel, runs the fast non-factored forward kernel, and drops bias for large batches
        # (> 64 MiB), so only rank-16 rel_states is saved across all 48 layers (a bias of at most 64 MiB
        # keeps bias_bsh to skip backward rebuild while still getting zero-memset in-place dBias + masked dR!).
        bias_bytes = B * H * S * E * rel_states.element_size()
        use_recompute = (
            env_flag("HALO_INKLING2_FACTORED_RECOMPUTE_BWD", True)
            and bias_bytes <= _FACTORED_RECOMPUTE_BWD_MAX_BIAS_BYTES
        )
        saved_bias: torch.Tensor | None = None
        fwd_ring_bn = _resolve_sm120_fwd_cfg(
            DEFAULT_SM120_FWD_CFG, D, window_fits_extent, ring_bias=True, seq_len=S, extent=E
        )[1]
        dkdv_ring_bn = _resolve_sm120_dkdv_cfg(DEFAULT_SM120_BWD_DKDV_CFG, B, H_KV, S, D, ring_bias=True, extent=E)[1]
        dq_ring_bn = _resolve_sm120_dq_cfg(
            DEFAULT_SM120_BWD_DQ_CFG, B, H, S, D, ring_bias=True, window_fits_extent=window_fits_extent, extent=E
        )[1]
        dq_ds_bn = _resolve_sm120_dq_from_ds_cfg(D, E)[1] if _reuse_ds_enabled() else 0
        max_bn = max(fwd_ring_bn, dq_ring_bn, dkdv_ring_bn, dq_ds_bn)
        active_ring = resolve_ring_bias_mode(B * S, E, max_bn)
        use_ring = active_ring != "off"
        bm, bn, nw, ns = _resolve_sm120_fwd_cfg(
            DEFAULT_SM120_FWD_CFG, D, window_fits_extent, ring_bias=use_ring, seq_len=S, extent=E
        )
        if use_recompute:
            rel_c = rel_states if rel_states.is_contiguous() else rel_states.contiguous()
            can_bwd_linear_ds_reuse = (
                (not use_ring)
                and ring_bias_mode() == "auto"
                and _reuse_ds_enabled()
                and _factored_dkdv_ds_enabled()
                and window_fits_extent
                and (B * S >= 1024)
                and (S <= E)
                and ((S & 31) == 0)
                and D == 128
                and D_REL == 16
                and (H % H_KV == 0)
                and E >= 64
                and ((E & (E - 1)) == 0)
                and can_use_ring_bias_layout(E, dkdv_ring_bn)
                and warpspec_dkdv_mode() != "off"
                and cute_dq_dr_mode() != "off"
                and is_sm120_gpu(query.device)
                and (not torch.compiler.is_compiling())
                and query.dtype in (torch.bfloat16, torch.float16)
                and key.dtype == query.dtype
                and value.dtype == query.dtype
                and rel_c.dtype == query.dtype
                and proj_c.dtype == query.dtype
            )
            if (
                bias_bytes > _FACTORED_SAVE_BIAS_MAX_BYTES or warpspec_factored_fwd_mode() == "on"
            ) and can_use_sm120_warpspec_factored_fwd(
                query,
                key,
                value,
                rel_c,
                proj_c,
                sinks_3d,
                first_k,
                valid,
                out,
                lse,
                use_ring=use_ring,
                window_fits_extent=window_fits_extent,
            ):
                launch_sm120_warpspec_factored_fwd(
                    query,
                    key,
                    value,
                    rel_c,
                    proj_c,
                    sinks_3d,
                    first_k,
                    valid,
                    out,
                    lse,
                    scaling,
                    window_fits_extent=window_fits_extent,
                )
            else:
                bias_bsh = torch.empty((B, S, H, E), device=query.device, dtype=rel_states.dtype)
                _launch_causal_panel_bias_prod(rel_c, proj_c, bias_bsh, first_k, ring_mode=active_ring)
                if can_use_sm120_warpspec_fwd(
                    query,
                    key,
                    value,
                    bias_bsh,
                    sinks_3d,
                    first_k,
                    valid,
                    out,
                    lse,
                    use_ring=use_ring,
                    window_fits_extent=window_fits_extent,
                ):
                    launch_sm120_warpspec_fwd(
                        query,
                        key,
                        value,
                        bias_bsh,
                        sinks_3d,
                        first_k,
                        valid,
                        out,
                        lse,
                        scaling,
                        window_fits_extent=window_fits_extent,
                    )
                else:
                    bias = bias_bsh.transpose(1, 2)
                    fwd_extra = {"maxnreg": 168} if (bm, bn, nw, ns) == DEFAULT_SM120_FWD_SLIDING_CFG else {}
                    _inkling2_attn_fwd_kernel[(triton.cdiv(S, bm), B * H)](
                        query,
                        key,
                        value,
                        bias,
                        sinks_3d,
                        out,
                        lse,
                        first_k,
                        valid_buf,
                        query.stride(0),
                        query.stride(1),
                        query.stride(2),
                        query.stride(3),
                        key.stride(0),
                        key.stride(1),
                        key.stride(2),
                        key.stride(3),
                        value.stride(0),
                        value.stride(1),
                        value.stride(2),
                        value.stride(3),
                        bias.stride(0),
                        bias.stride(1),
                        bias.stride(2),
                        bias.stride(3),
                        sinks_3d.stride(0),
                        sinks_3d.stride(1),
                        sinks_3d.stride(2),
                        out.stride(0),
                        out.stride(1),
                        out.stride(2),
                        out.stride(3),
                        lse.stride(0),
                        lse.stride(1),
                        lse.stride(2),
                        first_k.stride(0),
                        first_k.stride(1),
                        valid_buf.stride(0),
                        valid_buf.stride(1),
                        S,
                        E,
                        scaling,
                        H=H,
                        GQA_GROUPS=gqa_groups,
                        HEAD_DIM=D,
                        HAS_VALID_MASK=has_valid,
                        WINDOW_FITS_EXTENT=window_fits_extent,
                        BIAS_CONTIG_E=True,
                        BLOCK_M=bm,
                        BLOCK_N=bn,
                        RING_BIAS=use_ring,
                        INTERIOR_FAST=inkling_attn_fwd_interior_fast_enabled(),
                        num_warps=nw,
                        num_stages=ns,
                        **fwd_extra,
                    )
                    del bias
                if bias_bytes <= _FACTORED_SAVE_BIAS_MAX_BYTES and not can_bwd_linear_ds_reuse:
                    saved_bias = bias_bsh
                del bias_bsh
        else:
            bm, bn, nw, ns = fwd_cfg
            slice_w = triton.next_power_of_2(bm + bn - 1)
            _inkling2_attn_factored_fwd_kernel[(triton.cdiv(S, bm), B * H)](
                query,
                key,
                value,
                rel_states,
                proj_c,
                sinks_3d,
                out,
                lse,
                first_k,
                valid_buf,
                query.stride(0),
                query.stride(1),
                query.stride(2),
                query.stride(3),
                key.stride(0),
                key.stride(1),
                key.stride(2),
                key.stride(3),
                value.stride(0),
                value.stride(1),
                value.stride(2),
                value.stride(3),
                rel_states.stride(0),
                rel_states.stride(1),
                rel_states.stride(2),
                rel_states.stride(3),
                proj_c.stride(0),
                proj_c.stride(1),
                sinks_3d.stride(0),
                sinks_3d.stride(1),
                sinks_3d.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                first_k.stride(0),
                first_k.stride(1),
                valid_buf.stride(0),
                valid_buf.stride(1),
                S,
                E,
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

        has_saved_bias = saved_bias is not None
        eff_ds_extent = (
            ds_extent
            if (ds_extent > 0 and ds_extent <= E and window_fits_extent and (use_ring or can_bwd_linear_ds_reuse))
            else E
        )
        ctx.save_for_backward(
            query,
            key,
            value,
            rel_states,
            proj_c,
            sinks_3d,
            out,
            lse,
            first_k,
            last_q,
            valid if has_valid else torch.empty(0, device=query.device, dtype=torch.int8),
            saved_bias if has_saved_bias else torch.empty(0, device=query.device, dtype=rel_states.dtype),
        )
        ctx.has_valid = has_valid
        ctx.has_saved_bias = has_saved_bias
        ctx.ds_extent = eff_ds_extent
        ctx.ring_mode = active_ring
        ctx.scaling = scaling
        ctx.window_fits_extent = window_fits_extent
        ctx.bwd_dq_cfg = bwd_dq_cfg
        ctx.bwd_dkdv_cfg = bwd_dkdv_cfg
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            query,
            key,
            value,
            rel_states,
            proj_c,
            sinks_3d,
            out,
            lse,
            first_k,
            last_q,
            valid_saved,
            bias_saved,
        ) = ctx.saved_tensors[:12]
        B, H, S, D = query.shape
        H_KV = key.shape[1]
        gqa_groups = H // H_KV
        D_REL, E = proj_c.shape
        has_valid = ctx.has_valid
        valid_opt = valid_saved if has_valid else None
        valid_buf = valid_saved if has_valid else first_k

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        needs_dq = ctx.needs_input_grad[0]
        needs_dk = ctx.needs_input_grad[1]
        needs_dv = ctx.needs_input_grad[2]
        needs_dr = ctx.needs_input_grad[3]
        needs_dsinks = ctx.needs_input_grad[5]
        if ctx.used_nvfp4_warpspec:
            if not (needs_dq or needs_dk or needs_dv or needs_dr or needs_dsinks):
                return (None,) * 16
            dev_ctx = torch.cuda.device(query.device) if query.is_cuda else contextlib.nullcontext()
            with dev_ctx:
                grad_q_nv, grad_k_nv, grad_v_nv, grad_r_nv, grad_sinks_3d_nv = launch_sm120_nvfp4_warpspec_bwd(
                    query,
                    key,
                    value,
                    rel_states,
                    proj_c,
                    sinks_3d,
                    out,
                    lse,
                    grad_out,
                    first_k,
                    last_q,
                    valid_opt,
                    ctx.scaling,
                    window_fits_extent=ctx.window_fits_extent,
                    needs_dq=needs_dq,
                    needs_dk=needs_dk,
                    needs_dv=needs_dv,
                    needs_dr=needs_dr,
                    needs_dsinks=needs_dsinks,
                    fwd_prep=ctx.saved_tensors[12:] or None,
                    nvfp4_qk=ctx.nvfp4_qk,
                )
            grad_sinks_nv = grad_sinks_3d_nv.unsqueeze(-1) if needs_dsinks and grad_sinks_3d_nv is not None else None
            return (
                grad_q_nv,
                grad_k_nv,
                grad_v_nv,
                grad_r_nv,
                None,
                grad_sinks_nv,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        delta = torch.empty((B, H, S), device=query.device, dtype=torch.float32)
        grad_sinks_3d = torch.empty((B, H, S), device=query.device, dtype=sinks_3d.dtype) if needs_dsinks else delta

        pre_bm = 64
        _inkling2_attn_bwd_preprocess_kernel[(triton.cdiv(S, pre_bm), B * H)](
            out,
            grad_out,
            sinks_3d,
            lse,
            delta,
            grad_sinks_3d,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            grad_out.stride(3),
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            grad_sinks_3d.stride(0),
            grad_sinks_3d.stride(1),
            grad_sinks_3d.stride(2),
            S,
            H=H,
            HEAD_DIM=D,
            COMPUTE_DSINKS=needs_dsinks,
            BLOCK_M=pre_bm,
            num_warps=4,
            num_stages=1,
        )
        grad_sinks = grad_sinks_3d.unsqueeze(-1) if needs_dsinks else None

        # Q-stationary SM120 warp-specialized full-layer backward (S > E, non-windowed):
        # pairs Sm120WarpSpecFactoredBwdDkDv with zero-atomic Sm120WarpSpecFactoredBwdDq
        # (on-the-fly R @ P + register-resident dQ & dR), eliminating the 384 MB..1.5 GB bias_bsh buffer,
        # bias_prod, Triton bwd_dq, and dr_contract.
        # Yields to HALO_INKLING2_WARPSPEC_DQDR (auto/on) when HALO_INKLING_CUTE_FULL_DQ is left at auto.
        use_warpspec_full_dq = False
        rel_c_full: torch.Tensor | None = None
        prefer_full_dq = cute_full_dq_mode() == "on" or (
            cute_full_dq_mode() == "auto" and warpspec_dqdr_mode() == "off"
        )
        if prefer_full_dq and (not ctx.window_fits_extent) and (needs_dq or needs_dr):
            rel_c_full = (
                rel_states
                if (rel_states.stride(-1) == 1 and (rel_states.stride(1) % D_REL) == 0)
                else rel_states.contiguous()
            )
            dev_ctx = torch.cuda.device(query.device) if query.is_cuda else contextlib.nullcontext()
            with dev_ctx:
                use_warpspec_full_dq = can_use_sm120_warpspec_factored_bwd_dq(
                    query,
                    key,
                    value,
                    rel_c_full,
                    proj_c,
                    grad_out,
                    lse,
                    delta,
                    first_k,
                    valid_opt,
                    window_fits_extent=ctx.window_fits_extent,
                    compute_dq=needs_dq,
                    compute_dr=needs_dr,
                )
                if use_warpspec_full_dq:
                    dkdv_can_skip_bias = not (needs_dk or needs_dv)
                    grad_k_fast: torch.Tensor | None = None
                    grad_v_fast: torch.Tensor | None = None
                    if not dkdv_can_skip_bias:
                        grad_k_fast = torch.empty((B, H_KV, S, D), device=query.device, dtype=key.dtype)
                        grad_v_fast = torch.empty((B, H_KV, S, D), device=query.device, dtype=value.dtype)
                        if can_use_sm120_warpspec_factored_dkdv(
                            query,
                            key,
                            value,
                            rel_c_full,
                            proj_c,
                            grad_out,
                            lse,
                            delta,
                            grad_k_fast,
                            grad_v_fast,
                            None,
                            first_k,
                            last_q,
                            valid_opt,
                            use_ring=False,
                            window_fits_extent=False,
                            write_ds=False,
                        ):
                            launch_sm120_warpspec_factored_dkdv(
                                query,
                                key,
                                value,
                                rel_c_full,
                                proj_c,
                                grad_out,
                                lse,
                                delta,
                                grad_k_fast,
                                grad_v_fast,
                                None,
                                first_k,
                                last_q,
                                valid_opt,
                                ctx.scaling,
                                window_fits_extent=False,
                                write_ds=False,
                            )
                            dkdv_can_skip_bias = True
                        else:
                            if cute_full_dq_mode() == "on":
                                raise RuntimeError(
                                    "HALO_INKLING_CUTE_FULL_DQ=on requires companion "
                                    "Sm120WarpSpecFactoredBwdDkDv when dK/dV gradients are needed, "
                                    "but it is unavailable (HALO_INKLING2_WARPSPEC_DKDV is off, "
                                    "below its auto token threshold, or uncached during CUDA Graph capture)."
                                )
                            grad_k_fast = None
                            grad_v_fast = None
                    if dkdv_can_skip_bias:
                        grad_q_fast = (
                            torch.empty((B, H, S, D), device=query.device, dtype=query.dtype) if needs_dq else None
                        )
                        grad_r_fast = (
                            torch.empty((B, S, H, D_REL), device=query.device, dtype=rel_states.dtype)
                            if needs_dr
                            else None
                        )
                        launch_sm120_warpspec_factored_bwd_dq(
                            query,
                            key,
                            value,
                            rel_c_full,
                            proj_c,
                            grad_out,
                            lse,
                            delta,
                            grad_q_fast,
                            grad_r_fast,
                            first_k,
                            valid_opt,
                            ctx.scaling,
                        )
                        if not needs_dk:
                            grad_k_fast = None
                        if not needs_dv:
                            grad_v_fast = None
                        return (
                            grad_q_fast,
                            grad_k_fast,
                            grad_v_fast,
                            grad_r_fast,
                            None,
                            grad_sinks,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )

        # Causal-panel zero-memset in-place backward:
        # 1) Reuse saved forward bias (<= 64 MiB) or rebuild reachable columns via _causal_panel_bias_prod_kernel.
        # 2) Run bwd_dkdv FIRST while bias holds forward Bias.
        # 3) Run bwd_dq IN-PLACE overwriting bias with dBias + explicit 0.0 for masked slots (ZERO zeros_like,
        #    ZERO second 48 MiB..1.5 GiB allocation!).
        # 4) Contract dR via _causal_panel_dr_contract_kernel over reachable distance columns only.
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
            active_ring = ctx.ring_mode
            use_ring = active_ring != "off"
            # When S <= E under RING_BIAS="auto", ring slot == linear key index (k % E == k),
            # so if forward omitted saved_bias for SM120 linear dS-reuse, backward runs factored dkdv -> CuTe dQ+dR
            # while the forward stays on the linear-bias Triton path.
            effective_ring = use_ring or (
                (not ctx.has_saved_bias)
                and ring_bias_mode() == "auto"
                and ctx.window_fits_extent
                and (B * S >= 1024)
                and (S <= E)
                and (needs_dk or needs_dv)
                and (needs_dq or needs_dr)
                and D == 128
                and D_REL == 16
            )

            # Opt-in ring dS-reuse path (RING_BIAS + WINDOW_FITS_EXTENT only):
            # bwd_dkdv writes ring BF16 dS via coalesced STG.E.128 (+ explicit 0.0 on invalid/padded keys),
            # and pure dQ = scale * dS @ K consumes it via 100% LDGSTS.E.BYPASS.128!
            # Explicit on bypasses dS reuse at every shape; auto bypasses it from the same sequence threshold as DQDR.
            warpspec_dqdr_m = warpspec_dqdr_mode()
            bypass_ds_reuse_for_warpspec = (
                (warpspec_dqdr_m == "on" or (warpspec_dqdr_m == "auto" and S >= WARPSPEC_DQDR_AUTO_MIN_SEQ))
                and (not use_warpspec_full_dq)
                and (_reuse_ds_mode() != "on")
            )
            use_ds_reuse = (
                _reuse_ds_enabled()
                and (not bypass_ds_reuse_for_warpspec)
                and effective_ring
                and ctx.window_fits_extent
                and (needs_dk or needs_dv)
                and (needs_dq or needs_dr)
            )
            # On-the-fly rank-16 R @ P inside bwd_dkdv(WRITE_DS=True): when bias was not saved from forward,
            # skip backward bias_prod entirely (zero Bias HBM write+read!) and write only ring BF16 dS!
            use_factored_dkdv_ds = (
                use_ds_reuse
                and (not ctx.has_saved_bias)
                and _factored_dkdv_ds_enabled()
                and D <= 128
                and D_REL == 16
                and E >= 32
                and (E & 31) == 0
                and rel_states.dtype == query.dtype
                and proj_c.dtype == query.dtype
                and query.stride(-1) == 1
                and key.stride(-1) == 1
                and value.stride(-1) == 1
                and proj_c.stride(-1) == 1
                and (proj_c.stride(0) & 31) == 0
                and first_k.stride(-1) == 1
                and last_q.stride(-1) == 1
                and valid_buf.stride(-1) == 1
            )

            use_factored_dqdr = False
            dqdr_interior_fast = resolve_warpspec_dqdr_interior_fast(ctx.window_fits_extent, S)
            rel_c_ws = (
                rel_states
                if (rel_states.stride(-1) == 1 and (rel_states.stride(1) % D_REL) == 0)
                else rel_states.contiguous()
            )
            if (
                (not use_warpspec_full_dq)
                and (not use_ds_reuse)
                and (needs_dq or needs_dr)
                and warpspec_dqdr_m != "off"
            ):
                grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype)
                grad_r = torch.empty((B, S, H, D_REL), device=query.device, dtype=rel_states.dtype)
                use_factored_dqdr = can_use_sm120_warpspec_factored_dq_dr(
                    query,
                    key,
                    value,
                    rel_c_ws,
                    proj_c,
                    grad_out,
                    lse,
                    delta,
                    grad_q,
                    grad_r,
                    first_k,
                    valid_opt,
                    window_fits_extent=ctx.window_fits_extent,
                    auto_min_seq=resolve_warpspec_dqdr_min_seq(ctx.window_fits_extent),
                    interior_fast=dqdr_interior_fast,
                )
                if not use_factored_dqdr:
                    grad_q = None
                    grad_r = None

            if needs_dk or needs_dv:
                grad_k = torch.empty((B, H_KV, S, D), device=query.device, dtype=key.dtype)
                grad_v = torch.empty((B, H_KV, S, D), device=query.device, dtype=value.dtype)

            can_skip_bias_for_dkdv = (not (needs_dk or needs_dv)) or (
                (not use_ds_reuse)
                and can_use_sm120_warpspec_factored_dkdv(
                    query,
                    key,
                    value,
                    rel_states,
                    proj_c,
                    grad_out,
                    lse,
                    delta,
                    grad_k,
                    grad_v,
                    None,
                    first_k,
                    last_q,
                    valid_opt,
                    use_ring=use_ring,
                    window_fits_extent=ctx.window_fits_extent,
                    write_ds=False,
                )
            )
            can_skip_bias_for_dqdr = (not (needs_dq or needs_dr)) or use_factored_dqdr or use_warpspec_full_dq
            skip_bias_bsh = (
                (not ctx.has_saved_bias)
                and (not use_factored_dkdv_ds)
                and (not use_ds_reuse)
                and can_skip_bias_for_dkdv
                and can_skip_bias_for_dqdr
            )

            bias_bsh: torch.Tensor | None = None
            bias: torch.Tensor | None = None
            if ctx.has_saved_bias:
                bias_bsh = bias_saved if bias_saved.is_contiguous() else bias_saved.contiguous()
                bias = bias_bsh.transpose(1, 2)
            elif use_factored_dkdv_ds:
                ds_extent = getattr(ctx, "ds_extent", E)
                if ds_extent < E and (
                    not (needs_dq and needs_dr and B * S >= 2048 and S >= 128)
                    or D != 128
                    or D_REL != 16
                    or E < 64
                    or (E & (E - 1)) != 0
                    or warpspec_dkdv_mode() == "off"
                    or cute_dq_dr_mode() == "off"
                    or not is_sm120_gpu(query.device)
                ):
                    ds_extent = E
                bias_bsh = torch.empty((B, S, H, ds_extent), device=query.device, dtype=rel_states.dtype)
                bias = bias_bsh.transpose(1, 2)
            elif not skip_bias_bsh:
                rel_c = rel_states if rel_states.is_contiguous() else rel_states.contiguous()
                bias_bsh = torch.empty((B, S, H, E), device=query.device, dtype=rel_states.dtype)
                _launch_causal_panel_bias_prod(rel_c, proj_c, bias_bsh, first_k, ring_mode=active_ring)
                bias = bias_bsh.transpose(1, 2)

            # Run bwd_dkdv FIRST (on-the-fly R @ P -> write-only ring dS when use_factored_dkdv_ds, else read Bias)!
            if needs_dk or needs_dv:
                if use_factored_dkdv_ds:
                    rel_c = rel_c_ws
                    if can_use_sm120_warpspec_factored_dkdv(
                        query,
                        key,
                        value,
                        rel_c,
                        proj_c,
                        grad_out,
                        lse,
                        delta,
                        grad_k,
                        grad_v,
                        bias_bsh,
                        first_k,
                        last_q,
                        valid_opt,
                        use_ring=effective_ring,
                        window_fits_extent=True,
                        write_ds=True,
                    ):
                        launch_sm120_warpspec_factored_dkdv(
                            query,
                            key,
                            value,
                            rel_c,
                            proj_c,
                            grad_out,
                            lse,
                            delta,
                            grad_k,
                            grad_v,
                            bias_bsh,
                            first_k,
                            last_q,
                            valid_opt,
                            ctx.scaling,
                            window_fits_extent=True,
                            write_ds=True,
                        )
                    else:
                        bm, bn, nw, ns = DEFAULT_SM120_FACTORED_BWD_DKDV_DS_CFG
                        slice_w = triton.next_power_of_2(bm + bn)
                        _inkling2_attn_factored_bwd_dkdv_write_ds_kernel[(triton.cdiv(S, bn), B * H_KV)](
                            query,
                            key,
                            value,
                            rel_c,
                            proj_c,
                            grad_out,
                            lse,
                            delta,
                            grad_k,
                            grad_v,
                            bias,
                            first_k,
                            last_q,
                            valid_buf,
                            query.stride(0),
                            query.stride(1),
                            query.stride(2),
                            key.stride(0),
                            key.stride(1),
                            key.stride(2),
                            value.stride(0),
                            value.stride(1),
                            value.stride(2),
                            rel_c.stride(0),
                            rel_c.stride(1),
                            rel_c.stride(2),
                            proj_c.stride(0),
                            grad_out.stride(0),
                            grad_out.stride(1),
                            grad_out.stride(2),
                            lse.stride(0),
                            lse.stride(1),
                            delta.stride(0),
                            delta.stride(1),
                            grad_k.stride(0),
                            grad_k.stride(1),
                            grad_k.stride(2),
                            grad_v.stride(0),
                            grad_v.stride(1),
                            grad_v.stride(2),
                            bias.stride(0),
                            bias.stride(1),
                            bias.stride(2),
                            first_k.stride(0),
                            last_q.stride(0),
                            valid_buf.stride(0),
                            S,
                            E,
                            ctx.scaling,
                            H_KV=H_KV,
                            GQA_GROUPS=gqa_groups,
                            HEAD_DIM=D,
                            D_REL=D_REL,
                            SLICE=slice_w,
                            HAS_VALID_MASK=has_valid,
                            WINDOW_FITS_EXTENT=True,
                            WRITE_DS=True,
                            BLOCK_M=bm,
                            BLOCK_N=bn,
                            num_warps=nw,
                            num_stages=ns,
                        )
                elif (not use_ds_reuse) and can_use_sm120_warpspec_factored_dkdv(
                    query,
                    key,
                    value,
                    rel_states,
                    proj_c,
                    grad_out,
                    lse,
                    delta,
                    grad_k,
                    grad_v,
                    None,
                    first_k,
                    last_q,
                    valid_opt,
                    use_ring=use_ring,
                    window_fits_extent=ctx.window_fits_extent,
                    write_ds=False,
                ):
                    launch_sm120_warpspec_factored_dkdv(
                        query,
                        key,
                        value,
                        rel_states,
                        proj_c,
                        grad_out,
                        lse,
                        delta,
                        grad_k,
                        grad_v,
                        None,
                        first_k,
                        last_q,
                        valid_opt,
                        ctx.scaling,
                        window_fits_extent=ctx.window_fits_extent,
                        write_ds=False,
                    )
                else:
                    bm, bn, nw, ns = _resolve_sm120_dkdv_cfg(
                        DEFAULT_SM120_BWD_DKDV_CFG, B, H_KV, S, D, ring_bias=use_ring, extent=E
                    )
                    dkdv_extra = {"maxnreg": 168} if (bm, bn, nw, ns) == DEFAULT_SM120_BWD_DKDV_SMALL_GRID_CFG else {}
                    _inkling2_attn_bwd_dkdv_kernel[(triton.cdiv(S, bn), B * H_KV)](
                        query,
                        key,
                        value,
                        bias,
                        grad_out,
                        lse,
                        delta,
                        grad_k,
                        grad_v,
                        first_k,
                        last_q,
                        valid_buf,
                        query.stride(0),
                        query.stride(1),
                        query.stride(2),
                        query.stride(3),
                        key.stride(0),
                        key.stride(1),
                        key.stride(2),
                        key.stride(3),
                        value.stride(0),
                        value.stride(1),
                        value.stride(2),
                        value.stride(3),
                        bias.stride(0),
                        bias.stride(1),
                        bias.stride(2),
                        bias.stride(3),
                        grad_out.stride(0),
                        grad_out.stride(1),
                        grad_out.stride(2),
                        grad_out.stride(3),
                        lse.stride(0),
                        lse.stride(1),
                        lse.stride(2),
                        delta.stride(0),
                        delta.stride(1),
                        delta.stride(2),
                        grad_k.stride(0),
                        grad_k.stride(1),
                        grad_k.stride(2),
                        grad_k.stride(3),
                        grad_v.stride(0),
                        grad_v.stride(1),
                        grad_v.stride(2),
                        grad_v.stride(3),
                        first_k.stride(0),
                        first_k.stride(1),
                        last_q.stride(0),
                        last_q.stride(1),
                        valid_buf.stride(0),
                        valid_buf.stride(1),
                        S,
                        E,
                        ctx.scaling,
                        H_KV=H_KV,
                        GQA_GROUPS=gqa_groups,
                        HEAD_DIM=D,
                        HAS_VALID_MASK=has_valid,
                        WINDOW_FITS_EXTENT=ctx.window_fits_extent,
                        BIAS_CONTIG_E=True,
                        BLOCK_M=bm,
                        BLOCK_N=bn,
                        RING_BIAS=effective_ring,
                        WRITE_DS=use_ds_reuse,
                        num_warps=nw,
                        num_stages=ns,
                        **dkdv_extra,
                    )
                if not needs_dk:
                    grad_k = None
                if not needs_dv:
                    grad_v = None

            # Run bwd_dq SECOND (fused CuTe-DSL dQ+dR when eligible, else pure ring dQ + dR contract, else full bwd_dq)!
            if use_ds_reuse:
                fused_dq_dr_ran = False
                if needs_dq and needs_dr:
                    grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype)
                    grad_r = torch.empty((B, S, H, D_REL), device=query.device, dtype=rel_states.dtype)
                    if can_use_sm120_cute_dq_dr(bias, key, proj_c, grad_q, grad_r, first_k):
                        launch_sm120_cute_dq_dr(bias, key, proj_c, grad_q, grad_r, first_k, ctx.scaling)
                        fused_dq_dr_ran = True
                if not fused_dq_dr_ran:
                    if needs_dq:
                        if grad_q is None:
                            grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype)
                        bm, bn, nw, ns = _resolve_sm120_dq_from_ds_cfg(D, E)
                        _inkling2_attn_bwd_dq_from_ds_kernel[(triton.cdiv(S, bm), B * H)](
                            bias,
                            key,
                            grad_q,
                            first_k,
                            bias.stride(0),
                            bias.stride(1),
                            bias.stride(2),
                            bias.stride(3),
                            key.stride(0),
                            key.stride(1),
                            key.stride(2),
                            key.stride(3),
                            grad_q.stride(0),
                            grad_q.stride(1),
                            grad_q.stride(2),
                            grad_q.stride(3),
                            first_k.stride(0),
                            first_k.stride(1),
                            S,
                            E,
                            ctx.scaling,
                            H=H,
                            GQA_GROUPS=gqa_groups,
                            HEAD_DIM=D,
                            BLOCK_M=bm,
                            BLOCK_N=bn,
                            num_warps=nw,
                            num_stages=ns,
                        )
                    if needs_dr:
                        if grad_r is None:
                            grad_r = torch.empty((B, S, H, D_REL), device=query.device, dtype=rel_states.dtype)
                        _launch_causal_panel_dr_contract(
                            bias_bsh,
                            proj_c,
                            grad_r,
                            first_k,
                            ring_mode="slot" if effective_ring else active_ring,
                        )
            elif needs_dq or needs_dr:
                if use_warpspec_full_dq and rel_c_full is not None:
                    dev_ctx_fb = torch.cuda.device(query.device) if query.is_cuda else contextlib.nullcontext()
                    with dev_ctx_fb:
                        grad_q = (
                            torch.empty((B, H, S, D), device=query.device, dtype=query.dtype) if needs_dq else None
                        )
                        grad_r = (
                            torch.empty((B, S, H, D_REL), device=query.device, dtype=rel_states.dtype)
                            if needs_dr
                            else None
                        )
                        launch_sm120_warpspec_factored_bwd_dq(
                            query,
                            key,
                            value,
                            rel_c_full,
                            proj_c,
                            grad_out,
                            lse,
                            delta,
                            grad_q,
                            grad_r,
                            first_k,
                            valid_opt,
                            ctx.scaling,
                        )
                elif use_factored_dqdr:
                    assert grad_q is not None and grad_r is not None
                    launch_sm120_warpspec_factored_dq_dr(
                        query,
                        key,
                        value,
                        rel_c_ws,
                        proj_c,
                        grad_out,
                        lse,
                        delta,
                        grad_q,
                        grad_r,
                        first_k,
                        valid_opt,
                        ctx.scaling,
                        window_fits_extent=ctx.window_fits_extent,
                        interior_fast=dqdr_interior_fast,
                    )
                else:
                    grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype)
                    bm, bn, nw, ns = _resolve_sm120_dq_cfg(
                        DEFAULT_SM120_BWD_DQ_CFG,
                        B,
                        H,
                        S,
                        D,
                        ring_bias=use_ring,
                        window_fits_extent=ctx.window_fits_extent,
                        extent=E,
                    )
                    _inkling2_attn_bwd_dq_kernel[(triton.cdiv(S, bm), B * H)](
                        query,
                        key,
                        value,
                        bias,
                        grad_out,
                        lse,
                        delta,
                        grad_q,
                        bias,
                        first_k,
                        valid_buf,
                        query.stride(0),
                        query.stride(1),
                        query.stride(2),
                        query.stride(3),
                        key.stride(0),
                        key.stride(1),
                        key.stride(2),
                        key.stride(3),
                        value.stride(0),
                        value.stride(1),
                        value.stride(2),
                        value.stride(3),
                        bias.stride(0),
                        bias.stride(1),
                        bias.stride(2),
                        bias.stride(3),
                        grad_out.stride(0),
                        grad_out.stride(1),
                        grad_out.stride(2),
                        grad_out.stride(3),
                        lse.stride(0),
                        lse.stride(1),
                        lse.stride(2),
                        delta.stride(0),
                        delta.stride(1),
                        delta.stride(2),
                        grad_q.stride(0),
                        grad_q.stride(1),
                        grad_q.stride(2),
                        grad_q.stride(3),
                        bias.stride(0),
                        bias.stride(1),
                        bias.stride(2),
                        bias.stride(3),
                        first_k.stride(0),
                        first_k.stride(1),
                        valid_buf.stride(0),
                        valid_buf.stride(1),
                        S,
                        E,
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
                        INPLACE_ZERO_MASKED=needs_dr,
                        RING_BIAS=use_ring,
                        INTERIOR_FAST=inkling_attn_dq_interior_fast_enabled(S),
                        num_warps=nw,
                        num_stages=ns,
                    )
                    if needs_dr:
                        grad_r = torch.empty((B, S, H, D_REL), device=query.device, dtype=rel_states.dtype)
                        _launch_causal_panel_dr_contract(bias_bsh, proj_c, grad_r, first_k, ring_mode=active_ring)
                if not needs_dq:
                    grad_q = None
                if not needs_dr:
                    grad_r = None

            del bias_bsh, bias
            return (
                grad_q,
                grad_k,
                grad_v,
                grad_r,
                None,
                grad_sinks,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        if needs_dq or needs_dr:
            if use_warpspec_full_dq and rel_c_full is not None:
                dev_ctx_fb2 = torch.cuda.device(query.device) if query.is_cuda else contextlib.nullcontext()
                with dev_ctx_fb2:
                    grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype) if needs_dq else None
                    grad_r = (
                        torch.empty((B, S, H, D_REL), device=query.device, dtype=rel_states.dtype)
                        if needs_dr
                        else None
                    )
                    launch_sm120_warpspec_factored_bwd_dq(
                        query,
                        key,
                        value,
                        rel_c_full,
                        proj_c,
                        grad_out,
                        lse,
                        delta,
                        grad_q,
                        grad_r,
                        first_k,
                        valid_opt,
                        ctx.scaling,
                    )
            else:
                grad_q = torch.empty((B, H, S, D), device=query.device, dtype=query.dtype)
                grad_r = torch.empty_like(rel_states) if needs_dr else rel_states
                bm, bn, nw, ns = ctx.bwd_dq_cfg
                slice_w = triton.next_power_of_2(bm + bn - 1)
                _inkling2_attn_factored_bwd_dq_dr_kernel[(triton.cdiv(S, bm), B * H)](
                    query,
                    key,
                    value,
                    rel_states,
                    proj_c,
                    grad_out,
                    lse,
                    delta,
                    grad_q,
                    grad_r,
                    first_k,
                    valid_buf,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    query.stride(3),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    key.stride(3),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    value.stride(3),
                    rel_states.stride(0),
                    rel_states.stride(1),
                    rel_states.stride(2),
                    rel_states.stride(3),
                    proj_c.stride(0),
                    proj_c.stride(1),
                    grad_out.stride(0),
                    grad_out.stride(1),
                    grad_out.stride(2),
                    grad_out.stride(3),
                    lse.stride(0),
                    lse.stride(1),
                    lse.stride(2),
                    delta.stride(0),
                    delta.stride(1),
                    delta.stride(2),
                    grad_q.stride(0),
                    grad_q.stride(1),
                    grad_q.stride(2),
                    grad_q.stride(3),
                    grad_r.stride(0),
                    grad_r.stride(1),
                    grad_r.stride(2),
                    grad_r.stride(3),
                    first_k.stride(0),
                    first_k.stride(1),
                    valid_buf.stride(0),
                    valid_buf.stride(1),
                    S,
                    E,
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
            if can_use_sm120_warpspec_factored_dkdv(
                query,
                key,
                value,
                rel_states,
                proj_c,
                grad_out,
                lse,
                delta,
                grad_k,
                grad_v,
                None,
                first_k,
                last_q,
                valid_opt,
                use_ring=False,
                window_fits_extent=ctx.window_fits_extent,
                write_ds=False,
            ):
                launch_sm120_warpspec_factored_dkdv(
                    query,
                    key,
                    value,
                    rel_states,
                    proj_c,
                    grad_out,
                    lse,
                    delta,
                    grad_k,
                    grad_v,
                    None,
                    first_k,
                    last_q,
                    valid_opt,
                    ctx.scaling,
                    window_fits_extent=ctx.window_fits_extent,
                    write_ds=False,
                )
            else:
                bm, bn, nw, ns = ctx.bwd_dkdv_cfg
                slice_w = triton.next_power_of_2(bm + bn - 1)
                _inkling2_attn_factored_bwd_dkdv_kernel[(triton.cdiv(S, bn), B * H_KV)](
                    query,
                    key,
                    value,
                    rel_states,
                    proj_c,
                    grad_out,
                    lse,
                    delta,
                    grad_k,
                    grad_v,
                    first_k,
                    last_q,
                    valid_buf,
                    query.stride(0),
                    query.stride(1),
                    query.stride(2),
                    query.stride(3),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2),
                    key.stride(3),
                    value.stride(0),
                    value.stride(1),
                    value.stride(2),
                    value.stride(3),
                    rel_states.stride(0),
                    rel_states.stride(1),
                    rel_states.stride(2),
                    rel_states.stride(3),
                    proj_c.stride(0),
                    proj_c.stride(1),
                    grad_out.stride(0),
                    grad_out.stride(1),
                    grad_out.stride(2),
                    grad_out.stride(3),
                    lse.stride(0),
                    lse.stride(1),
                    lse.stride(2),
                    delta.stride(0),
                    delta.stride(1),
                    delta.stride(2),
                    grad_k.stride(0),
                    grad_k.stride(1),
                    grad_k.stride(2),
                    grad_k.stride(3),
                    grad_v.stride(0),
                    grad_v.stride(1),
                    grad_v.stride(2),
                    grad_v.stride(3),
                    first_k.stride(0),
                    first_k.stride(1),
                    last_q.stride(0),
                    last_q.stride(1),
                    valid_buf.stride(0),
                    valid_buf.stride(1),
                    S,
                    E,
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

        return (
            grad_q,
            grad_k,
            grad_v,
            grad_r,
            None,
            grad_sinks,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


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
    layer_idx: int | None = None,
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
    ds_extent = extent
    if sliding_window is not None and window_fits_extent:
        w_pow2 = 1 << max(6, (int(sliding_window) - 1).bit_length())
        if w_pow2 < extent:
            ds_extent = w_pow2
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
        layer_idx,
        fwd_cfg,
        bwd_dq_cfg,
        bwd_dkdv_cfg,
        int(ds_extent),
    )
