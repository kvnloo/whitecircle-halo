"""Fused SM120 MoE router + sigmoid + bias + top-8 + counting sort + 8-sparse backward.

Uses exact-FP32 ``F.linear`` logits with fused post-router/sort/sparse-backward below
``HALO_SM120_FUSED_ROUTER_MIN_TOKENS`` (0 top-8 flips), and 1-pass BF16-MMA fused logits at or above it.
"""

from __future__ import annotations

import os
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag, env_int, router_fwd_opt_enabled
from halo.hardware import is_sm120_gpu

_SM120_NUM_SMS = 188
_SM120_FUSED_ROUTER_DEFAULT_MIN_TOKENS = 2048
_SM120_FUSED_ROUTER_MAX_EXPERTS = 128
_SM120_FUSED_ROUTER_TOP_K = 8

_router_fp32_weight_cache: dict[int, tuple[int, int, tuple[int, ...], torch.device, torch.Tensor]] = {}


def _get_cached_fp32_weight(w_c: torch.Tensor) -> torch.Tensor:
    """Return FP32 contiguous view/cast of frozen ``w_c``, caching static GPU weights across CUDA graph replays."""
    if w_c.requires_grad:
        return w_c.float()
    tid = id(w_c)
    ptr = w_c.data_ptr()
    ver = w_c._version
    shape = tuple(w_c.shape)
    dev = w_c.device
    entry = _router_fp32_weight_cache.get(tid)
    if entry is not None and entry[0] == ptr and entry[1] == ver and entry[2] == shape and entry[3] == dev:
        return entry[4]
    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return w_c.float()
    w_f = w_c.float().contiguous()
    _router_fp32_weight_cache[tid] = (ptr, ver, shape, dev, w_f)
    weakref.finalize(w_c, _router_fp32_weight_cache.pop, tid, None)
    return w_f


def sm120_fused_router_min_tokens() -> int:
    """Minimum token count for the fused SM120 router+sort fast path (default 2048)."""
    return max(1, env_int("HALO_SM120_FUSED_ROUTER_MIN_TOKENS", _SM120_FUSED_ROUTER_DEFAULT_MIN_TOKENS))


def can_use_sm120_fused_router_sort(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
) -> bool:
    """Whether ``fused_sm120_router_sort`` applies to ``(x, weight, bias, top_k)``."""
    if not env_flag("HALO_SM120_EXACT_ROUTER", True):
        return False
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not (x.is_cuda and weight.is_cuda) and not interpret:
        return False
    if x.is_cuda and not is_sm120_gpu(x.device):
        return False
    if torch.compiler.is_compiling():
        return False
    if hasattr(x, "_local_tensor") or hasattr(weight, "_local_tensor"):
        return False
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        return False
    if top_k != _SM120_FUSED_ROUTER_TOP_K:
        return False
    n_rows, k_dim = x.shape
    e_dim = weight.shape[0]
    if n_rows <= 0 or e_dim < top_k or e_dim > _SM120_FUSED_ROUTER_MAX_EXPERTS:
        return False
    if k_dim < 16 or (k_dim % 16) != 0:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if bias is not None:
        if hasattr(bias, "_local_tensor") or bias.ndim != 1 or bias.shape[0] != e_dim:
            return False
        if bias.device != x.device or bias.dtype not in (torch.bfloat16, torch.float32):
            return False
    return True


@triton.jit(do_not_specialize=["N", "stride_lm"])
def _fused_router_logits_topk_hist_fwd_kernel(
    logits_ptr,
    bias_ptr,
    top_idx_ptr,
    top_w_ptr,
    s_topk_ptr,
    denom_ptr,
    hist_ptr,
    N,
    stride_lm,
    scale,
    E: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EVEN_E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused sigmoid + bias + top-8 + renorm*scale + block histogram from exact FP32 router logits (0 flips)."""
    tile_id = tl.program_id(0).to(tl.int64)
    offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = offs_m < N
    n_idx = tl.arange(0, BLOCK_N)
    offs_n = n_idx.to(tl.int64)
    n_mask = n_idx < E
    neg_inf = -float("inf")
    stride_lm_i64 = tl.multiple_of(stride_lm.to(tl.int64), 4) if EVEN_E else stride_lm.to(tl.int64)

    if EVEN_E:
        logits = tl.load(
            logits_ptr + offs_m[:, None] * stride_lm_i64 + n_idx[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)
    else:
        logits = tl.load(
            logits_ptr + offs_m[:, None] * stride_lm_i64 + n_idx[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)

    scores = tl.div_rn(1.0, 1.0 + tl.exp(-logits))
    if HAS_BIAS:
        if EVEN_E:
            bias = tl.load(bias_ptr + n_idx).to(tl.float32)
        else:
            bias = tl.load(bias_ptr + n_idx, mask=n_mask, other=0.0).to(tl.float32)
        biased = scores + bias[None, :]
    else:
        biased = scores
    if not EVEN_E:
        biased = tl.where(n_mask[None, :], biased, neg_inf)

    w_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    eid_acc = tl.zeros((BLOCK_M, 8), dtype=tl.int32)
    s_acc = tl.zeros((BLOCK_M, 8), dtype=tl.float32)
    k_cols = tl.arange(0, 8)

    for k in tl.static_range(8):
        idx_k = tl.argmax(biased, axis=1)
        mask_k = n_idx[None, :] == idx_k[:, None]
        s_k = tl.sum(tl.where(mask_k, scores, 0.0), axis=1)
        w_sum += s_k
        biased = tl.where(mask_k, neg_inf, biased)
        k_eq = k_cols[None, :] == k
        eid_acc = tl.where(k_eq, idx_k[:, None].to(tl.int32), eid_acc)
        s_acc = tl.where(k_eq, s_k[:, None], s_acc)

    denom = w_sum + 1e-20
    tl.store(denom_ptr + offs_m, denom, mask=m_mask)
    out_ptrs = offs_m[:, None] * 8 + k_cols[None, :]
    out_mask = m_mask[:, None]
    tl.store(top_idx_ptr + out_ptrs, eid_acc, mask=out_mask)
    tl.store(s_topk_ptr + out_ptrs, s_acc, mask=out_mask)
    tl.store(top_w_ptr + out_ptrs, tl.div_rn(s_acc, denom[:, None]) * scale, mask=out_mask)

    flat_eids = tl.reshape(eid_acc, (BLOCK_M * 8,))
    flat_mask = tl.reshape(tl.broadcast_to(out_mask, (BLOCK_M, 8)), (BLOCK_M * 8,))
    counts = tl.histogram(tl.where(flat_mask, flat_eids, 0), BLOCK_N, mask=flat_mask)
    tl.store(hist_ptr + tile_id * BLOCK_N + offs_n, counts)


@triton.jit
def _router_logits_acc(
    x_ptr,
    w_ptr,
    offs_n,
    offs_k_base,
    stride_xm_i64,
    stride_we_i64,
    offs_m,
    m_mask,
    n_mask,
    K: tl.constexpr,
    EVEN_E: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INTERPRET_MODE: tl.constexpr,
):
    """BF16 tensor-core ``x @ W^T`` over ``K`` in ``BLOCK_K`` slices, one sequential FP32 chain per element."""
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + offs_k_base
        if EVEN_K:
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm_i64 + offs_k[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            if EVEN_E:
                w_tile = tl.load(w_ptr + offs_n[None, :] * stride_we_i64 + offs_k[:, None])
            else:
                w_tile = tl.load(
                    w_ptr + offs_n[None, :] * stride_we_i64 + offs_k[:, None],
                    mask=n_mask[None, :],
                    other=0.0,
                )
        else:
            k_mask = offs_k < K
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm_i64 + offs_k[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            if EVEN_E:
                w_tile = tl.load(
                    w_ptr + offs_n[None, :] * stride_we_i64 + offs_k[:, None],
                    mask=k_mask[:, None],
                    other=0.0,
                )
            else:
                w_tile = tl.load(
                    w_ptr + offs_n[None, :] * stride_we_i64 + offs_k[:, None],
                    mask=k_mask[:, None] & n_mask[None, :],
                    other=0.0,
                )
        if INTERPRET_MODE:
            acc = tl.dot(x_tile.to(tl.float32), w_tile.to(tl.float32), acc, out_dtype=tl.float32)
        else:
            acc = tl.dot(x_tile, w_tile, acc, out_dtype=tl.float32)
    return acc


@triton.jit
def _topk_hist_tail(
    w_sum,
    eid_acc,
    s_acc,
    denom_ptr,
    top_idx_ptr,
    top_w_ptr,
    s_topk_ptr,
    hist_ptr,
    offs_m,
    m_mask,
    tile_id,
    offs_n,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Store ``denom``, ``top_idx``, ``s_topk`` and ``top_w`` per row, and the tile's expert histogram."""
    denom = w_sum + 1e-20
    tl.store(denom_ptr + offs_m, denom, mask=m_mask)
    k_cols = tl.arange(0, 8)
    out_ptrs = offs_m[:, None] * 8 + k_cols[None, :]
    out_mask = m_mask[:, None]
    tl.store(top_idx_ptr + out_ptrs, eid_acc, mask=out_mask)
    tl.store(s_topk_ptr + out_ptrs, s_acc, mask=out_mask)
    tl.store(top_w_ptr + out_ptrs, (s_acc / denom[:, None]) * scale, mask=out_mask)

    flat_eids = tl.reshape(eid_acc, (BLOCK_M * 8,))
    flat_mask = tl.reshape(tl.broadcast_to(out_mask, (BLOCK_M, 8)), (BLOCK_M * 8,))
    counts = tl.histogram(tl.where(flat_mask, flat_eids, 0), BLOCK_N, mask=flat_mask)
    tl.store(hist_ptr + tile_id * BLOCK_N + offs_n, counts)


@triton.jit(do_not_specialize=["N", "n_tiles", "stride_xm", "stride_we"])
def _fused_router_topk_hist_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    top_idx_ptr,
    top_w_ptr,
    s_topk_ptr,
    denom_ptr,
    hist_ptr,
    N,
    stride_xm,
    stride_we,
    scale,
    n_tiles,
    E: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EVEN_E: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PERSISTENT: tl.constexpr,
    INTERPRET_MODE: tl.constexpr = False,
):
    """Scalar-load twin of ``_fused_router_topk_hist_fwd_async_kernel``, kept for ``HALO_ROUTER_FWD_OPT=0``."""
    pid_cta = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    n_idx = tl.arange(0, BLOCK_N)
    n_mask = n_idx < E
    neg_inf = -float("inf")
    stride_xm_i64 = tl.multiple_of(stride_xm, 8).to(tl.int64)
    stride_we_i64 = tl.multiple_of(stride_we, 8).to(tl.int64)
    offs_k_base = tl.arange(0, BLOCK_K).to(tl.int64)

    tile_start = pid_cta
    tile_step = num_ctas if PERSISTENT else n_tiles

    for tile_id in range(tile_start, n_tiles, tile_step):
        offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = offs_m < N
        acc = _router_logits_acc(
            x_ptr,
            w_ptr,
            offs_n,
            offs_k_base,
            stride_xm_i64,
            stride_we_i64,
            offs_m,
            m_mask,
            n_mask,
            K,
            EVEN_E,
            EVEN_K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            INTERPRET_MODE=INTERPRET_MODE,
        )

        scores = tl.sigmoid(acc)
        if HAS_BIAS:
            if EVEN_E:
                bias = tl.load(bias_ptr + offs_n).to(tl.float32)
            else:
                bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            biased = scores + bias[None, :]
        else:
            biased = scores
        if not EVEN_E:
            biased = tl.where(n_mask[None, :], biased, neg_inf)

        w_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
        eid_acc = tl.zeros((BLOCK_M, 8), dtype=tl.int32)
        s_acc = tl.zeros((BLOCK_M, 8), dtype=tl.float32)
        k_cols = tl.arange(0, 8)

        for k in tl.static_range(8):
            idx_k = tl.argmax(biased, axis=1)
            mask_k = n_idx[None, :] == idx_k[:, None]
            s_k = tl.sum(tl.where(mask_k, scores, 0.0), axis=1)
            w_sum += s_k
            biased = tl.where(mask_k, neg_inf, biased)
            k_eq = k_cols[None, :] == k
            eid_acc = tl.where(k_eq, idx_k[:, None].to(tl.int32), eid_acc)
            s_acc = tl.where(k_eq, s_k[:, None], s_acc)

        _topk_hist_tail(
            w_sum,
            eid_acc,
            s_acc,
            denom_ptr,
            top_idx_ptr,
            top_w_ptr,
            s_topk_ptr,
            hist_ptr,
            offs_m,
            m_mask,
            tile_id,
            offs_n,
            scale,
            BLOCK_M,
            BLOCK_N,
        )


@triton.jit
def _key_max_combine(key_a, score_a, key_b, score_b):
    """Largest key with its score; the key carries the tie-break, so the order of combines is free."""
    take_b = key_b > key_a
    return tl.where(take_b, key_b, key_a), tl.where(take_b, score_b, score_a)


@triton.jit(do_not_specialize=["N", "n_tiles", "stride_xm", "stride_we"])
def _fused_router_topk_hist_fwd_async_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    top_idx_ptr,
    top_w_ptr,
    s_topk_ptr,
    denom_ptr,
    hist_ptr,
    N,
    stride_xm,
    stride_we,
    scale,
    n_tiles,
    E: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EVEN_E: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PERSISTENT: tl.constexpr,
    INTERPRET_MODE: tl.constexpr = False,
):
    """Fused BF16->FP32 TC router matmul + sigmoid + bias + packed-key top-8 + renorm*scale + block histogram.

    Each expert's key holds its biased score as an order-preserving integer above its reversed column, so the
    eight max passes return the experts in ``tl.argmax`` order (largest biased score, lowest column first on a
    tie) while carrying the unbiased score, with no separate masked-sum reduce per pass.
    """
    pid_cta = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    n_idx = tl.arange(0, BLOCK_N)
    n_mask = n_idx < E
    neg_inf = -float("inf")
    column = (BLOCK_N - 1 - n_idx).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    # The int64 casts drop contiguity and alignment from the offset analysis. Restate both on the cast results, or
    # the loads fall back to scalar 16-bit loads and synchronous shared-memory copies.
    offs_k_base = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K).to(tl.int64), BLOCK_K), BLOCK_K)
    stride_xm_i64 = tl.multiple_of(stride_xm.to(tl.int64), 8)
    stride_we_i64 = tl.multiple_of(stride_we.to(tl.int64), 8)

    tile_start = pid_cta
    tile_step = num_ctas if PERSISTENT else n_tiles

    for tile_id in range(tile_start, n_tiles, tile_step):
        offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = offs_m < N
        acc = _router_logits_acc(
            x_ptr,
            w_ptr,
            offs_n,
            offs_k_base,
            stride_xm_i64,
            stride_we_i64,
            offs_m,
            m_mask,
            n_mask,
            K,
            EVEN_E,
            EVEN_K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            INTERPRET_MODE=INTERPRET_MODE,
        )

        scores = tl.sigmoid(acc)
        if HAS_BIAS:
            if EVEN_E:
                bias = tl.load(bias_ptr + n_idx).to(tl.float32)
            else:
                bias = tl.load(bias_ptr + n_idx, mask=n_mask, other=0.0).to(tl.float32)
            biased = scores + bias[None, :]
        else:
            biased = scores
        if not EVEN_E:
            biased = tl.where(n_mask[None, :], biased, neg_inf)

        bits = biased.to(tl.int32, bitcast=True)
        key = ((bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64) << 32) | column[None, :]
        w_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
        eid_acc = tl.zeros((BLOCK_M, 8), dtype=tl.int32)
        s_acc = tl.zeros((BLOCK_M, 8), dtype=tl.float32)
        k_cols = tl.arange(0, 8)

        for k in tl.static_range(8):
            top_key, s_k = tl.reduce((key, scores), 1, _key_max_combine)
            column_k = (top_key & (BLOCK_N - 1)).to(tl.int32)
            w_sum += s_k
            key = tl.where(column[None, :] == column_k[:, None], -9223372036854775808, key)
            k_eq = k_cols[None, :] == k
            eid_acc = tl.where(k_eq, BLOCK_N - 1 - column_k[:, None], eid_acc)
            s_acc = tl.where(k_eq, s_k[:, None], s_acc)

        _topk_hist_tail(
            w_sum,
            eid_acc,
            s_acc,
            denom_ptr,
            top_idx_ptr,
            top_w_ptr,
            s_topk_ptr,
            hist_ptr,
            offs_m,
            m_mask,
            tile_id,
            offs_n,
            scale,
            BLOCK_M,
            BLOCK_N,
        )


@triton.jit(do_not_specialize=["n_blocks"])
def _fused_scan_kernel(
    hist_ptr,
    offs_ptr,
    shift_ptr,
    n_blocks,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """Single-CTA prefix scan over per-tile expert histograms producing ``offs[E]`` and ``shift[n_blocks, E_PAD]``."""
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    end = tl.cumsum(totals, axis=0)
    tl.store(offs_ptr + e, end, mask=e < E)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_place_bf16_kernel(
    experts_ptr,
    weights_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_weight_ptr,
    inv_map_ptr,
    n_rows,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
):
    """High-occupancy expert-sorted placement writing ``sorted_weights`` directly in ``out_dtype``."""
    lane = tl.arange(0, ROWS * K_PAD)
    pid = tl.program_id(0).to(tl.int64)
    row = pid * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=E_PAD).to(tl.int64)
    key = tl.where(exists, expert, E_PAD)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
    s_key = packed >> LANE_BITS
    s_lane = packed - (s_key << LANE_BITS)
    s_local = s_key < E_PAD
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_rows * TOP_K)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
    w_val = tl.load(weights_ptr + s_slot, mask=s_local, other=0.0)
    tl.store(sorted_weight_ptr + s_dest, w_val.to(sorted_weight_ptr.dtype.element_ty), mask=s_local)
    dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
    tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
    row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
    tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


@triton.jit(do_not_specialize=["N"])
def _fused_router_sparse_bwd_dx_kernel(
    d_sorted_w_ptr,
    dest_ptr,
    top_idx_ptr,
    s_topk_ptr,
    denom_ptr,
    w_ptr,
    dx_ptr,
    N,
    scale,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PERSISTENT: tl.constexpr,
):
    """Fused counting-sort gather + scale/norm/sigmoid VJP + 8-sparse vectorized ``dX = d_logits @ W``."""
    pid = tl.program_id(0).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    k8 = tl.arange(0, 8)
    offs_k_base = tl.arange(0, BLOCK_K)
    row_step = num_ctas if PERSISTENT else N

    for row in range(pid, N, row_step):
        dest = tl.load(dest_ptr + row * 8 + k8).to(tl.int64)
        dw_sorted = tl.load(d_sorted_w_ptr + dest).to(tl.float32)
        s_topk = tl.load(s_topk_ptr + row * 8 + k8).to(tl.float32)
        eids = tl.load(top_idx_ptr + row * 8 + k8).to(tl.int64)
        denom = tl.load(denom_ptr + row).to(tl.float32)

        dot_ds = tl.sum(dw_sorted * s_topk, axis=0)
        inv_denom = 1.0 / denom
        d_wraw = (scale * inv_denom) * (dw_sorted - dot_ds * inv_denom)
        d_logits_8 = d_wraw * s_topk * (1.0 - s_topk)

        e0 = tl.sum(tl.where(k8 == 0, eids, 0), axis=0)
        e1 = tl.sum(tl.where(k8 == 1, eids, 0), axis=0)
        e2 = tl.sum(tl.where(k8 == 2, eids, 0), axis=0)
        e3 = tl.sum(tl.where(k8 == 3, eids, 0), axis=0)
        e4 = tl.sum(tl.where(k8 == 4, eids, 0), axis=0)
        e5 = tl.sum(tl.where(k8 == 5, eids, 0), axis=0)
        e6 = tl.sum(tl.where(k8 == 6, eids, 0), axis=0)
        e7 = tl.sum(tl.where(k8 == 7, eids, 0), axis=0)

        g0 = tl.sum(tl.where(k8 == 0, d_logits_8, 0.0), axis=0)
        g1 = tl.sum(tl.where(k8 == 1, d_logits_8, 0.0), axis=0)
        g2 = tl.sum(tl.where(k8 == 2, d_logits_8, 0.0), axis=0)
        g3 = tl.sum(tl.where(k8 == 3, d_logits_8, 0.0), axis=0)
        g4 = tl.sum(tl.where(k8 == 4, d_logits_8, 0.0), axis=0)
        g5 = tl.sum(tl.where(k8 == 5, d_logits_8, 0.0), axis=0)
        g6 = tl.sum(tl.where(k8 == 6, d_logits_8, 0.0), axis=0)
        g7 = tl.sum(tl.where(k8 == 7, d_logits_8, 0.0), axis=0)

        w_b0 = w_ptr + e0 * K
        w_b1 = w_ptr + e1 * K
        w_b2 = w_ptr + e2 * K
        w_b3 = w_ptr + e3 * K
        w_b4 = w_ptr + e4 * K
        w_b5 = w_ptr + e5 * K
        w_b6 = w_ptr + e6 * K
        w_b7 = w_ptr + e7 * K
        dx_base = dx_ptr + row * K

        for k0 in tl.static_range(0, K, BLOCK_K):
            offs_k = k0 + offs_k_base
            if k0 + BLOCK_K <= K:
                acc = g0 * tl.load(w_b0 + offs_k).to(tl.float32)
                acc += g1 * tl.load(w_b1 + offs_k).to(tl.float32)
                acc += g2 * tl.load(w_b2 + offs_k).to(tl.float32)
                acc += g3 * tl.load(w_b3 + offs_k).to(tl.float32)
                acc += g4 * tl.load(w_b4 + offs_k).to(tl.float32)
                acc += g5 * tl.load(w_b5 + offs_k).to(tl.float32)
                acc += g6 * tl.load(w_b6 + offs_k).to(tl.float32)
                acc += g7 * tl.load(w_b7 + offs_k).to(tl.float32)
                tl.store(dx_base + offs_k, acc.to(dx_ptr.dtype.element_ty))
            else:
                k_mask = offs_k < K
                acc = g0 * tl.load(w_b0 + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                acc += g1 * tl.load(w_b1 + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                acc += g2 * tl.load(w_b2 + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                acc += g3 * tl.load(w_b3 + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                acc += g4 * tl.load(w_b4 + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                acc += g5 * tl.load(w_b5 + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                acc += g6 * tl.load(w_b6 + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                acc += g7 * tl.load(w_b7 + offs_k, mask=k_mask, other=0.0).to(tl.float32)
                tl.store(dx_base + offs_k, acc.to(dx_ptr.dtype.element_ty), mask=k_mask)


@triton.jit(do_not_specialize=["N"])
def _fused_router_sparse_dlogits_kernel(
    d_sorted_w_ptr,
    dest_ptr,
    top_idx_ptr,
    s_topk_ptr,
    denom_ptr,
    d_logits_ptr,
    N,
    E,
    scale,
):
    """Scatter 8-sparse ``d_logits[N, E]`` for the trainable-router-weight backward path."""
    row = tl.program_id(0).to(tl.int64)
    if row >= N:
        return
    k8 = tl.arange(0, 8).to(tl.int64)
    dest = tl.load(dest_ptr + row * 8 + k8).to(tl.int64)
    dw_sorted = tl.load(d_sorted_w_ptr + dest).to(tl.float32)
    s_topk = tl.load(s_topk_ptr + row * 8 + k8).to(tl.float32)
    eids = tl.load(top_idx_ptr + row * 8 + k8).to(tl.int64)
    denom = tl.load(denom_ptr + row).to(tl.float32)

    dot_ds = tl.sum(dw_sorted * s_topk, axis=0)
    inv_denom = 1.0 / denom
    d_wraw = (scale * inv_denom) * (dw_sorted - dot_ds * inv_denom)
    d_logits_8 = d_wraw * s_topk * (1.0 - s_topk)
    tl.store(d_logits_ptr + row * E + eids, d_logits_8)


def _router_fwd_tile(n_rows: int, async_copies: bool) -> tuple[int, int, int]:
    """``BLOCK_M``, warps and stages of the fused-logits forward at ``n_rows``, the best of the SM120 sweeps.

    ``BLOCK_M`` also sizes the histogram tiles of the scan and place kernels, so both kernels take the same rows
    and warp count. From 2048 rows up the async-copy kernel buffers one stage more than the scalar-load kernel.
    """
    if n_rows <= 1024:
        return 16, 8, 2
    if n_rows < 4096:
        return 32, 4, 4 if async_copies else 3
    return 64, 8, 4 if async_copies else 3


def _launch_router_fwd_topk_hist(
    kernel,
    x_c,
    w_c,
    bias_arg,
    has_bias: bool,
    top_idx,
    top_w,
    s_topk,
    denom,
    hist,
    scale: float,
    interpret: bool,
    tile: tuple[int, int, int],
):
    """Run ``kernel`` on ``x_c @ w_c.T``: it writes each row's top-8 and the per-tile expert histogram."""
    n_rows, k_dim = x_c.shape
    e_dim = w_c.shape[0]
    e_pad = max(16, triton.next_power_of_2(e_dim))
    block_m, num_warps, num_stages = tile
    n_tiles = triton.cdiv(n_rows, block_m)
    kernel[(n_tiles,)](
        x_c,
        w_c,
        bias_arg,
        top_idx,
        top_w,
        s_topk,
        denom,
        hist,
        n_rows,
        x_c.stride(0),
        w_c.stride(0),
        float(scale),
        n_tiles,
        E=e_dim,
        K=k_dim,
        HAS_BIAS=has_bias,
        EVEN_E=(e_dim == e_pad),
        EVEN_K=(k_dim % 64 == 0),
        BLOCK_M=block_m,
        BLOCK_N=e_pad,
        BLOCK_K=64,
        PERSISTENT=False,
        INTERPRET_MODE=interpret,
        num_warps=num_warps,
        num_stages=num_stages,
    )


class _FusedSm120RouterSortFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        scale: float,
        out_dtype: torch.dtype,
        exact_logits: bool | None = None,
    ):
        x_c = x if (x.stride(-1) == 1 and (x.stride(0) % 8) == 0) else x.contiguous()
        w_c = weight.contiguous()
        n_rows, k_dim = x_c.shape
        e_dim = w_c.shape[0]
        e_pad = max(16, triton.next_power_of_2(e_dim))
        device = x_c.device
        interpret = (not x_c.is_cuda) or (os.environ.get("TRITON_INTERPRET") == "1")
        use_exact_logits = (n_rows < sm120_fused_router_min_tokens()) if exact_logits is None else exact_logits

        async_copies = router_fwd_opt_enabled()
        tile = _router_fwd_tile(n_rows, async_copies)
        bm = tile[0]
        n_tiles = triton.cdiv(n_rows, bm)
        n_valid = n_rows * 8

        top_idx = torch.empty((n_rows, 8), dtype=torch.int32, device=device)
        top_w = torch.empty((n_rows, 8), dtype=torch.float32, device=device)
        s_topk = torch.empty((n_rows, 8), dtype=torch.float32, device=device)
        denom = torch.empty((n_rows,), dtype=torch.float32, device=device)
        hist = torch.empty((n_tiles, e_pad), dtype=torch.int32, device=device)
        shift = torch.empty_like(hist)
        offs = torch.empty((e_dim,), dtype=torch.int32, device=device)
        dest = torch.empty((n_valid,), dtype=torch.int32, device=device)
        sorted_token_idx = torch.empty((n_valid,), dtype=torch.long, device=device)
        sorted_weights = torch.empty((n_valid,), dtype=out_dtype, device=device)
        inv_map = torch.empty((n_rows, 8), dtype=torch.long, device=device)

        bias_arg = bias.contiguous() if bias is not None else x_c
        if use_exact_logits:
            w_f = _get_cached_fp32_weight(w_c) if not weight.requires_grad else w_c.float()
            with torch.amp.autocast(device.type, enabled=False):
                logits = F.linear(x_c.float(), w_f)
            _fused_router_logits_topk_hist_fwd_kernel[(n_tiles,)](
                logits,
                bias_arg,
                top_idx,
                top_w,
                s_topk,
                denom,
                hist,
                n_rows,
                logits.stride(0),
                float(scale),
                E=e_dim,
                HAS_BIAS=(bias is not None),
                EVEN_E=(e_dim == e_pad),
                BLOCK_M=bm,
                BLOCK_N=e_pad,
                num_warps=8,
                num_stages=2,
            )
            del logits
        else:
            fwd_kernel = (
                _fused_router_topk_hist_fwd_async_kernel if async_copies else _fused_router_topk_hist_fwd_kernel
            )
            _launch_router_fwd_topk_hist(
                fwd_kernel,
                x_c,
                w_c,
                bias_arg,
                bias is not None,
                top_idx,
                top_w,
                s_topk,
                denom,
                hist,
                scale,
                interpret,
                tile,
            )

        _fused_scan_kernel[(1,)](
            hist,
            offs,
            shift,
            n_tiles,
            E=e_dim,
            E_PAD=e_pad,
            CHUNK=max(1, min(32, 4096 // e_pad)),
        )

        lane_bits = (bm * 8 - 1).bit_length()
        _fused_place_bf16_kernel[(n_tiles,)](
            top_idx,
            top_w,
            shift,
            dest,
            sorted_token_idx,
            sorted_weights,
            inv_map,
            n_rows,
            TOP_K=8,
            K_PAD=8,
            ROWS=bm,
            E_PAD=e_pad,
            LANE_BITS=lane_bits,
            num_warps=4,
        )

        save_x = x_c if weight.requires_grad else torch.empty(0, device=device, dtype=x_c.dtype)
        ctx.save_for_backward(dest, top_idx, s_topk, denom, w_c, save_x)
        ctx.meta = (n_rows, e_dim, k_dim, float(scale), x_c.dtype, weight.dtype)
        ctx.mark_non_differentiable(top_idx, sorted_token_idx, offs, inv_map)
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, offs, inv_map, top_idx

    @staticmethod
    def backward(ctx, _st_grad, d_sorted_w, _offs_grad, _inv_grad, _top_idx_grad):
        if d_sorted_w is None:
            return None, None, None, None, None, None
        dest, top_idx, s_topk, denom, w_c, x_saved = ctx.saved_tensors
        n_rows, e_dim, k_dim, scale, x_dtype, w_dtype = ctx.meta
        d_sw = d_sorted_w.contiguous()

        dx = None
        dw = None
        if ctx.needs_input_grad[1]:
            d_logits = torch.zeros((n_rows, e_dim), dtype=torch.float32, device=d_sw.device)
            _fused_router_sparse_dlogits_kernel[(n_rows,)](
                d_sw, dest, top_idx, s_topk, denom, d_logits, n_rows, e_dim, scale
            )
            if ctx.needs_input_grad[0]:
                dx = torch.matmul(d_logits.to(w_c.dtype), w_c).to(x_dtype)
            dw = torch.matmul(d_logits.t(), x_saved.float()).to(w_dtype)
        elif ctx.needs_input_grad[0]:
            dx = torch.empty((n_rows, k_dim), dtype=x_dtype, device=d_sw.device)
            bwd_bk = min(512, max(64, triton.next_power_of_2(k_dim)))
            bwd_nw = 4 if bwd_bk >= 512 else 1
            _fused_router_sparse_bwd_dx_kernel[(n_rows,)](
                d_sw,
                dest,
                top_idx,
                s_topk,
                denom,
                w_c,
                dx,
                n_rows,
                scale,
                K=k_dim,
                BLOCK_K=bwd_bk,
                PERSISTENT=False,
                num_warps=bwd_nw,
                num_stages=2,
            )
        return dx, dw, None, None, None, None


def fused_sm120_router_sort(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    exact_logits: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused SM120 sigmoid top-8 router + expert counting sort -> ``(sorted_token_idx, sorted_weights, offs, inv_map, top_idx)``."""
    return _FusedSm120RouterSortFn.apply(x, weight, bias, float(scale), out_dtype, exact_logits)


__all__ = [
    "can_use_sm120_fused_router_sort",
    "fused_sm120_router_sort",
    "sm120_fused_router_min_tokens",
]
