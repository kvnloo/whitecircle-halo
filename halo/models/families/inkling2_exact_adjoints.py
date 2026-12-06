"""Exact zero-save and output-reused Triton adjoints for Inkling-2 convolutions and norms (Theorem 2).

Covers frozen ``ShortConvolution`` (tap-0 residual absorption, zero saved ``x``), output-reused ``ScaledL2Clip`` /
``LogScaledL2Clip`` / ``UnweightedRMSNorm``, and rank-compact ``DynamicShortConvolution``."""

from __future__ import annotations

import math
import weakref

import torch
import triton
import triton.language as tl

from halo.env import inkling_short_conv_v2_min_tokens
from halo.kernels.inkling2_qkv_post_fuse import _exact_tree_sum_last_dim, _scaled_stride
from halo.models.activation_compression import register_static_tensor

_L2_CLIP_EPS = 1e-6

# Lowercase mutable cache: id(conv1d_weight) -> (key, w_nomask, w_raw) where both are [K, H] static tensors.
_short_conv_weight_cache: dict[int, tuple[tuple, torch.Tensor, torch.Tensor]] = {}


def _get_frozen_short_conv_weights(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache ``w_nomask`` (tap-0 residual absorbed) and ``w_raw`` (for masked convs), both ``[K, H]``."""
    tid = id(weight)
    acc_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    key = (weight.data_ptr(), weight._version, weight.shape, acc_dtype, weight.device)
    cached = _short_conv_weight_cache.get(tid)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]

    w_hk = weight.detach().squeeze(1).to(acc_dtype)  # [H, K]
    # Upstream lag 0 uses w[:, K-1], lag d uses w[:, K-1-d]; keep unscaled so forward divides once by sqrt(K+1).
    w_raw = w_hk.flip(-1).t().contiguous()  # [K, H]
    w_nomask = w_raw.clone()
    w_nomask[0].add_(1.0)
    w_nomask = w_nomask.contiguous()
    register_static_tensor(w_raw)
    register_static_tensor(w_nomask)
    _short_conv_weight_cache[tid] = (key, w_nomask, w_raw)
    weakref.finalize(weight, _short_conv_weight_cache.pop, tid, None)
    return w_nomask, w_raw


# ---------------------------------------------------------------------------
# Theorem 2A: Zero-Save Frozen Linear ShortConvolution (1-kernel fwd & bwd)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "H_u",
        "stride_xb_u",
        "stride_xs_u",
        "stride_rb_u",
        "stride_rs_u",
        "stride_ob_u",
        "stride_os_u",
    ]
)
def _frozen_short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    seq_ptr,
    cm_ptr,
    res_ptr,
    out_ptr,
    B,
    S,
    H_u,
    stride_xb_u,
    stride_xs_u,
    stride_rb_u,
    stride_rs_u,
    stride_ob_u,
    stride_os_u,
    stride_seq_b,
    stride_cm_b,
    denom,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    ROUND_CONV_TO_X: tl.constexpr,
    ACC_FP64: tl.constexpr,
    VEC8: tl.constexpr = False,
    H_DIVISIBLE: tl.constexpr = False,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    b = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)
    h_tile = tl.program_id(2)

    H = _scaled_stride(H_u, VEC8)
    stride_xb = _scaled_stride(stride_xb_u, VEC8)
    stride_xs = _scaled_stride(stride_xs_u, VEC8)
    stride_rb = _scaled_stride(stride_rb_u, VEC8)
    stride_rs = _scaled_stride(stride_rs_u, VEC8)
    stride_ob = _scaled_stride(stride_ob_u, VEC8)
    stride_os = _scaled_stride(stride_os_u, VEC8)

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    s_mask = s_offs < S
    h_mask = (h_offs >= 0) if H_DIVISIBLE else (h_offs.to(tl.int64) < H)

    if HAS_SEQ_IDX:
        seq_cur = tl.load(seq_ptr + b * stride_seq_b + s_offs, mask=s_mask, other=-1)
    if HAS_CONV_MASK:
        m_cur = tl.load(cm_ptr + b * stride_cm_b + s_offs, mask=s_mask, other=0) != 0

    acc = tl.zeros((BLOCK_S, BLOCK_H), dtype=acc_ty)
    x_base = x_ptr + b * stride_xb
    # Sum oldest-to-newest (lag = K-1..0) matching causal_conv1d_fn tap order, then divide once by sqrt(K+1).
    for j in tl.static_range(K):
        lag = K - 1 - j
        s_src = s_offs - lag
        valid = s_mask & (s_src >= 0)
        if HAS_SEQ_IDX and lag > 0:
            seq_src = tl.load(seq_ptr + b * stride_seq_b + s_src, mask=valid, other=-2)
            valid = valid & (seq_src == seq_cur)
        if HAS_CONV_MASK and lag > 0:
            m_src = tl.load(cm_ptr + b * stride_cm_b + s_src, mask=valid, other=0) != 0
            valid = valid & m_src
        x_lag = tl.load(
            x_base + s_src[:, None] * stride_xs + h_offs[None, :],
            mask=valid[:, None] & h_mask[None, :],
            other=0.0,
        ).to(acc_ty)
        w_lag = tl.load(w_ptr + lag * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)
        if HAS_CONV_MASK and lag == 0:
            w0 = tl.where(m_cur[:, None], w_lag[None, :] + 1.0, 1.0)
            acc += w0 * x_lag
        else:
            acc += w_lag[None, :] * x_lag

    out_val = acc / denom if ACC_FP64 else tl.div_rn(acc, denom)
    if ROUND_CONV_TO_X:
        out_val = out_val.to(x_ptr.dtype.element_ty).to(acc_ty)
    if HAS_RESIDUAL:
        res_base = res_ptr + b * stride_rb
        res_val = tl.load(
            res_base + s_offs[:, None] * stride_rs + h_offs[None, :],
            mask=s_mask[:, None] & h_mask[None, :],
            other=0.0,
        ).to(acc_ty)
        out_val = res_val + out_val
    out_base = out_ptr + b * stride_ob
    tl.store(
        out_base + s_offs[:, None] * stride_os + h_offs[None, :],
        out_val.to(out_ptr.dtype.element_ty),
        mask=s_mask[:, None] & h_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "H_u",
        "stride_dyb_u",
        "stride_dys_u",
        "stride_dxb_u",
        "stride_dxs_u",
        "stride_dresb_u",
        "stride_dress_u",
    ]
)
def _frozen_short_conv_bwd_kernel(
    dy_ptr,
    w_ptr,
    seq_ptr,
    cm_ptr,
    dx_ptr,
    dres_ptr,
    B,
    S,
    H_u,
    stride_dyb_u,
    stride_dys_u,
    stride_dxb_u,
    stride_dxs_u,
    stride_dresb_u,
    stride_dress_u,
    stride_seq_b,
    stride_cm_b,
    denom,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    HAS_DRES: tl.constexpr,
    ROUND_DY_TO_X: tl.constexpr,
    ACC_FP64: tl.constexpr,
    VEC8: tl.constexpr = False,
    H_DIVISIBLE: tl.constexpr = False,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    b = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)
    h_tile = tl.program_id(2)

    H = _scaled_stride(H_u, VEC8)
    stride_dyb = _scaled_stride(stride_dyb_u, VEC8)
    stride_dys = _scaled_stride(stride_dys_u, VEC8)
    stride_dxb = _scaled_stride(stride_dxb_u, VEC8)
    stride_dxs = _scaled_stride(stride_dxs_u, VEC8)
    stride_dresb = _scaled_stride(stride_dresb_u, VEC8)
    stride_dress = _scaled_stride(stride_dress_u, VEC8)

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    s_mask = s_offs < S
    h_mask = (h_offs >= 0) if H_DIVISIBLE else (h_offs.to(tl.int64) < H)

    if HAS_SEQ_IDX:
        seq_cur = tl.load(seq_ptr + b * stride_seq_b + s_offs, mask=s_mask, other=-1)
    if HAS_CONV_MASK:
        m_cur = tl.load(cm_ptr + b * stride_cm_b + s_offs, mask=s_mask, other=0) != 0

    acc = tl.zeros((BLOCK_S, BLOCK_H), dtype=acc_ty)
    dy_base = dy_ptr + b * stride_dyb
    for lag in tl.static_range(K):
        s_src = s_offs + lag
        valid = s_mask & (s_src < S)
        if HAS_SEQ_IDX and lag > 0:
            seq_src = tl.load(seq_ptr + b * stride_seq_b + s_src, mask=valid, other=-2)
            valid = valid & (seq_src == seq_cur)
        if HAS_CONV_MASK and lag > 0:
            valid = valid & m_cur
        dy_lag = tl.load(
            dy_base + s_src[:, None] * stride_dys + h_offs[None, :],
            mask=valid[:, None] & h_mask[None, :],
            other=0.0,
        ).to(acc_ty)
        if HAS_DRES and lag == 0:
            tl.store(
                dres_ptr + b * stride_dresb + s_offs[:, None] * stride_dress + h_offs[None, :],
                dy_lag.to(dres_ptr.dtype.element_ty),
                mask=s_mask[:, None] & h_mask[None, :],
            )
        if ROUND_DY_TO_X:
            dy_lag = dy_lag.to(dx_ptr.dtype.element_ty).to(acc_ty)
        w_lag = tl.load(w_ptr + lag * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)
        if HAS_CONV_MASK and lag == 0:
            w0 = tl.where(m_cur[:, None], w_lag[None, :] + 1.0, 1.0)
            acc += w0 * dy_lag
        else:
            acc += w_lag[None, :] * dy_lag

    dx_val = acc / denom if ACC_FP64 else tl.div_rn(acc, denom)
    dx_base = dx_ptr + b * stride_dxb
    tl.store(
        dx_base + s_offs[:, None] * stride_dxs + h_offs[None, :],
        dx_val.to(dx_ptr.dtype.element_ty),
        mask=s_mask[:, None] & h_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "H_u",
        "stride_xb_u",
        "stride_xs_u",
        "stride_rb_u",
        "stride_rs_u",
        "stride_ob_u",
        "stride_os_u",
        "stride_seq_b",
        "stride_cm_b",
    ]
)
def _frozen_short_conv_fwd_v2_kernel(
    x_ptr,
    w_ptr,
    seq_ptr,
    cm_ptr,
    res_ptr,
    out_ptr,
    B,
    S,
    H_u,
    stride_xb_u,
    stride_xs_u,
    stride_rb_u,
    stride_rs_u,
    stride_ob_u,
    stride_os_u,
    stride_seq_b,
    stride_cm_b,
    denom,
    CHUNK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    ROUND_CONV_TO_X: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
    H_DIVISIBLE: tl.constexpr = False,
):
    """128-bit sliding-window frozen ``ShortConv(K=4)`` forward (register-carried S-loop, zero spills)."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    b = tl.program_id(0).to(tl.int64)
    s_chunk = tl.program_id(1).to(tl.int64)
    h_tile = tl.program_id(2)

    H = _scaled_stride(H_u, VEC8)
    stride_xb = _scaled_stride(stride_xb_u, VEC8)
    stride_xs = _scaled_stride(stride_xs_u, VEC8)
    stride_rb = _scaled_stride(stride_rb_u, VEC8)
    stride_rs = _scaled_stride(stride_rs_u, VEC8)
    stride_ob = _scaled_stride(stride_ob_u, VEC8)
    stride_os = _scaled_stride(stride_os_u, VEC8)

    h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    if H_DIVISIBLE:
        w0 = tl.load(w_ptr + 0 * H + h_offs).to(acc_ty)
        w1 = tl.load(w_ptr + 1 * H + h_offs).to(acc_ty)
        w2 = tl.load(w_ptr + 2 * H + h_offs).to(acc_ty)
        w3 = tl.load(w_ptr + 3 * H + h_offs).to(acc_ty)
    else:
        h_mask = h_offs.to(tl.int64) < H
        w0 = tl.load(w_ptr + 0 * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)
        w1 = tl.load(w_ptr + 1 * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)
        w2 = tl.load(w_ptr + 2 * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)
        w3 = tl.load(w_ptr + 3 * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)

    s0 = s_chunk * CHUNK_S
    x_base = x_ptr + b * stride_xb + h_offs
    res_base = res_ptr + b * stride_rb + h_offs
    out_base = out_ptr + b * stride_ob + h_offs
    seq_base = seq_ptr + b * stride_seq_b
    cm_base = cm_ptr + b * stride_cm_b

    x_ty = x_ptr.dtype.element_ty
    if H_DIVISIBLE:
        h_true = h_offs >= 0
        x_m3 = tl.load(x_base + (s0 - 3) * stride_xs, mask=h_true & (s0 >= 3), other=0.0).to(x_ty)
        x_m2 = tl.load(x_base + (s0 - 2) * stride_xs, mask=h_true & (s0 >= 2), other=0.0).to(x_ty)
        x_m1 = tl.load(x_base + (s0 - 1) * stride_xs, mask=h_true & (s0 >= 1), other=0.0).to(x_ty)
    else:
        h_mask = h_offs.to(tl.int64) < H
        x_m3 = tl.load(x_base + (s0 - 3) * stride_xs, mask=h_mask & (s0 >= 3), other=0.0).to(x_ty)
        x_m2 = tl.load(x_base + (s0 - 2) * stride_xs, mask=h_mask & (s0 >= 2), other=0.0).to(x_ty)
        x_m1 = tl.load(x_base + (s0 - 1) * stride_xs, mask=h_mask & (s0 >= 1), other=0.0).to(x_ty)

    if HAS_SEQ_IDX:
        seq_m3 = tl.load(seq_base + (s0 - 3), mask=(s0 >= 3), other=-2)
        seq_m2 = tl.load(seq_base + (s0 - 2), mask=(s0 >= 2), other=-2)
        seq_m1 = tl.load(seq_base + (s0 - 1), mask=(s0 >= 1), other=-2)
    else:
        seq_m3 = tl.zeros((), dtype=tl.int32)
        seq_m2 = tl.zeros((), dtype=tl.int32)
        seq_m1 = tl.zeros((), dtype=tl.int32)

    if HAS_CONV_MASK:
        m_m3 = tl.load(cm_base + (s0 - 3), mask=(s0 >= 3), other=0) != 0
        m_m2 = tl.load(cm_base + (s0 - 2), mask=(s0 >= 2), other=0) != 0
        m_m1 = tl.load(cm_base + (s0 - 1), mask=(s0 >= 1), other=0) != 0
    else:
        m_m3 = True
        m_m2 = True
        m_m1 = True

    s_end = tl.minimum(S - s0, CHUNK_S)
    for t in range(0, s_end):
        s_cur = s0 + t
        if H_DIVISIBLE:
            x_cur = tl.load(x_base + s_cur * stride_xs).to(x_ty)
        else:
            h_mask = h_offs.to(tl.int64) < H
            x_cur = tl.load(x_base + s_cur * stride_xs, mask=h_mask, other=0.0).to(x_ty)
        if HAS_SEQ_IDX:
            seq_cur = tl.load(seq_base + s_cur)
            v3 = (s_cur >= 3) & (seq_m3 == seq_cur)
            v2 = (s_cur >= 2) & (seq_m2 == seq_cur)
            v1 = (s_cur >= 1) & (seq_m1 == seq_cur)
        else:
            seq_cur = tl.zeros((), dtype=tl.int32)
            v3 = s_cur >= 3
            v2 = s_cur >= 2
            v1 = s_cur >= 1

        if HAS_CONV_MASK:
            m_cur = tl.load(cm_base + s_cur) != 0
            v3 = v3 & m_m3
            v2 = v2 & m_m2
            v1 = v1 & m_m1
        else:
            m_cur = True

        acc = tl.where(v3, w3 * x_m3.to(acc_ty), 0.0)
        acc += tl.where(v2, w2 * x_m2.to(acc_ty), 0.0)
        acc += tl.where(v1, w1 * x_m1.to(acc_ty), 0.0)
        if HAS_CONV_MASK:
            w0_eff = tl.where(m_cur, w0 + 1.0, 1.0)
            acc += w0_eff * x_cur.to(acc_ty)
        else:
            acc += w0 * x_cur.to(acc_ty)

        out_val = acc / denom if ACC_FP64 else tl.div_rn(acc, denom)
        if ROUND_CONV_TO_X:
            out_val = out_val.to(x_ty).to(acc_ty)
        if HAS_RESIDUAL:
            if H_DIVISIBLE:
                res_val = tl.load(res_base + s_cur * stride_rs).to(acc_ty)
            else:
                h_mask = h_offs.to(tl.int64) < H
                res_val = tl.load(res_base + s_cur * stride_rs, mask=h_mask, other=0.0).to(acc_ty)
            out_val = res_val + out_val
        if H_DIVISIBLE:
            tl.store(out_base + s_cur * stride_os, out_val.to(out_ptr.dtype.element_ty))
        else:
            h_mask = h_offs.to(tl.int64) < H
            tl.store(out_base + s_cur * stride_os, out_val.to(out_ptr.dtype.element_ty), mask=h_mask)

        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x_cur
        if HAS_SEQ_IDX:
            seq_m3 = seq_m2
            seq_m2 = seq_m1
            seq_m1 = seq_cur
        if HAS_CONV_MASK:
            m_m3 = m_m2
            m_m2 = m_m1
            m_m1 = m_cur


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "H_u",
        "stride_dyb_u",
        "stride_dys_u",
        "stride_dxb_u",
        "stride_dxs_u",
        "stride_dresb_u",
        "stride_dress_u",
        "stride_seq_b",
        "stride_cm_b",
    ]
)
def _frozen_short_conv_bwd_v2_kernel(
    dy_ptr,
    w_ptr,
    seq_ptr,
    cm_ptr,
    dx_ptr,
    dres_ptr,
    B,
    S,
    H_u,
    stride_dyb_u,
    stride_dys_u,
    stride_dxb_u,
    stride_dxs_u,
    stride_dresb_u,
    stride_dress_u,
    stride_seq_b,
    stride_cm_b,
    denom,
    CHUNK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    HAS_DRES: tl.constexpr,
    ROUND_DY_TO_X: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
    H_DIVISIBLE: tl.constexpr = False,
):
    """128-bit sliding-window frozen ``ShortConv(K=4)`` anti-causal backward (load-cast window, high occupancy)."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    b = tl.program_id(0).to(tl.int64)
    s_chunk = tl.program_id(1).to(tl.int64)
    h_tile = tl.program_id(2)

    H = _scaled_stride(H_u, VEC8)
    stride_dyb = _scaled_stride(stride_dyb_u, VEC8)
    stride_dys = _scaled_stride(stride_dys_u, VEC8)
    stride_dxb = _scaled_stride(stride_dxb_u, VEC8)
    stride_dxs = _scaled_stride(stride_dxs_u, VEC8)
    stride_dresb = _scaled_stride(stride_dresb_u, VEC8)
    stride_dress = _scaled_stride(stride_dress_u, VEC8)

    h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    if H_DIVISIBLE:
        w0 = tl.load(w_ptr + 0 * H + h_offs).to(acc_ty)
        w1 = tl.load(w_ptr + 1 * H + h_offs).to(acc_ty)
        w2 = tl.load(w_ptr + 2 * H + h_offs).to(acc_ty)
        w3 = tl.load(w_ptr + 3 * H + h_offs).to(acc_ty)
    else:
        h_mask = h_offs.to(tl.int64) < H
        w0 = tl.load(w_ptr + 0 * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)
        w1 = tl.load(w_ptr + 1 * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)
        w2 = tl.load(w_ptr + 2 * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)
        w3 = tl.load(w_ptr + 3 * H + h_offs, mask=h_mask, other=0.0).to(acc_ty)

    s0 = s_chunk * CHUNK_S
    dy_base = dy_ptr + b * stride_dyb + h_offs
    dx_base = dx_ptr + b * stride_dxb + h_offs
    dres_base = dres_ptr + b * stride_dresb + h_offs
    seq_base = seq_ptr + b * stride_seq_b
    cm_base = cm_ptr + b * stride_cm_b

    # When ROUND_DY_TO_X and not HAS_DRES, quantize dy into dx_ty once at load time (halves window regs, 0-ULP exact!).
    win_ty = dx_ptr.dtype.element_ty if (ROUND_DY_TO_X and not HAS_DRES) else dy_ptr.dtype.element_ty
    if H_DIVISIBLE:
        h_true = h_offs >= 0
        dy_0 = tl.load(dy_base + s0 * stride_dys, mask=h_true & (s0 < S), other=0.0).to(win_ty)
        dy_1 = tl.load(dy_base + (s0 + 1) * stride_dys, mask=h_true & (s0 + 1 < S), other=0.0).to(win_ty)
        dy_2 = tl.load(dy_base + (s0 + 2) * stride_dys, mask=h_true & (s0 + 2 < S), other=0.0).to(win_ty)
    else:
        h_mask = h_offs.to(tl.int64) < H
        dy_0 = tl.load(dy_base + s0 * stride_dys, mask=h_mask & (s0 < S), other=0.0).to(win_ty)
        dy_1 = tl.load(dy_base + (s0 + 1) * stride_dys, mask=h_mask & (s0 + 1 < S), other=0.0).to(win_ty)
        dy_2 = tl.load(dy_base + (s0 + 2) * stride_dys, mask=h_mask & (s0 + 2 < S), other=0.0).to(win_ty)

    if HAS_SEQ_IDX:
        seq_0 = tl.load(seq_base + s0, mask=(s0 < S), other=-2)
        seq_1 = tl.load(seq_base + (s0 + 1), mask=(s0 + 1 < S), other=-2)
        seq_2 = tl.load(seq_base + (s0 + 2), mask=(s0 + 2 < S), other=-2)
    else:
        seq_0 = tl.zeros((), dtype=tl.int32)
        seq_1 = tl.zeros((), dtype=tl.int32)
        seq_2 = tl.zeros((), dtype=tl.int32)

    s_end = tl.minimum(S - s0, CHUNK_S)
    for t in range(0, s_end):
        s_cur = s0 + t
        s_p3 = s_cur + 3
        if H_DIVISIBLE:
            dy_3 = tl.load(dy_base + s_p3 * stride_dys, mask=(h_offs >= 0) & (s_p3 < S), other=0.0).to(win_ty)
        else:
            h_mask = h_offs.to(tl.int64) < H
            dy_3 = tl.load(dy_base + s_p3 * stride_dys, mask=h_mask & (s_p3 < S), other=0.0).to(win_ty)
        seq_3 = tl.load(seq_base + s_p3, mask=(s_p3 < S), other=-2) if HAS_SEQ_IDX else tl.zeros((), dtype=tl.int32)

        if HAS_DRES:
            if H_DIVISIBLE:
                tl.store(dres_base + s_cur * stride_dress, dy_0.to(dres_ptr.dtype.element_ty))
            else:
                h_mask = h_offs.to(tl.int64) < H
                tl.store(dres_base + s_cur * stride_dress, dy_0.to(dres_ptr.dtype.element_ty), mask=h_mask)

        if ROUND_DY_TO_X and HAS_DRES:
            dx_ty = dx_ptr.dtype.element_ty
            d0 = dy_0.to(dx_ty).to(acc_ty)
            d1 = dy_1.to(dx_ty).to(acc_ty)
            d2 = dy_2.to(dx_ty).to(acc_ty)
            d3 = dy_3.to(dx_ty).to(acc_ty)
        else:
            d0 = dy_0.to(acc_ty)
            d1 = dy_1.to(acc_ty)
            d2 = dy_2.to(acc_ty)
            d3 = dy_3.to(acc_ty)

        if HAS_CONV_MASK:
            m_cur = tl.load(cm_base + s_cur) != 0
            w0_eff = tl.where(m_cur, w0 + 1.0, 1.0)
            cm_ok = m_cur
        else:
            w0_eff = w0
            cm_ok = True

        v1 = (s_cur + 1 < S) & cm_ok
        v2 = (s_cur + 2 < S) & cm_ok
        v3 = (s_p3 < S) & cm_ok
        if HAS_SEQ_IDX:
            v1 = v1 & (seq_1 == seq_0)
            v2 = v2 & (seq_2 == seq_0)
            v3 = v3 & (seq_3 == seq_0)

        acc = w0_eff * d0
        acc += tl.where(v1, w1 * d1, 0.0)
        acc += tl.where(v2, w2 * d2, 0.0)
        acc += tl.where(v3, w3 * d3, 0.0)

        dx_val = acc / denom if ACC_FP64 else tl.div_rn(acc, denom)
        if H_DIVISIBLE:
            tl.store(dx_base + s_cur * stride_dxs, dx_val.to(dx_ptr.dtype.element_ty))
        else:
            h_mask = h_offs.to(tl.int64) < H
            tl.store(dx_base + s_cur * stride_dxs, dx_val.to(dx_ptr.dtype.element_ty), mask=h_mask)

        dy_0 = dy_1
        dy_1 = dy_2
        dy_2 = dy_3
        if HAS_SEQ_IDX:
            seq_0 = seq_1
            seq_1 = seq_2
            seq_2 = seq_3


def _use_short_conv_v2(k_size: int, b_size: int, s_len: int, h_dim: int) -> bool:
    """The sliding-window short-convolution kernel runs from ``HALO_INKLING_SHORT_CONV_V2_MIN_TOKENS`` tokens on;
    fewer tokens take the tiled one."""
    return k_size == 4 and (b_size * s_len) >= inkling_short_conv_v2_min_tokens() and s_len > 0 and h_dim > 0


def _short_conv_v2_launch_cfg(b_size: int, s_len: int, h_dim: int) -> tuple[int, int, int]:
    """Choose ``(chunk_s, block_h, num_warps)`` for zero-spill high-occupancy SM120 sliding-window ShortConv."""
    n_tok = b_size * s_len
    if n_tok <= 1024:
        chunk_s = 8
        block_h = 128 if h_dim <= 1024 else 256
    else:
        chunk_s = 16
        block_h = 256 if h_dim >= 256 else max(16, triton.next_power_of_2(h_dim))
    if h_dim < block_h:
        block_h = max(16, triton.next_power_of_2(h_dim))
    num_warps = 2 if block_h >= 256 else 1
    return chunk_s, block_h, num_warps


class _ZeroSaveFrozenShortConvFn(torch.autograd.Function):
    """Exact 0-byte-input-save forward and anti-causal VJP for frozen ``ShortConvolution`` with optional residual."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_use: torch.Tensor,
        seq_idx: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        residual: torch.Tensor | None,
        k_size: int,
        denom: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        b_size, s_len, h_dim = x_c.shape
        out = torch.empty((b_size, s_len, h_dim), device=x_c.device, dtype=out_dtype)

        has_seq = seq_idx is not None
        seq_c = seq_idx.contiguous() if has_seq else x_c
        has_cm = conv_mask is not None
        cm_c = conv_mask.contiguous() if has_cm else x_c
        has_res = residual is not None
        res_c = (residual if residual.stride(-1) == 1 else residual.contiguous()) if has_res else x_c

        block_s = 16
        block_h = 128 if h_dim >= 128 else max(16, triton.next_power_of_2(max(h_dim, 1)))
        acc_fp64 = x_c.dtype == torch.float64 or (has_res and res_c.dtype == torch.float64)
        # Preserve intermediate conv output rounding when fusing residual or widening dtype (exact bit parity).
        round_conv_to_x = (has_res or out_dtype != x_c.dtype) and x_c.dtype not in (torch.float32, torch.float64)

        vec8 = (
            h_dim % 8 == 0
            and x_c.data_ptr() % 16 == 0
            and x_c.stride(0) % 8 == 0
            and x_c.stride(1) % 8 == 0
            and out.data_ptr() % 16 == 0
            and out.stride(0) % 8 == 0
            and out.stride(1) % 8 == 0
            and (not has_res or (res_c.data_ptr() % 16 == 0 and res_c.stride(0) % 8 == 0 and res_c.stride(1) % 8 == 0))
        )
        if _use_short_conv_v2(k_size, b_size, s_len, h_dim):
            chunk_s, block_h_v2, nw_v2 = _short_conv_v2_launch_cfg(b_size, s_len, h_dim)
            grid = (b_size, triton.cdiv(s_len, chunk_s), triton.cdiv(h_dim, block_h_v2))
            _frozen_short_conv_fwd_v2_kernel[grid](
                x_c,
                w_use,
                seq_c,
                cm_c,
                res_c,
                out,
                b_size,
                s_len,
                h_dim // 8 if vec8 else h_dim,
                x_c.stride(0) // 8 if vec8 else x_c.stride(0),
                x_c.stride(1) // 8 if vec8 else x_c.stride(1),
                (res_c.stride(0) // 8 if vec8 else res_c.stride(0)) if has_res else 0,
                (res_c.stride(1) // 8 if vec8 else res_c.stride(1)) if has_res else 0,
                out.stride(0) // 8 if vec8 else out.stride(0),
                out.stride(1) // 8 if vec8 else out.stride(1),
                seq_c.stride(0) if has_seq else 0,
                cm_c.stride(0) if has_cm else 0,
                denom,
                CHUNK_S=chunk_s,
                BLOCK_H=block_h_v2,
                HAS_SEQ_IDX=has_seq,
                HAS_CONV_MASK=has_cm,
                HAS_RESIDUAL=has_res,
                ROUND_CONV_TO_X=round_conv_to_x,
                VEC8=vec8,
                ACC_FP64=acc_fp64,
                H_DIVISIBLE=(h_dim % block_h_v2 == 0),
                num_warps=nw_v2,
            )
        else:
            grid = (b_size, triton.cdiv(s_len, block_s), triton.cdiv(h_dim, block_h))
            _frozen_short_conv_fwd_kernel[grid](
                x_c,
                w_use,
                seq_c,
                cm_c,
                res_c,
                out,
                b_size,
                s_len,
                h_dim // 8 if vec8 else h_dim,
                x_c.stride(0) // 8 if vec8 else x_c.stride(0),
                x_c.stride(1) // 8 if vec8 else x_c.stride(1),
                (res_c.stride(0) // 8 if vec8 else res_c.stride(0)) if has_res else 0,
                (res_c.stride(1) // 8 if vec8 else res_c.stride(1)) if has_res else 0,
                out.stride(0) // 8 if vec8 else out.stride(0),
                out.stride(1) // 8 if vec8 else out.stride(1),
                seq_c.stride(0) if has_seq else 0,
                cm_c.stride(0) if has_cm else 0,
                denom,
                K=k_size,
                BLOCK_S=block_s,
                BLOCK_H=block_h,
                HAS_SEQ_IDX=has_seq,
                HAS_CONV_MASK=has_cm,
                HAS_RESIDUAL=has_res,
                ROUND_CONV_TO_X=round_conv_to_x,
                ACC_FP64=acc_fp64,
                VEC8=vec8,
                H_DIVISIBLE=(h_dim % block_h == 0),
                num_warps=4,
            )
        # ZERO bytes of x or residual saved! Only static w_use + optional tiny metadata tensors.
        empty = torch.empty(0, device=x_c.device)
        ctx.save_for_backward(w_use, seq_c if has_seq else empty, cm_c if has_cm else empty)
        ctx.meta = (
            b_size,
            s_len,
            h_dim,
            k_size,
            denom,
            block_s,
            block_h,
            has_seq,
            has_cm,
            has_res,
            res_c.dtype if has_res else None,
            acc_fp64,
            x_c.dtype,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = ctx.needs_input_grad[0]
        w_use, seq_saved, cm_saved = ctx.saved_tensors
        (
            b_size,
            s_len,
            h_dim,
            k_size,
            denom,
            block_s,
            block_h,
            has_seq,
            has_cm,
            has_res,
            res_dtype,
            acc_fp64,
            x_dtype,
        ) = ctx.meta
        need_dres = has_res and ctx.needs_input_grad[4]
        if not need_dx and not need_dres:
            return None, None, None, None, None, None, None, None
        if not need_dx:
            dres = grad_out if grad_out.dtype == res_dtype else grad_out.to(res_dtype)
            return None, None, None, None, dres, None, None, None
        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty((b_size, s_len, h_dim), device=dy.device, dtype=x_dtype)
        fuse_dres = need_dres and dy.dtype != res_dtype
        dres = (
            torch.empty((b_size, s_len, h_dim), device=dy.device, dtype=res_dtype)
            if fuse_dres
            else (dy if need_dres else None)
        )
        seq_c = seq_saved if has_seq else dy
        cm_c = cm_saved if has_cm else dy
        dres_arg = dres if fuse_dres else dx
        # Match upstream conv_out.float() backward rounding of grad_out into x_dtype before anti-causal conv.
        round_dy_to_x = dy.dtype != x_dtype and x_dtype not in (torch.float32, torch.float64)

        vec8 = (
            h_dim % 8 == 0
            and dy.data_ptr() % 16 == 0
            and dy.stride(0) % 8 == 0
            and dy.stride(1) % 8 == 0
            and dx.data_ptr() % 16 == 0
            and dx.stride(0) % 8 == 0
            and dx.stride(1) % 8 == 0
            and (
                not fuse_dres
                or (dres_arg.data_ptr() % 16 == 0 and dres_arg.stride(0) % 8 == 0 and dres_arg.stride(1) % 8 == 0)
            )
        )
        if _use_short_conv_v2(k_size, b_size, s_len, h_dim):
            chunk_s, block_h_v2, nw_v2 = _short_conv_v2_launch_cfg(b_size, s_len, h_dim)
            grid = (b_size, triton.cdiv(s_len, chunk_s), triton.cdiv(h_dim, block_h_v2))
            _frozen_short_conv_bwd_v2_kernel[grid](
                dy,
                w_use,
                seq_c,
                cm_c,
                dx,
                dres_arg,
                b_size,
                s_len,
                h_dim // 8 if vec8 else h_dim,
                dy.stride(0) // 8 if vec8 else dy.stride(0),
                dy.stride(1) // 8 if vec8 else dy.stride(1),
                dx.stride(0) // 8 if vec8 else dx.stride(0),
                dx.stride(1) // 8 if vec8 else dx.stride(1),
                (dres_arg.stride(0) // 8 if vec8 else dres_arg.stride(0)) if fuse_dres else 0,
                (dres_arg.stride(1) // 8 if vec8 else dres_arg.stride(1)) if fuse_dres else 0,
                seq_c.stride(0) if has_seq else 0,
                cm_c.stride(0) if has_cm else 0,
                denom,
                CHUNK_S=chunk_s,
                BLOCK_H=block_h_v2,
                HAS_SEQ_IDX=has_seq,
                HAS_CONV_MASK=has_cm,
                HAS_DRES=fuse_dres,
                ROUND_DY_TO_X=round_dy_to_x,
                VEC8=vec8,
                ACC_FP64=acc_fp64,
                H_DIVISIBLE=(h_dim % block_h_v2 == 0),
                num_warps=nw_v2,
            )
        else:
            grid = (b_size, triton.cdiv(s_len, block_s), triton.cdiv(h_dim, block_h))
            _frozen_short_conv_bwd_kernel[grid](
                dy,
                w_use,
                seq_c,
                cm_c,
                dx,
                dres_arg,
                b_size,
                s_len,
                h_dim // 8 if vec8 else h_dim,
                dy.stride(0) // 8 if vec8 else dy.stride(0),
                dy.stride(1) // 8 if vec8 else dy.stride(1),
                dx.stride(0) // 8 if vec8 else dx.stride(0),
                dx.stride(1) // 8 if vec8 else dx.stride(1),
                (dres_arg.stride(0) // 8 if vec8 else dres_arg.stride(0)) if fuse_dres else 0,
                (dres_arg.stride(1) // 8 if vec8 else dres_arg.stride(1)) if fuse_dres else 0,
                seq_c.stride(0) if has_seq else 0,
                cm_c.stride(0) if has_cm else 0,
                denom,
                K=k_size,
                BLOCK_S=block_s,
                BLOCK_H=block_h,
                HAS_SEQ_IDX=has_seq,
                HAS_CONV_MASK=has_cm,
                HAS_DRES=fuse_dres,
                ROUND_DY_TO_X=round_dy_to_x,
                ACC_FP64=acc_fp64,
                VEC8=vec8,
                H_DIVISIBLE=(h_dim % block_h == 0),
                num_warps=4,
            )
        return dx, None, None, None, dres, None, None, None


def apply_frozen_short_conv(
    hidden_states: torch.Tensor,
    conv1d_weight: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply exact 0-save frozen ``ShortConvolution`` with tap-0 residual absorption and optional fused residual add."""
    k_size = conv1d_weight.shape[-1]
    denom = math.sqrt(k_size + 1)
    w_nomask, w_raw = _get_frozen_short_conv_weights(conv1d_weight)
    w_use = w_raw if conv_mask is not None else w_nomask
    target_dtype = hidden_states.dtype if out_dtype is None else out_dtype
    return _ZeroSaveFrozenShortConvFn.apply(
        hidden_states, w_use, seq_idx, conv_mask, residual, k_size, denom, target_dtype
    )


# ---------------------------------------------------------------------------
# Theorem 2B: Output-Reused Invertible ScaledL2Clip / LogScaledL2Clip / UnweightedRMSNorm
# ---------------------------------------------------------------------------


def _canonicalize_4d_strides(
    x: torch.Tensor,
    *,
    h_heads: int | None = None,
    has_log: bool = False,
) -> tuple[torch.Tensor, int, int, int, int, int, int]:
    """Return ``(t, n_rows, s_len, h_dim, stride_b, stride_s, stride_h)`` with zero copy for any 2D-4D tensor whose
    last dimension is contiguous (``stride(-1) == 1``)."""
    d_dim = x.shape[-1]
    t = x if x.stride(-1) == 1 else x.contiguous()
    if t.ndim == 4:
        b_size, s_len, h_dim, _ = t.shape
        sb, ss, sh, _ = t.stride()
        return t, b_size * s_len * h_dim, s_len, h_dim, sb, ss, sh
    if t.ndim == 3:
        if has_log:
            b_size, s_len, _ = t.shape
            sb, ss, _ = t.stride()
            return t, b_size * s_len, s_len, 1, sb, ss, 0
        s_len, h_dim, _ = t.shape
        ss, sh, _ = t.stride()
        return t, s_len * h_dim, s_len, h_dim, 0, ss, sh
    if t.ndim == 2:
        n_rows, _ = t.shape
        ss, _ = t.stride()
        if h_heads is not None and h_heads > 1 and n_rows % h_heads == 0:
            return t, n_rows, n_rows // h_heads, h_heads, 0, h_heads * ss, ss
        return t, n_rows, n_rows, 1, 0, ss, 0
    t = t.contiguous()
    n_rows = t.numel() // d_dim
    h_dim = h_heads if h_heads is not None and h_heads > 0 else 1
    s_len = n_rows // h_dim if h_dim > 0 else n_rows
    return t, n_rows, s_len, h_dim, s_len * h_dim * d_dim, h_dim * d_dim, d_dim


@triton.jit(
    do_not_specialize=[
        "N",
        "H_HEADS",
        "S_LEN",
        "stride_x_b",
        "stride_x_s",
        "stride_x_h",
        "stride_s_h",
        "stride_pos_b",
        "stride_pos_s",
    ]
)
def _output_reused_l2_clip_fwd_kernel(
    x_ptr,
    s_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    N,
    H_HEADS,
    S_LEN,
    stride_x_b,
    stride_x_s,
    stride_x_h,
    stride_s_h,
    stride_pos_b,
    stride_pos_s,
    threshold,
    log_alpha,
    log_n_floor,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    head = row % H_HEADS
    tok = row // H_HEADS
    b_idx = tok // S_LEN
    s_idx = tok % S_LEN
    x_row_off = b_idx * stride_x_b + s_idx * stride_x_s + head * stride_x_h
    x = tl.load(x_ptr + x_row_off + offs, mask=mask, other=0.0).to(acc_ty)
    if HAS_SCALE:
        s = tl.load(s_ptr + head * stride_s_h + offs, mask=mask, other=0.0).to(acc_ty)
        y = x * s
    else:
        y = x
    sum_sq = tl.sum(y * y, axis=0)
    norm = tl.sqrt(sum_sq) if ACC_FP64 else tl.sqrt_rn(sum_sq)
    tl.store(norm_ptr + row, norm)
    raw_ratio = threshold / (norm + 1e-6) if ACC_FP64 else tl.div_rn(threshold, norm + 1e-6)
    factor = tl.minimum(raw_ratio, 1.0)
    if HAS_LOG_SCALE:
        pos = tl.load(pos_ptr + b_idx * stride_pos_b + s_idx * stride_pos_s).to(acc_ty)
        # Uniform per-CTA scalar guard: skips div_rn + SFU tl.log (MUFU.LG2) whenever pos + 1 <= log_n_floor.
        if pos + 1.0 > log_n_floor:
            pos_div = (pos + 1.0) / log_n_floor if ACC_FP64 else tl.div_rn(pos + 1.0, log_n_floor)
            lm = 1.0 + log_alpha * tl.log(pos_div)
            out_val = y * (factor * lm)
        else:
            out_val = y * factor
    else:
        out_val = y * factor
    tl.store(out_ptr + row * D + offs, out_val.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "N",
        "H_HEADS",
        "S_LEN",
        "stride_s_h",
        "stride_dout_b",
        "stride_dout_s",
        "stride_dout_h",
        "stride_pos_b",
        "stride_pos_s",
    ]
)
def _output_reused_l2_clip_bwd_kernel(
    out_ptr,
    s_ptr,
    pos_ptr,
    dout_ptr,
    norm_ptr,
    dx_ptr,
    N,
    H_HEADS,
    S_LEN,
    stride_s_h,
    stride_dout_b,
    stride_dout_s,
    stride_dout_h,
    stride_pos_b,
    stride_pos_s,
    threshold,
    log_alpha,
    log_n_floor,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    head = row % H_HEADS
    tok = row // H_HEADS
    b_idx = tok // S_LEN
    s_idx = tok % S_LEN
    dout_row_off = b_idx * stride_dout_b + s_idx * stride_dout_s + head * stride_dout_h
    dout = tl.load(dout_ptr + dout_row_off + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(acc_ty)
    norm = tl.load(norm_ptr + row, eviction_policy="evict_first").to(acc_ty)

    if HAS_LOG_SCALE:
        pos = tl.load(pos_ptr + b_idx * stride_pos_b + s_idx * stride_pos_s).to(acc_ty)
        if pos + 1.0 > log_n_floor:
            pos_div = (pos + 1.0) / log_n_floor if ACC_FP64 else tl.div_rn(pos + 1.0, log_n_floor)
            lm = 1.0 + log_alpha * tl.log(pos_div)
        else:
            lm = tl.full((), 1.0, dtype=acc_ty)
    else:
        lm = tl.full((), 1.0, dtype=acc_ty)

    ratio = threshold / (norm + 1e-6) if ACC_FP64 else tl.div_rn(threshold, norm + 1e-6)
    if ratio < 1.0:
        z = tl.load(out_ptr + row * D + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(acc_ty)
        dot_dz = tl.sum(dout * z, axis=0)
        # Exact cancellation of (norm + eps): dy = (ratio * lm) * dout - (<dout, z> / (lm * threshold * norm)) * z.
        denom_z = lm * threshold * tl.maximum(norm, 1e-12)
        coeff_z = dot_dz / denom_z if ACC_FP64 else tl.div_rn(dot_dz, denom_z)
        dy = (ratio * lm) * dout - coeff_z * z
    else:
        dy = lm * dout if HAS_LOG_SCALE else dout

    if HAS_SCALE:
        s = tl.load(s_ptr + head * stride_s_h + offs, mask=mask, other=0.0).to(acc_ty)
        dx = dy * s
    else:
        dx = dy
    tl.store(dx_ptr + row * D + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "N",
        "H_HEADS",
        "S_LEN",
        "stride_x_b_u",
        "stride_x_s_u",
        "stride_x_h_u",
        "stride_s_h_u",
        "stride_pos_b",
        "stride_pos_s",
    ]
)
def _output_reused_l2_clip_fwd_v2_kernel(
    x_ptr,
    s_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    N,
    H_HEADS,
    S_LEN,
    stride_x_b_u,
    stride_x_s_u,
    stride_x_h_u,
    stride_s_h_u,
    stride_pos_b,
    stride_pos_s,
    threshold,
    log_alpha,
    log_n_floor,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
    S_DIVISIBLE: tl.constexpr = False,
):
    """128-bit 3D-grid zero-div output-reused ``L2Clip`` forward with exact 0-ULP binary-tree norm reduction."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    stride_x_b = _scaled_stride(stride_x_b_u, VEC8)
    stride_x_s = _scaled_stride(stride_x_s_u, VEC8)
    stride_x_h = _scaled_stride(stride_x_h_u, VEC8)
    stride_s_h = _scaled_stride(stride_s_h_u, VEC8)

    h = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    if not S_DIVISIBLE:
        s_mask = s_offs < S_LEN
    offs = tl.arange(0, D)

    rows = (b * S_LEN + s_offs) * H_HEADS + h
    x_base = b * stride_x_b + h * stride_x_h + s_offs * stride_x_s

    if S_DIVISIBLE:
        x = tl.load(x_ptr + x_base[:, None] + offs[None, :], eviction_policy="evict_first").to(acc_ty)
    else:
        x = tl.load(
            x_ptr + x_base[:, None] + offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)
    if HAS_SCALE:
        s = tl.load(s_ptr + h * stride_s_h + offs).to(acc_ty)
        y = x * s[None, :]
    else:
        y = x
    sum_sq = _exact_tree_sum_last_dim(y * y, BLOCK_R, D)
    norm = tl.sqrt(sum_sq) if ACC_FP64 else tl.sqrt_rn(sum_sq)
    if S_DIVISIBLE:
        tl.store(norm_ptr + rows, norm)
    else:
        tl.store(norm_ptr + rows, norm, mask=s_mask)
    raw_ratio = threshold / (norm + 1e-6) if ACC_FP64 else tl.div_rn(threshold, norm + 1e-6)
    factor = tl.minimum(raw_ratio, 1.0)
    if HAS_LOG_SCALE:
        if S_DIVISIBLE:
            pos = tl.load(pos_ptr + b * stride_pos_b + s_offs * stride_pos_s).to(acc_ty)
        else:
            pos = tl.load(pos_ptr + b * stride_pos_b + s_offs * stride_pos_s, mask=s_mask, other=0).to(acc_ty)
        need_log = tl.max(pos, axis=0) + 1.0 > log_n_floor
        if need_log:
            pos_div = (pos + 1.0) / log_n_floor if ACC_FP64 else tl.div_rn(pos + 1.0, log_n_floor)
            ratio_pos = tl.maximum(pos_div, 1.0)
            lm = tl.where(pos_div > 1.0, 1.0 + log_alpha * tl.log(ratio_pos), 1.0)
            out_val = y * (factor * lm)[:, None]
        else:
            out_val = y * factor[:, None]
    else:
        out_val = y * factor[:, None]
    if S_DIVISIBLE:
        tl.store(out_ptr + rows[:, None] * D + offs[None, :], out_val.to(out_ptr.dtype.element_ty))
    else:
        tl.store(
            out_ptr + rows[:, None] * D + offs[None, :],
            out_val.to(out_ptr.dtype.element_ty),
            mask=s_mask[:, None],
        )


@triton.jit(
    do_not_specialize=[
        "N",
        "H_HEADS",
        "S_LEN",
        "stride_s_h_u",
        "stride_dout_b_u",
        "stride_dout_s_u",
        "stride_dout_h_u",
        "stride_pos_b",
        "stride_pos_s",
    ]
)
def _output_reused_l2_clip_bwd_v2_kernel(
    out_ptr,
    s_ptr,
    pos_ptr,
    dout_ptr,
    norm_ptr,
    dx_ptr,
    N,
    H_HEADS,
    S_LEN,
    stride_s_h_u,
    stride_dout_b_u,
    stride_dout_s_u,
    stride_dout_h_u,
    stride_pos_b,
    stride_pos_s,
    threshold,
    log_alpha,
    log_n_floor,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
    S_DIVISIBLE: tl.constexpr = False,
):
    """128-bit 3D-grid zero-div output-reused ``L2Clip`` backward with exact 0-ULP unclipped fast path."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    stride_s_h = _scaled_stride(stride_s_h_u, VEC8)
    stride_dout_b = _scaled_stride(stride_dout_b_u, VEC8)
    stride_dout_s = _scaled_stride(stride_dout_s_u, VEC8)
    stride_dout_h = _scaled_stride(stride_dout_h_u, VEC8)

    h = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    if not S_DIVISIBLE:
        s_mask = s_offs < S_LEN
    offs = tl.arange(0, D)

    rows = (b * S_LEN + s_offs) * H_HEADS + h
    dout_base = b * stride_dout_b + h * stride_dout_h + s_offs * stride_dout_s

    if S_DIVISIBLE:
        dout = tl.load(dout_ptr + dout_base[:, None] + offs[None, :], eviction_policy="evict_first").to(acc_ty)
        norm = tl.load(norm_ptr + rows, eviction_policy="evict_first").to(acc_ty)
    else:
        dout = tl.load(
            dout_ptr + dout_base[:, None] + offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)
        norm = tl.load(norm_ptr + rows, mask=s_mask, other=1.0, eviction_policy="evict_first").to(acc_ty)

    if HAS_LOG_SCALE:
        if S_DIVISIBLE:
            pos = tl.load(pos_ptr + b * stride_pos_b + s_offs * stride_pos_s).to(acc_ty)
        else:
            pos = tl.load(pos_ptr + b * stride_pos_b + s_offs * stride_pos_s, mask=s_mask, other=0).to(acc_ty)
        need_log = tl.max(pos, axis=0) + 1.0 > log_n_floor
        if need_log:
            pos_div = (pos + 1.0) / log_n_floor if ACC_FP64 else tl.div_rn(pos + 1.0, log_n_floor)
            ratio_pos = tl.maximum(pos_div, 1.0)
            lm = tl.where(pos_div > 1.0, 1.0 + log_alpha * tl.log(ratio_pos), 1.0)
        else:
            lm = tl.full((BLOCK_R,), 1.0, dtype=acc_ty)

    ratio = threshold / (norm + 1e-6) if ACC_FP64 else tl.div_rn(threshold, norm + 1e-6)
    clipped = ratio < 1.0
    # 0-ULP unclipped fast path: skip out_ptr HBM read + binary-tree dot reduction whenever no row in CTA is clipped.
    if tl.max(clipped.to(tl.int32), axis=0) != 0:
        if S_DIVISIBLE:
            z = tl.load(out_ptr + rows[:, None] * D + offs[None, :], eviction_policy="evict_first").to(acc_ty)
        else:
            z = tl.load(
                out_ptr + rows[:, None] * D + offs[None, :],
                mask=s_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(acc_ty)
        dot_dz = _exact_tree_sum_last_dim(dout * z, BLOCK_R, D)
        lm_eff = lm if HAS_LOG_SCALE else 1.0
        denom_z = lm_eff * threshold * tl.maximum(norm, 1e-12)
        coeff_z = dot_dz / denom_z if ACC_FP64 else tl.div_rn(dot_dz, denom_z)
        if HAS_LOG_SCALE:
            dy = tl.where(
                clipped[:, None],
                (ratio * lm)[:, None] * dout - coeff_z[:, None] * z,
                lm[:, None] * dout,
            )
        else:
            dy = tl.where(
                clipped[:, None],
                ratio[:, None] * dout - coeff_z[:, None] * z,
                dout,
            )
    else:
        dy = lm[:, None] * dout if HAS_LOG_SCALE else dout
    if HAS_SCALE:
        s = tl.load(s_ptr + h * stride_s_h + offs).to(acc_ty)
        dx = dy * s[None, :]
    else:
        dx = dy
    if S_DIVISIBLE:
        tl.store(dx_ptr + rows[:, None] * D + offs[None, :], dx.to(dx_ptr.dtype.element_ty))
    else:
        tl.store(
            dx_ptr + rows[:, None] * D + offs[None, :],
            dx.to(dx_ptr.dtype.element_ty),
            mask=s_mask[:, None],
        )


class _OutputReusedL2ClipFn(torch.autograd.Function):
    """Exact output-reused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` when ``scale`` is frozen."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        threshold: float,
        position_ids: torch.Tensor | None = None,
        log_alpha: float = 0.0,
        log_n_floor: float = 1.0,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        d_dim = orig_shape[-1]
        has_scale = scale is not None
        scale_heads = scale.shape[0] if has_scale else None
        has_log = position_ids is not None and float(log_alpha) != 0.0
        x_t, n_rows, s_len, h_heads, stride_x_b, stride_x_s, stride_x_h = _canonicalize_4d_strides(
            hidden_states, h_heads=scale_heads, has_log=has_log
        )
        s2d = scale.contiguous() if has_scale else x_t
        pos_c = position_ids.contiguous() if has_log else x_t
        stride_pos_b = 0 if (not has_log or pos_c.shape[0] == 1) else pos_c.stride(0)
        stride_pos_s = pos_c.stride(1) if has_log else 0

        acc_fp64 = x_t.dtype == torch.float64
        norm_dtype = torch.float64 if acc_fp64 else torch.float32
        out = torch.empty((n_rows, d_dim), device=x_t.device, dtype=x_t.dtype)
        norms = torch.empty((n_rows,), device=x_t.device, dtype=norm_dtype)
        block_d = max(16, triton.next_power_of_2(d_dim))
        num_warps = 2 if block_d <= 64 else 4

        if n_rows > 0:
            # 128-bit multi-row exact-tree v2 (0-ULP bit-exact to v1 at >=1024 for R/K; >=2048 for scaled D>=128 Q).
            min_tok_v2 = 2048 if (has_scale and d_dim >= 128) else 1024
            if d_dim in (16, 32, 64, 128) and (n_rows // max(h_heads, 1)) >= min_tok_v2:
                block_r = 8 if d_dim >= 128 else 16
                nw_v2 = 2 if d_dim >= 128 else 1
                s_stride = s2d.stride(0) if has_scale else 0
                vec8 = (
                    x_t.data_ptr() % 16 == 0
                    and stride_x_b % 8 == 0
                    and stride_x_s % 8 == 0
                    and stride_x_h % 8 == 0
                    and out.data_ptr() % 16 == 0
                    and (not has_scale or (s2d.data_ptr() % 16 == 0 and s_stride % 8 == 0))
                )
                b_v2 = n_rows // (s_len * h_heads)
                _output_reused_l2_clip_fwd_v2_kernel[(h_heads, triton.cdiv(s_len, block_r), b_v2)](
                    x_t,
                    s2d,
                    pos_c,
                    out,
                    norms,
                    n_rows,
                    h_heads,
                    s_len,
                    stride_x_b // 8 if vec8 else stride_x_b,
                    stride_x_s // 8 if vec8 else stride_x_s,
                    stride_x_h // 8 if vec8 else stride_x_h,
                    s_stride // 8 if vec8 else s_stride,
                    stride_pos_b,
                    stride_pos_s,
                    float(threshold),
                    float(log_alpha),
                    float(log_n_floor),
                    D=d_dim,
                    BLOCK_R=block_r,
                    HAS_SCALE=has_scale,
                    HAS_LOG_SCALE=has_log,
                    VEC8=vec8,
                    ACC_FP64=acc_fp64,
                    S_DIVISIBLE=(s_len % block_r == 0),
                    num_warps=nw_v2,
                )
            else:
                _output_reused_l2_clip_fwd_kernel[(n_rows,)](
                    x_t,
                    s2d,
                    pos_c,
                    out,
                    norms,
                    n_rows,
                    h_heads,
                    s_len,
                    stride_x_b,
                    stride_x_s,
                    stride_x_h,
                    s2d.stride(0) if has_scale else 0,
                    stride_pos_b,
                    stride_pos_s,
                    float(threshold),
                    float(log_alpha),
                    float(log_n_floor),
                    D=d_dim,
                    BLOCK_D=block_d,
                    HAS_SCALE=has_scale,
                    HAS_LOG_SCALE=has_log,
                    ACC_FP64=acc_fp64,
                    num_warps=num_warps,
                )
        # Save ONLY `out` (shared with downstream Q/K/R!) + scalar `norms` (NO pre-clip `x`!).
        empty = torch.empty(0, device=x_t.device)
        ctx.save_for_backward(out, s2d if has_scale else empty, norms, pos_c if has_log else empty)
        ctx.meta = (
            orig_shape,
            float(threshold),
            float(log_alpha),
            float(log_n_floor),
            d_dim,
            block_d,
            num_warps,
            has_scale,
            has_log,
            h_heads,
            s_len,
            stride_pos_b,
            stride_pos_s,
            acc_fp64,
        )
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        out, s_saved, norms, pos_saved = ctx.saved_tensors
        (
            orig_shape,
            threshold,
            log_alpha,
            log_n_floor,
            d_dim,
            block_d,
            num_warps,
            has_scale,
            has_log,
            h_heads,
            s_len,
            stride_pos_b,
            stride_pos_s,
            acc_fp64,
        ) = ctx.meta
        n_rows = out.shape[0]
        dout_t, _, _, _, stride_do_b, stride_do_s, stride_do_h = _canonicalize_4d_strides(
            grad_out, h_heads=h_heads if has_scale else None, has_log=has_log
        )
        dx = torch.empty((n_rows, d_dim), device=out.device, dtype=out.dtype)
        s2d = s_saved if has_scale else out
        pos_c = pos_saved if has_log else out

        if n_rows > 0:
            # 128-bit multi-row exact-tree v2 (0-ULP bit-exact to v1 across Q/R/K at >=1024).
            if d_dim in (16, 32, 64, 128) and (n_rows // max(h_heads, 1)) >= 1024:
                block_r = 8 if d_dim >= 128 else 16
                nw_v2 = 2 if d_dim >= 128 else 1
                s_stride = s2d.stride(0) if has_scale else 0
                vec8 = (
                    out.data_ptr() % 16 == 0
                    and dx.data_ptr() % 16 == 0
                    and dout_t.data_ptr() % 16 == 0
                    and stride_do_b % 8 == 0
                    and stride_do_s % 8 == 0
                    and stride_do_h % 8 == 0
                    and (not has_scale or (s2d.data_ptr() % 16 == 0 and s_stride % 8 == 0))
                )
                b_v2 = n_rows // (s_len * h_heads)
                _output_reused_l2_clip_bwd_v2_kernel[(h_heads, triton.cdiv(s_len, block_r), b_v2)](
                    out,
                    s2d,
                    pos_c,
                    dout_t,
                    norms,
                    dx,
                    n_rows,
                    h_heads,
                    s_len,
                    s_stride // 8 if vec8 else s_stride,
                    stride_do_b // 8 if vec8 else stride_do_b,
                    stride_do_s // 8 if vec8 else stride_do_s,
                    stride_do_h // 8 if vec8 else stride_do_h,
                    stride_pos_b,
                    stride_pos_s,
                    threshold,
                    log_alpha,
                    log_n_floor,
                    D=d_dim,
                    BLOCK_R=block_r,
                    HAS_SCALE=has_scale,
                    HAS_LOG_SCALE=has_log,
                    VEC8=vec8,
                    ACC_FP64=acc_fp64,
                    S_DIVISIBLE=(s_len % block_r == 0),
                    num_warps=nw_v2,
                )
            else:
                _output_reused_l2_clip_bwd_kernel[(n_rows,)](
                    out,
                    s2d,
                    pos_c,
                    dout_t,
                    norms,
                    dx,
                    n_rows,
                    h_heads,
                    s_len,
                    s2d.stride(0) if has_scale else 0,
                    stride_do_b,
                    stride_do_s,
                    stride_do_h,
                    stride_pos_b,
                    stride_pos_s,
                    threshold,
                    log_alpha,
                    log_n_floor,
                    D=d_dim,
                    BLOCK_D=block_d,
                    HAS_SCALE=has_scale,
                    HAS_LOG_SCALE=has_log,
                    ACC_FP64=acc_fp64,
                    num_warps=num_warps,
                )
        return dx.view(orig_shape), None, None, None, None, None


def apply_output_reused_l2_clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    position_ids: torch.Tensor | None = None,
    log_alpha: float = 0.0,
    log_n_floor: float = 1.0,
) -> torch.Tensor:
    """Run output-reused ``L2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` (zero saved ``x``)."""
    return _OutputReusedL2ClipFn.apply(hidden_states, scale, threshold, position_ids, log_alpha, log_n_floor)


@triton.jit(do_not_specialize=["N", "H_DIM", "S_LEN", "stride_x_b", "stride_x_s", "stride_x_h"])
def _output_reused_rms_norm_fwd_kernel(
    x_ptr,
    out_ptr,
    inv_r_ptr,
    N,
    H_DIM,
    S_LEN,
    stride_x_b,
    stride_x_s,
    stride_x_h,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    head = row % H_DIM
    tok = row // H_DIM
    b_idx = tok // S_LEN
    s_idx = tok % S_LEN
    x_row = x_ptr + b_idx * stride_x_b + s_idx * stride_x_s + head * stride_x_h
    out_row = out_ptr + row * D
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
        sum_sq = tl.sum(x * x, axis=0)
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / D + eps)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + eps))
        tl.store(inv_r_ptr + row, inv_r)
        tl.store(out_row + offs, (x * inv_r).to(out_ptr.dtype.element_ty), mask=mask)
    else:
        sum_sq = tl.zeros((), dtype=acc_ty)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
            sum_sq += tl.sum(x * x, axis=0)
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / D + eps)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + eps))
        tl.store(inv_r_ptr + row, inv_r)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
            tl.store(out_row + offs, (x * inv_r).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["N", "H_DIM", "S_LEN", "stride_dout_b", "stride_dout_s", "stride_dout_h"])
def _output_reused_rms_norm_bwd_kernel(
    out_ptr,
    dout_ptr,
    inv_r_ptr,
    dx_ptr,
    N,
    H_DIM,
    S_LEN,
    stride_dout_b,
    stride_dout_s,
    stride_dout_h,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    head = row % H_DIM
    tok = row // H_DIM
    b_idx = tok // S_LEN
    s_idx = tok % S_LEN
    z_row = out_ptr + row * D
    do_row = dout_ptr + b_idx * stride_dout_b + s_idx * stride_dout_s + head * stride_dout_h
    dx_row = dx_ptr + row * D
    inv_r = tl.load(inv_r_ptr + row).to(acc_ty)
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        z = tl.load(z_row + offs, mask=mask, other=0.0).to(acc_ty)
        dout = tl.load(do_row + offs, mask=mask, other=0.0).to(acc_ty)
        dot_mean = tl.sum(dout * z, axis=0) / D if ACC_FP64 else tl.div_rn(tl.sum(dout * z, axis=0), float(D))
        dx = inv_r * (dout - dot_mean * z)
        tl.store(dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    else:
        dot = tl.zeros((), dtype=acc_ty)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            z = tl.load(z_row + offs, mask=mask, other=0.0).to(acc_ty)
            dout = tl.load(do_row + offs, mask=mask, other=0.0).to(acc_ty)
            dot += tl.sum(dout * z, axis=0)
        dot_mean = dot / D if ACC_FP64 else tl.div_rn(dot, float(D))
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            z = tl.load(z_row + offs, mask=mask, other=0.0).to(acc_ty)
            dout = tl.load(do_row + offs, mask=mask, other=0.0).to(acc_ty)
            dx = inv_r * (dout - dot_mean * z)
            tl.store(dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "N",
        "H_DIM",
        "S_LEN",
        "stride_x_b_u",
        "stride_x_s_u",
        "stride_x_h_u",
    ]
)
def _output_reused_rms_norm_fwd_v2_kernel(
    x_ptr,
    out_ptr,
    inv_r_ptr,
    N,
    H_DIM,
    S_LEN,
    stride_x_b_u,
    stride_x_s_u,
    stride_x_h_u,
    eps,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
    S_DIVISIBLE: tl.constexpr = False,
):
    """128-bit 3D-grid zero-div output-reused ``UnweightedRMSNorm`` forward with exact 0-ULP binary-tree reduction."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    stride_x_b = _scaled_stride(stride_x_b_u, VEC8)
    stride_x_s = _scaled_stride(stride_x_s_u, VEC8)
    stride_x_h = _scaled_stride(stride_x_h_u, VEC8)

    h = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    if not S_DIVISIBLE:
        s_mask = s_offs < S_LEN
    offs = tl.arange(0, D)

    rows = (b * S_LEN + s_offs) * H_DIM + h
    x_base = b * stride_x_b + h * stride_x_h + s_offs * stride_x_s

    if S_DIVISIBLE:
        x = tl.load(x_ptr + x_base[:, None] + offs[None, :], eviction_policy="evict_first").to(acc_ty)
    else:
        x = tl.load(
            x_ptr + x_base[:, None] + offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)
    sum_sq = _exact_tree_sum_last_dim(x * x, BLOCK_R, D)
    if ACC_FP64:
        inv_r = 1.0 / tl.sqrt(sum_sq / D + eps)
    else:
        inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + eps))
    if S_DIVISIBLE:
        tl.store(inv_r_ptr + rows, inv_r)
        tl.store(out_ptr + rows[:, None] * D + offs[None, :], (x * inv_r[:, None]).to(out_ptr.dtype.element_ty))
    else:
        tl.store(inv_r_ptr + rows, inv_r, mask=s_mask)
        tl.store(
            out_ptr + rows[:, None] * D + offs[None, :],
            (x * inv_r[:, None]).to(out_ptr.dtype.element_ty),
            mask=s_mask[:, None],
        )


@triton.jit(
    do_not_specialize=[
        "N",
        "H_DIM",
        "S_LEN",
        "stride_dout_b_u",
        "stride_dout_s_u",
        "stride_dout_h_u",
    ]
)
def _output_reused_rms_norm_bwd_v2_kernel(
    out_ptr,
    dout_ptr,
    inv_r_ptr,
    dx_ptr,
    N,
    H_DIM,
    S_LEN,
    stride_dout_b_u,
    stride_dout_s_u,
    stride_dout_h_u,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
    S_DIVISIBLE: tl.constexpr = False,
):
    """128-bit 3D-grid zero-div output-reused ``UnweightedRMSNorm`` backward with exact 0-ULP binary-tree dot."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    stride_dout_b = _scaled_stride(stride_dout_b_u, VEC8)
    stride_dout_s = _scaled_stride(stride_dout_s_u, VEC8)
    stride_dout_h = _scaled_stride(stride_dout_h_u, VEC8)

    h = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
    if not S_DIVISIBLE:
        s_mask = s_offs < S_LEN
    offs = tl.arange(0, D)

    rows = (b * S_LEN + s_offs) * H_DIM + h
    do_base = b * stride_dout_b + h * stride_dout_h + s_offs * stride_dout_s

    if S_DIVISIBLE:
        inv_r = tl.load(inv_r_ptr + rows, eviction_policy="evict_first").to(acc_ty)
        z = tl.load(out_ptr + rows[:, None] * D + offs[None, :], eviction_policy="evict_first").to(acc_ty)
        dout = tl.load(dout_ptr + do_base[:, None] + offs[None, :], eviction_policy="evict_first").to(acc_ty)
    else:
        inv_r = tl.load(inv_r_ptr + rows, mask=s_mask, other=0.0, eviction_policy="evict_first").to(acc_ty)
        z = tl.load(
            out_ptr + rows[:, None] * D + offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)
        dout = tl.load(
            dout_ptr + do_base[:, None] + offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)
    dot = _exact_tree_sum_last_dim(dout * z, BLOCK_R, D)
    dot_mean = dot / D if ACC_FP64 else tl.div_rn(dot, float(D))
    dx = inv_r[:, None] * (dout - dot_mean[:, None] * z)
    if S_DIVISIBLE:
        tl.store(dx_ptr + rows[:, None] * D + offs[None, :], dx.to(dx_ptr.dtype.element_ty))
    else:
        tl.store(dx_ptr + rows[:, None] * D + offs[None, :], dx.to(dx_ptr.dtype.element_ty), mask=s_mask[:, None])


class _OutputReusedUnweightedRMSNormFn(torch.autograd.Function):
    """Exact output-reused ``UnweightedRMSNorm`` saving only ``(out, inv_r)`` instead of pre-norm ``x``."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = hidden_states.shape
        d_dim = orig_shape[-1]
        x_t, n_rows, s_len, h_dim, sb, ss, sh = _canonicalize_4d_strides(hidden_states)
        acc_fp64 = x_t.dtype == torch.float64
        r_dtype = torch.float64 if acc_fp64 else torch.float32
        out = torch.empty((n_rows, d_dim), device=x_t.device, dtype=x_t.dtype)
        inv_r = torch.empty((n_rows,), device=x_t.device, dtype=r_dtype)
        single_tile = d_dim <= 4096
        block_d = max(16, triton.next_power_of_2(d_dim)) if single_tile else 512
        num_warps = 2 if block_d <= 64 else (4 if block_d <= 1024 else 8)

        if n_rows > 0:
            if d_dim in (16, 32, 64, 128) and (n_rows // max(h_dim, 1)) >= 1024:
                block_r = 8 if d_dim >= 128 else 16
                nw_v2 = 2 if d_dim >= 128 else 1
                vec8 = (
                    x_t.data_ptr() % 16 == 0
                    and sb % 8 == 0
                    and ss % 8 == 0
                    and sh % 8 == 0
                    and out.data_ptr() % 16 == 0
                )
                b_v2 = n_rows // (s_len * h_dim)
                _output_reused_rms_norm_fwd_v2_kernel[(h_dim, triton.cdiv(s_len, block_r), b_v2)](
                    x_t,
                    out,
                    inv_r,
                    n_rows,
                    h_dim,
                    s_len,
                    sb // 8 if vec8 else sb,
                    ss // 8 if vec8 else ss,
                    sh // 8 if vec8 else sh,
                    float(eps),
                    D=d_dim,
                    BLOCK_R=block_r,
                    VEC8=vec8,
                    ACC_FP64=acc_fp64,
                    S_DIVISIBLE=(s_len % block_r == 0),
                    num_warps=nw_v2,
                )
            else:
                _output_reused_rms_norm_fwd_kernel[(n_rows,)](
                    x_t,
                    out,
                    inv_r,
                    n_rows,
                    h_dim,
                    s_len,
                    sb,
                    ss,
                    sh,
                    float(eps),
                    D=d_dim,
                    BLOCK_D=block_d,
                    SINGLE_TILE=single_tile,
                    ACC_FP64=acc_fp64,
                    num_warps=num_warps,
                )
        ctx.save_for_backward(out, inv_r)
        ctx.meta = (orig_shape, d_dim, block_d, num_warps, single_tile, acc_fp64, s_len, h_dim)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        out, inv_r = ctx.saved_tensors
        orig_shape, d_dim, block_d, num_warps, single_tile, acc_fp64, s_len, h_dim = ctx.meta
        n_rows = out.shape[0]
        dout_t, _, _, _, sb, ss, sh = _canonicalize_4d_strides(grad_out)
        dx = torch.empty((n_rows, d_dim), device=out.device, dtype=out.dtype)
        if n_rows > 0:
            if d_dim in (16, 32, 64, 128) and (n_rows // max(h_dim, 1)) >= 1024:
                block_r = 8 if d_dim >= 128 else 16
                nw_v2 = 2 if d_dim >= 128 else 1
                vec8 = (
                    out.data_ptr() % 16 == 0
                    and dx.data_ptr() % 16 == 0
                    and dout_t.data_ptr() % 16 == 0
                    and sb % 8 == 0
                    and ss % 8 == 0
                    and sh % 8 == 0
                )
                b_v2 = n_rows // (s_len * h_dim)
                _output_reused_rms_norm_bwd_v2_kernel[(h_dim, triton.cdiv(s_len, block_r), b_v2)](
                    out,
                    dout_t,
                    inv_r,
                    dx,
                    n_rows,
                    h_dim,
                    s_len,
                    sb // 8 if vec8 else sb,
                    ss // 8 if vec8 else ss,
                    sh // 8 if vec8 else sh,
                    D=d_dim,
                    BLOCK_R=block_r,
                    VEC8=vec8,
                    ACC_FP64=acc_fp64,
                    S_DIVISIBLE=(s_len % block_r == 0),
                    num_warps=nw_v2,
                )
            else:
                _output_reused_rms_norm_bwd_kernel[(n_rows,)](
                    out,
                    dout_t,
                    inv_r,
                    dx,
                    n_rows,
                    h_dim,
                    s_len,
                    sb,
                    ss,
                    sh,
                    D=d_dim,
                    BLOCK_D=block_d,
                    SINGLE_TILE=single_tile,
                    ACC_FP64=acc_fp64,
                    num_warps=num_warps,
                )
        return dx.view(orig_shape), None


def apply_output_reused_unweighted_rms_norm(hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
    """Run output-reused ``UnweightedRMSNorm`` (zero saved ``x`` when downstream saves ``out``)."""
    return _OutputReusedUnweightedRMSNormFn.apply(hidden_states, eps)


@triton.jit(do_not_specialize=["N", "H_DIM", "S_LEN", "stride_x_b", "stride_x_s", "stride_x_h"])
def _mixed_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    inv_r_ptr,
    N,
    H_DIM,
    S_LEN,
    stride_x_b,
    stride_x_s,
    stride_x_h,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    head = row % H_DIM
    tok = row // H_DIM
    b_idx = tok // S_LEN
    s_idx = tok % S_LEN
    x_row = x_ptr + b_idx * stride_x_b + s_idx * stride_x_s + head * stride_x_h
    out_row = out_ptr + row * D
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(acc_ty)
        sum_sq = tl.sum(x * x, axis=0)
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / D + eps)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + eps))
        tl.store(inv_r_ptr + row, inv_r)
        out_val = (x * inv_r) * w
        tl.store(out_row + offs, out_val.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        sum_sq = tl.zeros((), dtype=acc_ty)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
            sum_sq += tl.sum(x * x, axis=0)
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / D + eps)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + eps))
        tl.store(inv_r_ptr + row, inv_r)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(acc_ty)
            out_val = (x * inv_r) * w
            tl.store(out_row + offs, out_val.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "N",
        "H_DIM",
        "S_LEN",
        "stride_x_b",
        "stride_x_s",
        "stride_x_h",
        "stride_dout_b",
        "stride_dout_s",
        "stride_dout_h",
    ]
)
def _mixed_rms_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    dout_ptr,
    inv_r_ptr,
    dx_ptr,
    N,
    H_DIM,
    S_LEN,
    stride_x_b,
    stride_x_s,
    stride_x_h,
    stride_dout_b,
    stride_dout_s,
    stride_dout_h,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    row = tl.program_id(0).to(tl.int64)
    head = row % H_DIM
    tok = row // H_DIM
    b_idx = tok // S_LEN
    s_idx = tok % S_LEN
    x_row = x_ptr + b_idx * stride_x_b + s_idx * stride_x_s + head * stride_x_h
    do_row = dout_ptr + b_idx * stride_dout_b + s_idx * stride_dout_s + head * stride_dout_h
    dx_row = dx_ptr + row * D
    inv_r = tl.load(inv_r_ptr + row).to(acc_ty)
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(acc_ty)
        dout = tl.load(do_row + offs, mask=mask, other=0.0).to(acc_ty)
        dy_w = dout * w
        dot = tl.sum(dy_w * x, axis=0)
        dot_mean = dot / D if ACC_FP64 else tl.div_rn(dot, float(D))
        dx = inv_r * (dy_w - (inv_r * inv_r * dot_mean) * x)
        tl.store(dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    else:
        dot = tl.zeros((), dtype=acc_ty)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(acc_ty)
            dout = tl.load(do_row + offs, mask=mask, other=0.0).to(acc_ty)
            dot += tl.sum((dout * w) * x, axis=0)
        dot_mean = dot / D if ACC_FP64 else tl.div_rn(dot, float(D))
        c = inv_r * inv_r * dot_mean
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(acc_ty)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(acc_ty)
            dout = tl.load(do_row + offs, mask=mask, other=0.0).to(acc_ty)
            dx = inv_r * (dout * w - c * x)
            tl.store(dx_row + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _MixedDtypeRMSNormFn(torch.autograd.Function):
    """Exact single-pass mixed-dtype ``RMSNorm(x, w_frozen) -> out_dtype`` avoiding FP32<->BF16 cast copies."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if weight.requires_grad:
            raise ValueError("_MixedDtypeRMSNormFn supports frozen weights only")
        orig_shape = hidden_states.shape
        d_dim = orig_shape[-1]
        # Avoid saving non-contiguous views (e.g. attention_input(...).unbind(-2) over [B, S, 3, H]) so
        # saved_tensors_hooks (COAT) never packs & pins the 3x parent base across self_attn backward.
        x_in = (
            hidden_states
            if hidden_states.is_contiguous() or not ctx.needs_input_grad[0]
            else hidden_states.contiguous()
        )
        x_t, n_rows, s_len, h_dim, sb, ss, sh = _canonicalize_4d_strides(x_in)
        w_c = weight.contiguous()
        acc_fp64 = x_t.dtype == torch.float64 or weight.dtype == torch.float64
        r_dtype = torch.float64 if acc_fp64 else torch.float32
        out = torch.empty((n_rows, d_dim), device=x_t.device, dtype=out_dtype)
        inv_r = torch.empty((n_rows,), device=x_t.device, dtype=r_dtype)
        single_tile = d_dim <= 4096
        block_d = max(16, triton.next_power_of_2(d_dim)) if single_tile else 512
        num_warps = 2 if block_d <= 64 else (4 if block_d <= 1024 else 8)

        if n_rows > 0:
            _mixed_rms_norm_fwd_kernel[(n_rows,)](
                x_t,
                w_c,
                out,
                inv_r,
                n_rows,
                h_dim,
                s_len,
                sb,
                ss,
                sh,
                float(eps),
                D=d_dim,
                BLOCK_D=block_d,
                SINGLE_TILE=single_tile,
                ACC_FP64=acc_fp64,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x_t, w_c, inv_r)
        ctx.meta = (orig_shape, n_rows, d_dim, block_d, num_warps, single_tile, acc_fp64)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        x_t, w_c, inv_r = ctx.saved_tensors
        orig_shape, n_rows, d_dim, block_d, num_warps, single_tile, acc_fp64 = ctx.meta
        x_t, _, s_len, h_dim, sxb, sxs, sxh = _canonicalize_4d_strides(x_t)
        dout_t, _, _, _, sdob, sdos, sdoh = _canonicalize_4d_strides(grad_out)
        dx = torch.empty((n_rows, d_dim), device=x_t.device, dtype=x_t.dtype)
        if n_rows > 0:
            _mixed_rms_norm_bwd_kernel[(n_rows,)](
                x_t,
                w_c,
                dout_t,
                inv_r,
                dx,
                n_rows,
                h_dim,
                s_len,
                sxb,
                sxs,
                sxh,
                sdob,
                sdos,
                sdoh,
                D=d_dim,
                BLOCK_D=block_d,
                SINGLE_TILE=single_tile,
                ACC_FP64=acc_fp64,
                num_warps=num_warps,
            )
        return dx.view(orig_shape), None, None, None


def apply_mixed_dtype_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Run exact mixed-dtype ``RMSNorm(hidden_states, weight) -> out_dtype`` (frozen ``weight``)."""
    target_dtype = hidden_states.dtype if out_dtype is None else out_dtype
    return _MixedDtypeRMSNormFn.apply(hidden_states, weight, eps, target_dtype)


# ---------------------------------------------------------------------------
# Theorem 2C: Rank-Compact DynamicShortConvolution (saves only x + dyn_w)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["B", "S", "stride_xb", "stride_xs", "stride_dwb", "stride_dws", "stride_dwh"])
def _compact_dyn_short_conv_fwd_kernel(
    x_ptr,
    dw_ptr,
    sw_ptr,
    seq_ptr,
    cm_ptr,
    out_ptr,
    B,
    S,
    stride_xb,
    stride_xs,
    stride_dwb,
    stride_dws,
    stride_dwh,
    stride_sw_k,
    stride_seq_b,
    stride_cm_b,
    denom,
    N_HEADS: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    b = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    s_mask = s_offs < S
    d_mask = d_offs < D
    c_offs = head * D + d_offs

    if HAS_SEQ_IDX:
        seq_cur = tl.load(seq_ptr + b * stride_seq_b + s_offs, mask=s_mask, other=-1)

    x_base = x_ptr + b * stride_xb
    # Accumulate tap sum first, then add unmasked residual and divide once by sqrt(2K+1) (matches upstream).
    acc = tl.zeros((BLOCK_S, BLOCK_D), dtype=acc_ty)
    dw_base = dw_ptr + b * stride_dwb + head * stride_dwh
    for lag in tl.static_range(K):
        s_src = s_offs - lag
        valid = s_mask & (s_src >= 0)
        if HAS_SEQ_IDX and lag > 0:
            seq_src = tl.load(seq_ptr + b * stride_seq_b + s_src, mask=valid, other=-2)
            valid = valid & (seq_src == seq_cur)
        if HAS_CONV_MASK:
            m_src = tl.load(cm_ptr + b * stride_cm_b + s_src, mask=valid, other=0) != 0
            valid = valid & m_src
        x_lag = tl.load(
            x_base + s_src[:, None] * stride_xs + c_offs[None, :],
            mask=valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(acc_ty)
        sw_lag = tl.load(sw_ptr + lag * stride_sw_k + c_offs, mask=d_mask, other=0.0).to(acc_ty)
        dw_lag = tl.load(dw_base + s_offs * stride_dws + lag, mask=s_mask, other=0.0).to(acc_ty)
        acc += (sw_lag[None, :] + dw_lag[:, None]) * x_lag

    res = tl.load(
        x_base + s_offs[:, None] * stride_xs + c_offs[None, :],
        mask=s_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(acc_ty)
    out_val = (acc + res) / denom if ACC_FP64 else tl.div_rn(acc + res, denom)
    out_base = out_ptr + b * (S * N_HEADS * D)
    tl.store(
        out_base + s_offs[:, None] * (N_HEADS * D) + c_offs[None, :],
        out_val.to(out_ptr.dtype.element_ty),
        mask=s_mask[:, None] & d_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_xb",
        "stride_xs",
        "stride_dyb",
        "stride_dys",
        "stride_dwb",
        "stride_dws",
        "stride_dwh",
    ]
)
def _compact_dyn_short_conv_bwd_kernel(
    x_ptr,
    dw_ptr,
    sw_ptr,
    dy_ptr,
    seq_ptr,
    cm_ptr,
    dx_ptr,
    ddw_ptr,
    B,
    S,
    stride_xb,
    stride_xs,
    stride_dyb,
    stride_dys,
    stride_dwb,
    stride_dws,
    stride_dwh,
    stride_sw_k,
    stride_seq_b,
    stride_cm_b,
    denom,
    N_HEADS: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DDW: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    b = tl.program_id(0).to(tl.int64)
    s_tile = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    s_mask = s_offs < S
    d_mask = d_offs < D
    c_offs = head * D + d_offs

    if HAS_SEQ_IDX:
        seq_cur = tl.load(seq_ptr + b * stride_seq_b + s_offs, mask=s_mask, other=-1)
    if HAS_CONV_MASK:
        m_cur = tl.load(cm_ptr + b * stride_cm_b + s_offs, mask=s_mask, other=0) != 0

    dy_base = dy_ptr + b * stride_dyb
    dy_cur = tl.load(
        dy_base + s_offs[:, None] * stride_dys + c_offs[None, :],
        mask=s_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(acc_ty)
    g_cur = dy_cur / denom if ACC_FP64 else tl.div_rn(dy_cur, denom)

    if COMPUTE_DX:
        dx_acc = g_cur
        dw_base = dw_ptr + b * stride_dwb + head * stride_dwh
        for lag in tl.static_range(K):
            s_src = s_offs + lag
            valid = s_mask & (s_src < S)
            if HAS_SEQ_IDX and lag > 0:
                seq_src = tl.load(seq_ptr + b * stride_seq_b + s_src, mask=valid, other=-2)
                valid = valid & (seq_src == seq_cur)
            if HAS_CONV_MASK:
                valid = valid & m_cur
            dy_lag = tl.load(
                dy_base + s_src[:, None] * stride_dys + c_offs[None, :],
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(acc_ty)
            g_lag = dy_lag / denom if ACC_FP64 else tl.div_rn(dy_lag, denom)
            sw_lag = tl.load(sw_ptr + lag * stride_sw_k + c_offs, mask=d_mask, other=0.0).to(acc_ty)
            dw_lag = tl.load(dw_base + s_src * stride_dws + lag, mask=valid, other=0.0).to(acc_ty)
            dx_acc += (sw_lag[None, :] + dw_lag[:, None]) * g_lag
        dx_base = dx_ptr + b * (S * N_HEADS * D)
        tl.store(
            dx_base + s_offs[:, None] * (N_HEADS * D) + c_offs[None, :],
            dx_acc.to(dx_ptr.dtype.element_ty),
            mask=s_mask[:, None] & d_mask[None, :],
        )

    if COMPUTE_DDW:
        x_base = x_ptr + b * stride_xb
        ddw_base = ddw_ptr + b * (S * N_HEADS * K) + head * K
        for lag in tl.static_range(K):
            s_src = s_offs - lag
            valid = s_mask & (s_src >= 0)
            if HAS_SEQ_IDX and lag > 0:
                seq_src = tl.load(seq_ptr + b * stride_seq_b + s_src, mask=valid, other=-2)
                valid = valid & (seq_src == seq_cur)
            if HAS_CONV_MASK:
                m_src = tl.load(cm_ptr + b * stride_cm_b + s_src, mask=valid, other=0) != 0
                valid = valid & m_src
            x_lag = tl.load(
                x_base + s_src[:, None] * stride_xs + c_offs[None, :],
                mask=valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(acc_ty)
            ddw_val = tl.sum(g_cur * x_lag, axis=1)
            tl.store(
                ddw_base + s_offs * (N_HEADS * K) + lag,
                ddw_val.to(ddw_ptr.dtype.element_ty),
                mask=s_mask,
            )


class _CompactDynamicShortConvFn(torch.autograd.Function):
    """Exact rank-compact ``DynamicShortConvolution`` saving ONLY ``(x, dyn_w)`` instead of unfolded 4-tap windows."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dyn_w: torch.Tensor,
        static_w: torch.Tensor,
        seq_idx: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        denom: float,
    ) -> torch.Tensor:
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        dw_c = dyn_w.contiguous()
        sw_c = static_w.contiguous()
        b_size, s_len, h_kv = x_c.shape
        n_heads, k_size = dw_c.shape[2], dw_c.shape[3]
        head_dim = h_kv // n_heads

        out = torch.empty((b_size, s_len, h_kv), device=x_c.device, dtype=x_c.dtype)
        has_seq = seq_idx is not None
        seq_c = seq_idx.contiguous() if has_seq else x_c
        has_cm = conv_mask is not None
        cm_c = conv_mask.contiguous() if has_cm else x_c

        block_s = 8
        block_d = max(16, triton.next_power_of_2(head_dim))
        acc_fp64 = x_c.dtype == torch.float64

        grid = (b_size, triton.cdiv(s_len, block_s), n_heads)
        _compact_dyn_short_conv_fwd_kernel[grid](
            x_c,
            dw_c,
            sw_c,
            seq_c,
            cm_c,
            out,
            b_size,
            s_len,
            x_c.stride(0),
            x_c.stride(1),
            dw_c.stride(0),
            dw_c.stride(1),
            dw_c.stride(2),
            sw_c.stride(0),
            seq_c.stride(0) if has_seq else 0,
            cm_c.stride(0) if has_cm else 0,
            denom,
            N_HEADS=n_heads,
            D=head_dim,
            K=k_size,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            HAS_SEQ_IDX=has_seq,
            HAS_CONV_MASK=has_cm,
            ACC_FP64=acc_fp64,
            num_warps=4,
        )
        empty = torch.empty(0, device=x_c.device)
        ctx.save_for_backward(x_c, dw_c, sw_c, seq_c if has_seq else empty, cm_c if has_cm else empty)
        ctx.meta = (
            b_size,
            s_len,
            h_kv,
            n_heads,
            head_dim,
            k_size,
            denom,
            block_s,
            block_d,
            has_seq,
            has_cm,
            acc_fp64,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx = ctx.needs_input_grad[0]
        need_ddw = ctx.needs_input_grad[1]
        if not (need_dx or need_ddw):
            return None, None, None, None, None, None
        x_c, dw_c, sw_c, seq_saved, cm_saved = ctx.saved_tensors
        b_size, s_len, h_kv, n_heads, head_dim, k_size, denom, block_s, block_d, has_seq, has_cm, acc_fp64 = ctx.meta
        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty((b_size, s_len, h_kv), device=x_c.device, dtype=x_c.dtype) if need_dx else x_c
        ddw = torch.empty((b_size, s_len, n_heads, k_size), device=dw_c.device, dtype=dw_c.dtype) if need_ddw else dw_c
        seq_c = seq_saved if has_seq else dy
        cm_c = cm_saved if has_cm else dy

        grid = (b_size, triton.cdiv(s_len, block_s), n_heads)
        _compact_dyn_short_conv_bwd_kernel[grid](
            x_c,
            dw_c,
            sw_c,
            dy,
            seq_c,
            cm_c,
            dx,
            ddw,
            b_size,
            s_len,
            x_c.stride(0),
            x_c.stride(1),
            dy.stride(0),
            dy.stride(1),
            dw_c.stride(0),
            dw_c.stride(1),
            dw_c.stride(2),
            sw_c.stride(0),
            seq_c.stride(0) if has_seq else 0,
            cm_c.stride(0) if has_cm else 0,
            denom,
            N_HEADS=n_heads,
            D=head_dim,
            K=k_size,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            HAS_SEQ_IDX=has_seq,
            HAS_CONV_MASK=has_cm,
            COMPUTE_DX=need_dx,
            COMPUTE_DDW=need_ddw,
            ACC_FP64=acc_fp64,
            num_warps=4,
        )
        return dx if need_dx else None, ddw if need_ddw else None, None, None, None, None


def apply_compact_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    seq_idx: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply exact rank-compact ``DynamicShortConvolution`` (saves only ``x`` and ``dynamic_weights``)."""
    k_size = dynamic_weights.shape[-1]
    denom = math.sqrt(2 * k_size + 1)
    return _CompactDynamicShortConvFn.apply(hidden_states, dynamic_weights, static_weight, seq_idx, conv_mask, denom)
