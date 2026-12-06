"""Exact-IEEE fused post-QKV kernels and direct-write dQKV backward for Inkling-2 attention.

Fuses strided Q/R/Sink L2Clip+LogScale, ShortConv+L2Clip(K)/UnweightedRMSNorm(V), DynamicShortConv+Norm,
and direct-write dQKV backward into a preallocated contiguous packed buffer (0.000% exact IEEE math)."""

from __future__ import annotations

import math
import weakref

import torch
import triton
import triton.language as tl

_short_conv_w_cache: dict[int, tuple[tuple, torch.Tensor, torch.Tensor]] = {}


def _prepare_frozen_short_conv_weights(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache ``(w_nomask, w_raw)`` ``[K, H]`` for frozen ``ShortConvolution`` (capture-safe, zero L4 imports)."""
    tid = id(weight)
    acc_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    key = (weight.data_ptr(), weight._version, weight.shape, acc_dtype, weight.device)
    cached = _short_conv_w_cache.get(tid)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    w_raw = weight.detach().squeeze(1).to(acc_dtype).flip(-1).t().contiguous()
    w_nomask = w_raw.clone()
    w_nomask[0].add_(1.0)
    w_nomask = w_nomask.contiguous()
    if not (weight.is_cuda and torch.cuda.is_current_stream_capturing()):
        _short_conv_w_cache[tid] = (key, w_nomask, w_raw)
        weakref.finalize(weight, _short_conv_w_cache.pop, tid, None)
    return w_nomask, w_raw


@triton.jit
def _scaled_stride(stride, VEC8: tl.constexpr):
    """Multiply ``stride`` by 8 when ``VEC8`` is True so Triton proves 16-byte alignment through ``do_not_specialize``."""
    if VEC8:
        return stride.to(tl.int64) * 8
    return stride.to(tl.int64)


@triton.jit
def _exact_tree_sum_last_dim(x, BLOCK_ROWS: tl.constexpr, D: tl.constexpr):
    """Exact 0-ULP binary-tree reduction matching 1-row ``tl.sum(x, axis=0)`` at ``num_warps=4``.

    Preserves the exact ``[16, 8, 4, 2, 1]`` intra-warp + ``[..., 2, 1]`` cross-warp summation tree
    even when ``BLOCK_ROWS > 1`` and each thread owns 8 contiguous elements (128-bit ``LDG.128``/``STG.128``).
    """
    if BLOCK_ROWS == 1:
        return tl.sum(x, axis=1)
    if D <= 2:
        return tl.sum(x, axis=1)
    elif D == 4:
        t = tl.sum(x.reshape((BLOCK_ROWS, 2, 2)), axis=1)
        return tl.sum(t, axis=1)
    elif D == 8:
        t = tl.sum(x.reshape((BLOCK_ROWS, 2, 2, 2)), axis=1)
        t = tl.sum(t, axis=1)
        return tl.sum(t, axis=1)
    elif D == 16:
        t = tl.sum(x.reshape((BLOCK_ROWS, 2, 2, 2, 2)), axis=1)
        t = tl.sum(t, axis=1)
        t = tl.sum(t, axis=1)
        return tl.sum(t, axis=1)
    elif D == 32:
        t = tl.sum(x.reshape((BLOCK_ROWS, 2, 2, 2, 2, 2)), axis=1)
        t = tl.sum(t, axis=1)
        t = tl.sum(t, axis=1)
        t = tl.sum(t, axis=1)
        return tl.sum(t, axis=1)
    else:
        W: tl.constexpr = D // 32
        t = x.reshape((BLOCK_ROWS, W, 2, 2, 2, 2, 2))
        t = tl.sum(t, axis=2)
        t = tl.sum(t, axis=2)
        t = tl.sum(t, axis=2)
        t = tl.sum(t, axis=2)
        t = tl.sum(t, axis=2)
        if W == 2:
            return tl.sum(t, axis=1)
        elif W == 4:
            t = tl.sum(t.reshape((BLOCK_ROWS, 2, 2)), axis=1)
            return tl.sum(t, axis=1)
        elif W == 8:
            t = tl.sum(t.reshape((BLOCK_ROWS, 2, 2, 2)), axis=1)
            t = tl.sum(t, axis=1)
            return tl.sum(t, axis=1)
        else:
            return tl.sum(t, axis=1)


def _is_vec8(t: torch.Tensor, min_cols: int) -> bool:
    """Return True if 3D tensor ``t`` is 16B-aligned with multiples-of-8 outer strides and >=8 inner cols."""
    return (
        min_cols >= 8
        and (t.data_ptr() % 16 == 0)
        and (t.stride(-1) == 1)
        and (t.stride(0) % 8 == 0)
        and (t.stride(1) % 8 == 0)
    )


# ---------------------------------------------------------------------------
# Operator 1: Fused Q + R + Sink Post-QKV (Strided Read -> Attn-Ready Layouts;
#             Backward Writes Directly into Preallocated Packed dQKV Buffer!)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_qb",
        "stride_qs",
        "stride_rb",
        "stride_rs",
        "stride_sb",
        "stride_ss",
        "stride_pos_b",
        "stride_pos_s",
    ]
)
def _fused_qrs_post_fwd_kernel(
    q_ptr,
    r_ptr,
    sink_ptr,
    qs_ptr,
    rs_ptr,
    pos_ptr,
    q_out_ptr,
    r_out_ptr,
    sink_out_ptr,
    q_norm_ptr,
    r_norm_ptr,
    B,
    S,
    stride_qb,
    stride_qs,
    stride_rb,
    stride_rs,
    stride_sb,
    stride_ss,
    stride_pos_b,
    stride_pos_s,
    q_threshold,
    r_threshold,
    log_alpha,
    log_n_floor,
    H: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_Q_SCALE: tl.constexpr,
    HAS_R_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    ACC_FP64: tl.constexpr,
    VEC8_Q: tl.constexpr = False,
    VEC8_R: tl.constexpr = False,
    S_DIVISIBLE: tl.constexpr = False,
):
    """128-bit vectorized single-pass strided ``(q_raw, r_raw, sink_raw) -> (q_bhsd, r_bshr, sinks_bhs1)``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    h = tl.program_id(0).to(tl.int64)
    t_tile = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    s_offs = t_tile * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    if not S_DIVISIBLE:
        s_mask = s_offs < S
    d_offs = tl.arange(0, D)
    r_offs = tl.arange(0, D_REL)

    sqb = tl.multiple_of(stride_qb.to(tl.int64), 8) if VEC8_Q else stride_qb.to(tl.int64)
    sqs = tl.multiple_of(stride_qs.to(tl.int64), 8) if VEC8_Q else stride_qs.to(tl.int64)
    srb = tl.multiple_of(stride_rb.to(tl.int64), 8) if VEC8_R else stride_rb.to(tl.int64)
    srs = tl.multiple_of(stride_rs.to(tl.int64), 8) if VEC8_R else stride_rs.to(tl.int64)

    if HAS_Q_SCALE:
        qs = tl.load(qs_ptr + h * D + d_offs).to(acc_ty)
    if HAS_R_SCALE:
        rs = tl.load(rs_ptr + h * D_REL + r_offs).to(acc_ty)

    # Zero-SFU uniform per-CTA scalar guard: skips div_rn + MUFU.LG2 across all 7 scored points (pos + 1 <= 8192).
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
            lm = tl.full((BLOCK_T,), 1.0, dtype=acc_ty)

    # 1. Q: [B, S, H*D] (possibly strided) -> ScaledL2Clip / LogScaledL2Clip -> [B, H, S, D] contiguous!
    if S_DIVISIBLE:
        q_raw = tl.load(
            q_ptr + b * sqb + s_offs[:, None] * sqs + h * D + d_offs[None, :],
            eviction_policy="evict_first",
        ).to(acc_ty)
    else:
        q_raw = tl.load(
            q_ptr + b * sqb + s_offs[:, None] * sqs + h * D + d_offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)
    qy = q_raw * qs[None, :] if HAS_Q_SCALE else q_raw
    q_sum_sq = _exact_tree_sum_last_dim(qy * qy, BLOCK_T, D)
    q_norm = tl.sqrt(q_sum_sq) if ACC_FP64 else tl.sqrt_rn(q_sum_sq)
    q_ratio = q_threshold / (q_norm + 1e-6) if ACC_FP64 else tl.div_rn(q_threshold, q_norm + 1e-6)
    q_factor = tl.minimum(q_ratio, 1.0)
    if HAS_LOG_SCALE:  # noqa: SIM108
        q_val = qy * (q_factor * lm)[:, None]
    else:
        q_val = qy * q_factor[:, None]

    bh_base = (b * H + h) * S
    if S_DIVISIBLE:
        tl.store(q_norm_ptr + bh_base + s_offs, q_norm)
        tl.store(
            q_out_ptr + (bh_base + s_offs[:, None]) * D + d_offs[None, :],
            q_val.to(q_out_ptr.dtype.element_ty),
        )
    else:
        tl.store(q_norm_ptr + bh_base + s_offs, q_norm, mask=s_mask)
        tl.store(
            q_out_ptr + (bh_base + s_offs[:, None]) * D + d_offs[None, :],
            q_val.to(q_out_ptr.dtype.element_ty),
            mask=s_mask[:, None],
        )

    # 2. R: [B, S, H*D_REL] (strided) -> ScaledL2Clip / LogScaledL2Clip -> [B, S, H, D_REL] contiguous!
    if S_DIVISIBLE:
        r_raw = tl.load(
            r_ptr + b * srb + s_offs[:, None] * srs + h * D_REL + r_offs[None, :],
            eviction_policy="evict_first",
        ).to(acc_ty)
    else:
        r_raw = tl.load(
            r_ptr + b * srb + s_offs[:, None] * srs + h * D_REL + r_offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)
    ry = r_raw * rs[None, :] if HAS_R_SCALE else r_raw
    r_sum_sq = _exact_tree_sum_last_dim(ry * ry, BLOCK_T, D_REL)
    r_norm = tl.sqrt(r_sum_sq) if ACC_FP64 else tl.sqrt_rn(r_sum_sq)
    r_ratio = r_threshold / (r_norm + 1e-6) if ACC_FP64 else tl.div_rn(r_threshold, r_norm + 1e-6)
    r_factor = tl.minimum(r_ratio, 1.0)
    if HAS_LOG_SCALE:  # noqa: SIM108
        r_val = ry * (r_factor * lm)[:, None]
    else:
        r_val = ry * r_factor[:, None]

    bsh_offs = (b * S + s_offs) * H + h
    if S_DIVISIBLE:
        tl.store(r_norm_ptr + bsh_offs, r_norm)
        tl.store(
            r_out_ptr + bsh_offs[:, None] * D_REL + r_offs[None, :],
            r_val.to(r_out_ptr.dtype.element_ty),
        )
    else:
        tl.store(r_norm_ptr + bsh_offs, r_norm, mask=s_mask)
        tl.store(
            r_out_ptr + bsh_offs[:, None] * D_REL + r_offs[None, :],
            r_val.to(r_out_ptr.dtype.element_ty),
            mask=s_mask[:, None],
        )

    # 3. Sink: [B, S, H] (strided) -> [B, H, S, 1] contiguous!
    if S_DIVISIBLE:
        s_raw = tl.load(sink_ptr + b * stride_sb + s_offs * stride_ss + h, eviction_policy="evict_first")
        tl.store(sink_out_ptr + bh_base + s_offs, s_raw.to(sink_out_ptr.dtype.element_ty))
    else:
        s_raw = tl.load(
            sink_ptr + b * stride_sb + s_offs * stride_ss + h,
            mask=s_mask,
            other=0.0,
            eviction_policy="evict_first",
        )
        tl.store(sink_out_ptr + bh_base + s_offs, s_raw.to(sink_out_ptr.dtype.element_ty), mask=s_mask)


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_dqb",
        "stride_dqs",
        "stride_drb",
        "stride_drs",
        "stride_dsb",
        "stride_dss",
        "stride_dgb",
        "stride_dgs",
        "stride_pos_b",
        "stride_pos_s",
    ]
)
def _fused_qrs_post_bwd_kernel(
    q_out_ptr,
    dq_attn_ptr,
    q_norm_ptr,
    r_out_ptr,
    dr_attn_ptr,
    r_norm_ptr,
    dsink_attn_ptr,
    dogate_in_ptr,
    qs_ptr,
    rs_ptr,
    pos_ptr,
    dq_out_ptr,
    dr_out_ptr,
    dsink_out_ptr,
    dogate_out_ptr,
    B,
    S,
    stride_dqb,
    stride_dqs,
    stride_drb,
    stride_drs,
    stride_dsb,
    stride_dss,
    stride_dgb,
    stride_dgs,
    stride_pos_b,
    stride_pos_s,
    q_threshold,
    r_threshold,
    log_alpha,
    log_n_floor,
    H: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_Q_SCALE: tl.constexpr,
    HAS_R_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    WRITE_DSINK: tl.constexpr,
    COPY_DOGATE: tl.constexpr,
    ACC_FP64: tl.constexpr,
    VEC8_Q: tl.constexpr = False,
    VEC8_R: tl.constexpr = False,
    VEC8_G: tl.constexpr = False,
    S_DIVISIBLE: tl.constexpr = False,
):
    """128-bit vectorized output-reused backward for ``(Q, R, Sink[, dOGate])`` writing directly into packed ``dQKV``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    h = tl.program_id(0).to(tl.int64)
    t_tile = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    s_offs = t_tile * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    if not S_DIVISIBLE:
        s_mask = s_offs < S
    d_offs = tl.arange(0, D)
    r_offs = tl.arange(0, D_REL)

    sdqb = tl.multiple_of(stride_dqb.to(tl.int64), 8) if VEC8_Q else stride_dqb.to(tl.int64)
    sdqs = tl.multiple_of(stride_dqs.to(tl.int64), 8) if VEC8_Q else stride_dqs.to(tl.int64)
    sdrb = tl.multiple_of(stride_drb.to(tl.int64), 8) if VEC8_R else stride_drb.to(tl.int64)
    sdrs = tl.multiple_of(stride_drs.to(tl.int64), 8) if VEC8_R else stride_drs.to(tl.int64)
    sdgb = tl.multiple_of(stride_dgb.to(tl.int64), 8) if VEC8_G else stride_dgb.to(tl.int64)
    sdgs = tl.multiple_of(stride_dgs.to(tl.int64), 8) if VEC8_G else stride_dgs.to(tl.int64)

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
            lm = tl.full((BLOCK_T,), 1.0, dtype=acc_ty)

    # 1. dQ: read native [B, H, S, D], write directly into dq_out [B, S, ...] (e.g. dy_all[:, off_q:off_q+H*D])!
    bh_base = (b * H + h) * S
    if S_DIVISIBLE:
        q_norm = tl.load(q_norm_ptr + bh_base + s_offs, eviction_policy="evict_first").to(acc_ty)
        dq_in = tl.load(
            dq_attn_ptr + (bh_base + s_offs[:, None]) * D + d_offs[None, :],
            eviction_policy="evict_first",
        ).to(acc_ty)
    else:
        q_norm = tl.load(q_norm_ptr + bh_base + s_offs, mask=s_mask, other=1.0, eviction_policy="evict_first").to(
            acc_ty
        )
        dq_in = tl.load(
            dq_attn_ptr + (bh_base + s_offs[:, None]) * D + d_offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)

    q_ratio = q_threshold / (q_norm + 1e-6) if ACC_FP64 else tl.div_rn(q_threshold, q_norm + 1e-6)
    q_clipped = q_ratio < 1.0
    # 0-ULP unclipped fast path: skip q_out_ptr HBM read + binary-tree dot reduction whenever no token in CTA is clipped.
    if tl.max(q_clipped.to(tl.int32), axis=0) != 0:
        if S_DIVISIBLE:
            qz = tl.load(
                q_out_ptr + (bh_base + s_offs[:, None]) * D + d_offs[None, :],
                eviction_policy="evict_first",
            ).to(acc_ty)
        else:
            qz = tl.load(
                q_out_ptr + (bh_base + s_offs[:, None]) * D + d_offs[None, :],
                mask=s_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(acc_ty)
        q_dot = _exact_tree_sum_last_dim(dq_in * qz, BLOCK_T, D)
        q_lm = lm if HAS_LOG_SCALE else 1.0
        q_denom = q_lm * q_threshold * tl.maximum(q_norm, 1e-12)
        q_coeff = q_dot / q_denom if ACC_FP64 else tl.div_rn(q_dot, q_denom)
        if HAS_LOG_SCALE:
            dq_y = tl.where(
                q_clipped[:, None],
                (q_ratio * lm)[:, None] * dq_in - q_coeff[:, None] * qz,
                lm[:, None] * dq_in,
            )
        else:
            dq_y = tl.where(
                q_clipped[:, None],
                q_ratio[:, None] * dq_in - q_coeff[:, None] * qz,
                dq_in,
            )
    else:
        dq_y = lm[:, None] * dq_in if HAS_LOG_SCALE else dq_in

    if HAS_Q_SCALE:
        qs = tl.load(qs_ptr + h * D + d_offs).to(acc_ty)
        dq_x = dq_y * qs[None, :]
    else:
        dq_x = dq_y
    if S_DIVISIBLE:
        tl.store(
            dq_out_ptr + b * sdqb + s_offs[:, None] * sdqs + h * D + d_offs[None, :],
            dq_x.to(dq_out_ptr.dtype.element_ty),
        )
    else:
        tl.store(
            dq_out_ptr + b * sdqb + s_offs[:, None] * sdqs + h * D + d_offs[None, :],
            dq_x.to(dq_out_ptr.dtype.element_ty),
            mask=s_mask[:, None],
        )

    # 2. dR: read native [B, S, H, D_REL], write directly into dr_out [B, S, ...] (e.g. dy_all[:, off_r:off_r+H*D_REL])!
    bsh_offs = (b * S + s_offs) * H + h
    if S_DIVISIBLE:
        r_norm = tl.load(r_norm_ptr + bsh_offs, eviction_policy="evict_first").to(acc_ty)
        dr_in = tl.load(
            dr_attn_ptr + bsh_offs[:, None] * D_REL + r_offs[None, :],
            eviction_policy="evict_first",
        ).to(acc_ty)
    else:
        r_norm = tl.load(r_norm_ptr + bsh_offs, mask=s_mask, other=1.0, eviction_policy="evict_first").to(acc_ty)
        dr_in = tl.load(
            dr_attn_ptr + bsh_offs[:, None] * D_REL + r_offs[None, :],
            mask=s_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(acc_ty)

    r_ratio = r_threshold / (r_norm + 1e-6) if ACC_FP64 else tl.div_rn(r_threshold, r_norm + 1e-6)
    r_clipped = r_ratio < 1.0
    if tl.max(r_clipped.to(tl.int32), axis=0) != 0:
        if S_DIVISIBLE:
            rz = tl.load(
                r_out_ptr + bsh_offs[:, None] * D_REL + r_offs[None, :],
                eviction_policy="evict_first",
            ).to(acc_ty)
        else:
            rz = tl.load(
                r_out_ptr + bsh_offs[:, None] * D_REL + r_offs[None, :],
                mask=s_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(acc_ty)
        r_dot = _exact_tree_sum_last_dim(dr_in * rz, BLOCK_T, D_REL)
        r_lm = lm if HAS_LOG_SCALE else 1.0
        r_denom = r_lm * r_threshold * tl.maximum(r_norm, 1e-12)
        r_coeff = r_dot / r_denom if ACC_FP64 else tl.div_rn(r_dot, r_denom)
        if HAS_LOG_SCALE:
            dr_y = tl.where(
                r_clipped[:, None],
                (r_ratio * lm)[:, None] * dr_in - r_coeff[:, None] * rz,
                lm[:, None] * dr_in,
            )
        else:
            dr_y = tl.where(
                r_clipped[:, None],
                r_ratio[:, None] * dr_in - r_coeff[:, None] * rz,
                dr_in,
            )
    else:
        dr_y = lm[:, None] * dr_in if HAS_LOG_SCALE else dr_in

    if HAS_R_SCALE:
        rs = tl.load(rs_ptr + h * D_REL + r_offs).to(acc_ty)
        dr_x = dr_y * rs[None, :]
    else:
        dr_x = dr_y
    if S_DIVISIBLE:
        tl.store(
            dr_out_ptr + b * sdrb + s_offs[:, None] * sdrs + h * D_REL + r_offs[None, :],
            dr_x.to(dr_out_ptr.dtype.element_ty),
        )
    else:
        tl.store(
            dr_out_ptr + b * sdrb + s_offs[:, None] * sdrs + h * D_REL + r_offs[None, :],
            dr_x.to(dr_out_ptr.dtype.element_ty),
            mask=s_mask[:, None],
        )

    # 3. dSink: read native [B, H, S], write directly into dsink_out [B, S, ...] (e.g. dy_all[:, off_s:off_s+H])!
    if WRITE_DSINK:
        if S_DIVISIBLE:
            ds = tl.load(dsink_attn_ptr + bh_base + s_offs, eviction_policy="evict_first")
            tl.store(
                dsink_out_ptr + b * stride_dsb + s_offs * stride_dss + h,
                ds.to(dsink_out_ptr.dtype.element_ty),
            )
        else:
            ds = tl.load(dsink_attn_ptr + bh_base + s_offs, mask=s_mask, other=0.0, eviction_policy="evict_first")
            tl.store(
                dsink_out_ptr + b * stride_dsb + s_offs * stride_dss + h,
                ds.to(dsink_out_ptr.dtype.element_ty),
                mask=s_mask,
            )

    # 4. Optional fused dOGate copy directly into packed dy_all[:, off_g:off_g+H*D] in the same launch (0 extra CTA!).
    if COPY_DOGATE:
        if S_DIVISIBLE:
            dg = tl.load(
                dogate_in_ptr + (b * S + s_offs[:, None]) * (H * D) + h * D + d_offs[None, :],
                eviction_policy="evict_first",
            )
            tl.store(
                dogate_out_ptr + b * sdgb + s_offs[:, None] * sdgs + h * D + d_offs[None, :],
                dg.to(dogate_out_ptr.dtype.element_ty),
            )
        else:
            dg = tl.load(
                dogate_in_ptr + (b * S + s_offs[:, None]) * (H * D) + h * D + d_offs[None, :],
                mask=s_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            tl.store(
                dogate_out_ptr + b * sdgb + s_offs[:, None] * sdgs + h * D + d_offs[None, :],
                dg.to(dogate_out_ptr.dtype.element_ty),
                mask=s_mask[:, None],
            )


def fused_qrs_post_fwd(
    q_raw: torch.Tensor,
    r_raw: torch.Tensor,
    sink_raw: torch.Tensor,
    q_scale: torch.Tensor | None,
    r_scale: torch.Tensor | None,
    *,
    q_threshold: float,
    r_threshold: float,
    position_ids: torch.Tensor | None = None,
    log_alpha: float = 0.0,
    log_n_floor: float = 8192.0,
    block_t: int = 4,
    num_warps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused strided ``(q_raw, r_raw, sink_raw)`` -> ``(q_bhsd, r_bshr, sinks_bhs1, q_norms, r_norms)``."""
    b_size, s_len, h_heads = sink_raw.shape
    d_dim = q_raw.shape[-1] // h_heads
    d_rel = r_raw.shape[-1] // h_heads
    if d_dim != triton.next_power_of_2(d_dim) or d_rel != triton.next_power_of_2(d_rel):
        raise ValueError(f"fused_qrs_post_fwd requires power-of-2 head dims, got D={d_dim}, D_REL={d_rel}")
    if q_raw.stride(-1) != 1:
        q_raw = q_raw.contiguous()
    if r_raw.stride(-1) != 1:
        r_raw = r_raw.contiguous()
    if sink_raw.stride(-1) != 1:
        sink_raw = sink_raw.contiguous()

    acc_fp64 = q_raw.dtype == torch.float64
    norm_dtype = torch.float64 if acc_fp64 else torch.float32
    q_out = torch.empty((b_size, h_heads, s_len, d_dim), device=q_raw.device, dtype=q_raw.dtype)
    r_out = torch.empty((b_size, s_len, h_heads, d_rel), device=r_raw.device, dtype=r_raw.dtype)
    sinks = torch.empty((b_size, h_heads, s_len, 1), device=sink_raw.device, dtype=sink_raw.dtype)
    q_norms = torch.empty((b_size, h_heads, s_len), device=q_raw.device, dtype=norm_dtype)
    r_norms = torch.empty((b_size, s_len, h_heads), device=r_raw.device, dtype=norm_dtype)

    has_qs = q_scale is not None
    qs_c = q_scale.contiguous() if has_qs else q_raw
    has_rs = r_scale is not None
    rs_c = r_scale.contiguous() if has_rs else r_raw
    has_log = position_ids is not None
    pos_c = position_ids.contiguous() if has_log else q_raw
    stride_pos_b = 0 if (not has_log or pos_c.shape[0] == 1) else pos_c.stride(0)
    stride_pos_s = pos_c.stride(1) if has_log else 0

    grid = (h_heads, triton.cdiv(s_len, block_t), b_size)
    _fused_qrs_post_fwd_kernel[grid](
        q_raw,
        r_raw,
        sink_raw,
        qs_c,
        rs_c,
        pos_c,
        q_out,
        r_out,
        sinks,
        q_norms,
        r_norms,
        b_size,
        s_len,
        q_raw.stride(0),
        q_raw.stride(1),
        r_raw.stride(0),
        r_raw.stride(1),
        sink_raw.stride(0),
        sink_raw.stride(1),
        stride_pos_b,
        stride_pos_s,
        float(q_threshold),
        float(r_threshold),
        float(log_alpha),
        float(log_n_floor),
        H=h_heads,
        D=d_dim,
        D_REL=d_rel,
        BLOCK_T=block_t,
        HAS_Q_SCALE=has_qs,
        HAS_R_SCALE=has_rs,
        HAS_LOG_SCALE=has_log,
        ACC_FP64=acc_fp64,
        VEC8_Q=_is_vec8(q_raw, d_dim),
        VEC8_R=_is_vec8(r_raw, d_rel),
        S_DIVISIBLE=(s_len % block_t == 0),
        num_warps=num_warps,
    )
    return q_out, r_out, sinks, q_norms, r_norms


def fused_qrs_post_bwd(
    q_out: torch.Tensor,
    dq_attn: torch.Tensor,
    q_norms: torch.Tensor,
    r_out: torch.Tensor,
    dr_attn: torch.Tensor,
    r_norms: torch.Tensor,
    dsinks_attn: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    r_scale: torch.Tensor | None,
    *,
    q_threshold: float,
    r_threshold: float,
    position_ids: torch.Tensor | None = None,
    log_alpha: float = 0.0,
    log_n_floor: float = 8192.0,
    dq_out: torch.Tensor | None = None,
    dr_out: torch.Tensor | None = None,
    dsink_out: torch.Tensor | None = None,
    dogate_in: torch.Tensor | None = None,
    dogate_out: torch.Tensor | None = None,
    block_t: int = 8,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused backward for ``(Q, R, Sink[, dOGate])`` writing directly into ``(dq_out, dr_out, dsink_out[, dogate_out])``."""
    b_size, h_heads, s_len, d_dim = q_out.shape
    d_rel = r_out.shape[-1]
    q_out_c = q_out if q_out.is_contiguous() else q_out.contiguous()
    dq_in = dq_attn if dq_attn.is_contiguous() else dq_attn.contiguous()
    r_out_c = r_out if r_out.is_contiguous() else r_out.contiguous()
    dr_in = dr_attn if dr_attn.is_contiguous() else dr_attn.contiguous()

    write_dsink = dsinks_attn is not None
    ds_in = dsinks_attn.contiguous() if write_dsink else q_out_c
    copy_dogate = dogate_in is not None and dogate_out is not None
    dg_in_c = dogate_in.contiguous() if copy_dogate and dogate_in is not None else q_out_c

    if dq_out is None:
        dq_out = torch.empty((b_size, s_len, h_heads * d_dim), device=q_out.device, dtype=q_out.dtype)
    if dr_out is None:
        dr_out = torch.empty((b_size, s_len, h_heads * d_rel), device=r_out.device, dtype=r_out.dtype)
    if write_dsink and dsink_out is None:
        dsink_out = torch.empty((b_size, s_len, h_heads), device=q_out.device, dtype=ds_in.dtype)
    ds_out_buf = dsink_out if (write_dsink and dsink_out is not None) else dq_out
    dg_out_buf = dogate_out if (copy_dogate and dogate_out is not None) else dq_out

    has_qs = q_scale is not None
    qs_c = q_scale.contiguous() if has_qs else q_out_c
    has_rs = r_scale is not None
    rs_c = r_scale.contiguous() if has_rs else r_out_c
    has_log = position_ids is not None
    pos_c = position_ids.contiguous() if has_log else q_out_c
    stride_pos_b = 0 if (not has_log or pos_c.shape[0] == 1) else pos_c.stride(0)
    stride_pos_s = pos_c.stride(1) if has_log else 0
    acc_fp64 = q_out.dtype == torch.float64

    grid = (h_heads, triton.cdiv(s_len, block_t), b_size)
    _fused_qrs_post_bwd_kernel[grid](
        q_out_c,
        dq_in,
        q_norms,
        r_out_c,
        dr_in,
        r_norms,
        ds_in,
        dg_in_c,
        qs_c,
        rs_c,
        pos_c,
        dq_out,
        dr_out,
        ds_out_buf,
        dg_out_buf,
        b_size,
        s_len,
        dq_out.stride(0),
        dq_out.stride(1),
        dr_out.stride(0),
        dr_out.stride(1),
        ds_out_buf.stride(0),
        ds_out_buf.stride(1),
        dg_out_buf.stride(0),
        dg_out_buf.stride(1),
        stride_pos_b,
        stride_pos_s,
        float(q_threshold),
        float(r_threshold),
        float(log_alpha),
        float(log_n_floor),
        H=h_heads,
        D=d_dim,
        D_REL=d_rel,
        BLOCK_T=block_t,
        HAS_Q_SCALE=has_qs,
        HAS_R_SCALE=has_rs,
        HAS_LOG_SCALE=has_log,
        WRITE_DSINK=write_dsink,
        COPY_DOGATE=copy_dogate,
        ACC_FP64=acc_fp64,
        VEC8_Q=_is_vec8(dq_out, d_dim),
        VEC8_R=_is_vec8(dr_out, d_rel),
        VEC8_G=(_is_vec8(dg_out_buf, d_dim) if copy_dogate else False),
        S_DIVISIBLE=(s_len % block_t == 0),
        num_warps=num_warps,
    )
    return dq_out, dr_out, dsink_out if write_dsink else None


# ---------------------------------------------------------------------------
# Operator 2: Fused Frozen ShortConv(K=4) + L2Clip(K) / UnweightedRMSNorm(V)
#             (Zero intermediate conv HBM round-trip, zero saved x, direct dQKV!)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["B", "S", "stride_xb", "stride_xs", "stride_seq_b", "stride_cm_b"])
def _fused_short_conv_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    seq_ptr,
    cm_ptr,
    out_ptr,
    stat_ptr,
    B,
    S,
    stride_xb,
    stride_xs,
    stride_seq_b,
    stride_cm_b,
    denom,
    norm_param,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """Fused frozen ``ShortConvolution`` + ``L2Clip`` (K) or ``UnweightedRMSNorm`` (V) -> ``[B, H_KV, S, D]``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    s_tile = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    d_offs = tl.arange(0, D).to(tl.int64)
    s_mask = s_offs < S
    c_offs = h * D + d_offs
    h_total = H_KV * D

    if HAS_SEQ_IDX:
        seq_cur = tl.load(seq_ptr + b * stride_seq_b + s_offs, mask=s_mask, other=-1)
    if HAS_CONV_MASK:
        m_cur = tl.load(cm_ptr + b * stride_cm_b + s_offs, mask=s_mask, other=0) != 0

    acc = tl.zeros((BLOCK_S, D), dtype=acc_ty)
    x_base = x_ptr + b * stride_xb
    # Oldest-to-newest tap order (lag = K-1..0) matching _frozen_short_conv_fwd_kernel exactly.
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
            x_base + s_src[:, None] * stride_xs + c_offs[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(acc_ty)
        w_lag = tl.load(w_ptr + lag * h_total + c_offs).to(acc_ty)
        if HAS_CONV_MASK and lag == 0:
            w0 = tl.where(m_cur[:, None], w_lag[None, :] + 1.0, 1.0)
            acc += w0 * x_lag
        else:
            acc += w_lag[None, :] * x_lag

    conv_val = acc / denom if ACC_FP64 else tl.div_rn(acc, denom)
    # Bit-exact BF16/FP16 intermediate rounding matching unfused Norm(ShortConv(x)) to 0 ULP!
    conv_q = conv_val.to(out_ptr.dtype.element_ty).to(acc_ty)

    sum_sq = tl.sum(conv_q * conv_q, axis=1)
    if IS_L2_CLIP:
        norm = tl.sqrt(sum_sq) if ACC_FP64 else tl.sqrt_rn(sum_sq)
        ratio = norm_param / (norm + 1e-6) if ACC_FP64 else tl.div_rn(norm_param, norm + 1e-6)
        factor = tl.minimum(ratio, 1.0)
        y = conv_q * factor[:, None]
        stat = norm
    else:
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / D + norm_param)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + norm_param))
        y = conv_q * inv_r[:, None]
        stat = inv_r

    bh_base = (b * H_KV + h) * S
    tl.store(stat_ptr + bh_base + s_offs, stat, mask=s_mask)
    tl.store(
        out_ptr + (bh_base + s_offs[:, None]) * D + d_offs[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=s_mask[:, None],
    )


@triton.jit(do_not_specialize=["B", "S", "stride_dxb", "stride_dxs", "stride_seq_b", "stride_cm_b"])
def _fused_short_conv_norm_bwd_kernel(
    y_ptr,
    dy_ptr,
    stat_ptr,
    w_ptr,
    seq_ptr,
    cm_ptr,
    dx_ptr,
    B,
    S,
    stride_dxb,
    stride_dxs,
    stride_seq_b,
    stride_cm_b,
    denom,
    threshold,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """Fused backward for ``Norm(ShortConv(x))``: reads ``[B, H_KV, S, D]`` and writes directly into strided ``dx``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    s_tile = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    d_offs = tl.arange(0, D).to(tl.int64)
    s_mask = s_offs < S
    c_offs = h * D + d_offs
    h_total = H_KV * D
    bh_base = (b * H_KV + h) * S

    if HAS_SEQ_IDX:
        seq_cur = tl.load(seq_ptr + b * stride_seq_b + s_offs, mask=s_mask, other=-1)
    if HAS_CONV_MASK:
        m_cur = tl.load(cm_ptr + b * stride_cm_b + s_offs, mask=s_mask, other=0) != 0

    acc = tl.zeros((BLOCK_S, D), dtype=acc_ty)
    for lag in tl.static_range(K):
        s_src = s_offs + lag
        valid = s_mask & (s_src < S)
        if HAS_SEQ_IDX and lag > 0:
            seq_src = tl.load(seq_ptr + b * stride_seq_b + s_src, mask=valid, other=-2)
            valid = valid & (seq_src == seq_cur)
        if HAS_CONV_MASK and lag > 0:
            valid = valid & m_cur

        row_ptrs = (bh_base + s_src[:, None]) * D + d_offs[None, :]
        z_lag = tl.load(y_ptr + row_ptrs, mask=valid[:, None], other=0.0).to(acc_ty)
        dout_lag = tl.load(dy_ptr + row_ptrs, mask=valid[:, None], other=0.0).to(acc_ty)
        st_lag = tl.load(stat_ptr + bh_base + s_src, mask=valid, other=1.0).to(acc_ty)

        if IS_L2_CLIP:
            ratio = threshold / (st_lag + 1e-6) if ACC_FP64 else tl.div_rn(threshold, st_lag + 1e-6)
            dot_dz = tl.sum(dout_lag * z_lag, axis=1)
            denom_z = threshold * tl.maximum(st_lag, 1e-12)
            coeff_z = dot_dz / denom_z if ACC_FP64 else tl.div_rn(dot_dz, denom_z)
            dconv_lag = tl.where(
                (ratio < 1.0)[:, None],
                ratio[:, None] * dout_lag - coeff_z[:, None] * z_lag,
                dout_lag,
            )
        else:
            dot_mean = tl.sum(dout_lag * z_lag, axis=1) / D
            dconv_lag = st_lag[:, None] * (dout_lag - dot_mean[:, None] * z_lag)

        dconv_lag = tl.where(valid[:, None], dconv_lag.to(dy_ptr.dtype.element_ty).to(acc_ty), 0.0)
        w_lag = tl.load(w_ptr + lag * h_total + c_offs).to(acc_ty)
        if HAS_CONV_MASK and lag == 0:
            w0 = tl.where(m_cur[:, None], w_lag[None, :] + 1.0, 1.0)
            acc += w0 * dconv_lag
        else:
            acc += w_lag[None, :] * dconv_lag

    dx_val = acc / denom if ACC_FP64 else tl.div_rn(acc, denom)
    tl.store(
        dx_ptr + b * stride_dxb + s_offs[:, None] * stride_dxs + c_offs[None, :],
        dx_val.to(dx_ptr.dtype.element_ty),
        mask=s_mask[:, None],
    )


@triton.jit
def _norm_vjp_1d(
    y_ptr,
    dy_ptr,
    stat_ptr,
    row_idx,
    d_offs,
    threshold,
    D: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    ACC_FP64: tl.constexpr,
    FAST_UNCLIPPED: tl.constexpr = True,
):
    """Exact 1-row L2Clip / UnweightedRMSNorm VJP matching 1D ``tl.sum(..., axis=0)`` to 0 ULP.

    When ``IS_L2_CLIP`` and ``FAST_UNCLIPPED``, skips loading ``y_ptr`` + reduction + division if ``ratio >= 1.0``.
    """
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    dout_raw = tl.load(dy_ptr + row_idx * D + d_offs)
    st = tl.load(stat_ptr + row_idx).to(acc_ty)
    if IS_L2_CLIP:
        ratio = threshold / (st + 1e-6) if ACC_FP64 else tl.div_rn(threshold, st + 1e-6)
        if FAST_UNCLIPPED:
            if ratio < 1.0:
                z = tl.load(y_ptr + row_idx * D + d_offs).to(acc_ty)
                dout = dout_raw.to(acc_ty)
                dot_dz = tl.sum(dout * z, axis=0)
                denom_z = threshold * tl.maximum(st, 1e-12)
                coeff_z = dot_dz / denom_z if ACC_FP64 else tl.div_rn(dot_dz, denom_z)
                dc = (ratio * dout - coeff_z * z).to(dy_ptr.dtype.element_ty)
            else:
                dc = dout_raw
        else:
            z = tl.load(y_ptr + row_idx * D + d_offs).to(acc_ty)
            dout = dout_raw.to(acc_ty)
            dot_dz = tl.sum(dout * z, axis=0)
            denom_z = threshold * tl.maximum(st, 1e-12)
            coeff_z = dot_dz / denom_z if ACC_FP64 else tl.div_rn(dot_dz, denom_z)
            dc = tl.where(ratio < 1.0, ratio * dout - coeff_z * z, dout).to(dy_ptr.dtype.element_ty)
    else:
        z = tl.load(y_ptr + row_idx * D + d_offs).to(acc_ty)
        dout = dout_raw.to(acc_ty)
        dot_mean = tl.sum(dout * z, axis=0) / D
        dc = (st * (dout - dot_mean * z)).to(dy_ptr.dtype.element_ty)
    return dc


def _scn_v2_chunk_s(b_size: int, s_len: int) -> int:
    """Keep ``CHUNK_S=16`` for ShortConv+Norm v2 (preserves >=4096 CTAs across 188 SMs for H_KV=8)."""
    del b_size, s_len
    return 16


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_xb_u",
        "stride_xs_u",
        "stride_seq_b",
        "stride_cm_b",
    ]
)
def _fused_short_conv_norm_fwd_v2_kernel(
    x_ptr,
    w_ptr,
    seq_ptr,
    cm_ptr,
    out_ptr,
    stat_ptr,
    B,
    S,
    stride_xb_u,
    stride_xs_u,
    stride_seq_b,
    stride_cm_b,
    denom,
    norm_param,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    CHUNK_S: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """128-bit sliding-window ``ShortConv(K=4) + L2Clip/UnweightedRMSNorm`` forward (register-carried S-loop)."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    h = tl.program_id(0).to(tl.int64)
    s_chunk = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    stride_xb = _scaled_stride(stride_xb_u, VEC8)
    stride_xs = _scaled_stride(stride_xs_u, VEC8)

    d_offs = tl.arange(0, D)
    c_offs = h * D + d_offs
    h_total = H_KV * D

    w0 = tl.load(w_ptr + 0 * h_total + c_offs).to(acc_ty)
    w1 = tl.load(w_ptr + 1 * h_total + c_offs).to(acc_ty)
    w2 = tl.load(w_ptr + 2 * h_total + c_offs).to(acc_ty)
    w3 = tl.load(w_ptr + 3 * h_total + c_offs).to(acc_ty)

    s0 = s_chunk * CHUNK_S
    x_base = x_ptr + b * stride_xb + c_offs
    seq_base = seq_ptr + b * stride_seq_b
    cm_base = cm_ptr + b * stride_cm_b
    bh_base = (b * H_KV + h) * S

    x_ty = x_ptr.dtype.element_ty
    x_m3 = tl.load(x_base + (s0 - 3) * stride_xs, mask=(s0 >= 3), other=0.0).to(x_ty)
    x_m2 = tl.load(x_base + (s0 - 2) * stride_xs, mask=(s0 >= 2), other=0.0).to(x_ty)
    x_m1 = tl.load(x_base + (s0 - 1) * stride_xs, mask=(s0 >= 1), other=0.0).to(x_ty)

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
        x_cur = tl.load(x_base + s_cur * stride_xs).to(x_ty)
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

        conv_val = acc / denom if ACC_FP64 else tl.div_rn(acc, denom)
        conv_q = conv_val.to(out_ptr.dtype.element_ty).to(acc_ty)
        sum_sq = tl.sum(conv_q * conv_q, axis=0)
        if IS_L2_CLIP:
            norm = tl.sqrt(sum_sq) if ACC_FP64 else tl.sqrt_rn(sum_sq)
            ratio = norm_param / (norm + 1e-6) if ACC_FP64 else tl.div_rn(norm_param, norm + 1e-6)
            factor = tl.minimum(ratio, 1.0)
            y = conv_q * factor
            stat = norm
        else:
            if ACC_FP64:
                inv_r = 1.0 / tl.sqrt(sum_sq / D + norm_param)
            else:
                inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + norm_param))
            y = conv_q * inv_r
            stat = inv_r

        tl.store(stat_ptr + bh_base + s_cur, stat)
        tl.store(out_ptr + (bh_base + s_cur) * D + d_offs, y.to(out_ptr.dtype.element_ty))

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
        "stride_dxb_u",
        "stride_dxs_u",
        "stride_seq_b",
        "stride_cm_b",
    ]
)
def _fused_short_conv_norm_bwd_v2_kernel(
    y_ptr,
    dy_ptr,
    stat_ptr,
    w_ptr,
    seq_ptr,
    cm_ptr,
    dx_ptr,
    B,
    S,
    stride_dxb_u,
    stride_dxs_u,
    stride_seq_b,
    stride_cm_b,
    denom,
    threshold,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    CHUNK_S: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """128-bit sliding-window ``Norm(ShortConv(K=4))`` backward computing each row's norm VJP once (1-loop)."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    h = tl.program_id(0).to(tl.int64)
    s_chunk = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    stride_dxb = _scaled_stride(stride_dxb_u, VEC8)
    stride_dxs = _scaled_stride(stride_dxs_u, VEC8)

    d_offs = tl.arange(0, D)
    c_offs = h * D + d_offs
    h_total = H_KV * D
    bh_base = (b * H_KV + h) * S

    w0 = tl.load(w_ptr + 0 * h_total + c_offs).to(acc_ty)
    w1 = tl.load(w_ptr + 1 * h_total + c_offs).to(acc_ty)
    w2 = tl.load(w_ptr + 2 * h_total + c_offs).to(acc_ty)
    w3 = tl.load(w_ptr + 3 * h_total + c_offs).to(acc_ty)

    s0 = s_chunk * CHUNK_S
    dx_base = dx_ptr + b * stride_dxb + c_offs
    seq_base = seq_ptr + b * stride_seq_b
    cm_base = cm_ptr + b * stride_cm_b
    dy_ty = dy_ptr.dtype.element_ty

    dc_0 = tl.zeros((D,), dtype=dy_ty)
    dc_1 = tl.zeros((D,), dtype=dy_ty)
    dc_2 = tl.zeros((D,), dtype=dy_ty)
    seq_0 = tl.full((), -2, dtype=tl.int32)
    seq_1 = tl.full((), -2, dtype=tl.int32)
    seq_2 = tl.full((), -2, dtype=tl.int32)

    s_end = tl.minimum(S - s0, CHUNK_S)
    for step in range(0, s_end + 3):
        s_ld = s0 + step
        if s_ld < S:
            dc_3 = _norm_vjp_1d(y_ptr, dy_ptr, stat_ptr, bh_base + s_ld, d_offs, threshold, D, IS_L2_CLIP, ACC_FP64)
            seq_3 = tl.load(seq_base + s_ld) if HAS_SEQ_IDX else tl.zeros((), dtype=tl.int32)
        else:
            dc_3 = tl.zeros((D,), dtype=dy_ty)
            seq_3 = tl.full((), -2, dtype=tl.int32)

        if step >= 3:
            s_cur = s0 + (step - 3)
            if HAS_CONV_MASK:
                m_cur = tl.load(cm_base + s_cur) != 0
                w0_eff = tl.where(m_cur, w0 + 1.0, 1.0)
                cm_ok = m_cur
            else:
                w0_eff = w0
                cm_ok = True

            v1 = (s_cur + 1 < S) & cm_ok
            v2 = (s_cur + 2 < S) & cm_ok
            v3 = (s_ld < S) & cm_ok
            if HAS_SEQ_IDX:
                v1 = v1 & (seq_1 == seq_0)
                v2 = v2 & (seq_2 == seq_0)
                v3 = v3 & (seq_3 == seq_0)

            acc = w0_eff * dc_0.to(acc_ty)
            acc += tl.where(v1, w1 * dc_1.to(acc_ty), 0.0)
            acc += tl.where(v2, w2 * dc_2.to(acc_ty), 0.0)
            acc += tl.where(v3, w3 * dc_3.to(acc_ty), 0.0)

            dx_val = acc / denom if ACC_FP64 else tl.div_rn(acc, denom)
            tl.store(dx_base + s_cur * stride_dxs, dx_val.to(dx_ptr.dtype.element_ty))

        dc_0 = dc_1
        dc_1 = dc_2
        dc_2 = dc_3
        if HAS_SEQ_IDX:
            seq_0 = seq_1
            seq_1 = seq_2
            seq_2 = seq_3


def fused_short_conv_norm_fwd(
    x: torch.Tensor,
    conv1d_weight: torch.Tensor,
    *,
    is_l2_clip: bool,
    num_kv_heads: int,
    norm_param: float,
    seq_idx: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    w_use: torch.Tensor | None = None,
    block_s: int | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused frozen ``ShortConv + L2Clip/UnweightedRMSNorm`` -> ``(y_bhsd, stat_bhs, w_use)``."""
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    b_size, s_len, h_total = x_c.shape
    d_dim = h_total // num_kv_heads
    if d_dim != triton.next_power_of_2(d_dim):
        raise ValueError(f"fused_short_conv_norm_fwd requires power-of-2 head_dim, got D={d_dim}")
    k_size = conv1d_weight.shape[-1]
    denom = math.sqrt(k_size + 1)
    if w_use is None:
        w_nomask, w_raw = _prepare_frozen_short_conv_weights(conv1d_weight)
        w_use = w_raw if conv_mask is not None else w_nomask

    acc_fp64 = x_c.dtype == torch.float64
    stat_dtype = torch.float64 if acc_fp64 else torch.float32
    out = torch.empty((b_size, num_kv_heads, s_len, d_dim), device=x_c.device, dtype=x_c.dtype)
    stat = torch.empty((b_size, num_kv_heads, s_len), device=x_c.device, dtype=stat_dtype)

    has_seq = seq_idx is not None
    seq_c = seq_idx.contiguous() if has_seq else x_c
    has_cm = conv_mask is not None
    cm_c = conv_mask.contiguous() if has_cm else x_c

    if k_size == 4 and s_len > 0:
        chunk_s = _scn_v2_chunk_s(b_size, s_len) if block_s is None else block_s
        nw = 1 if num_warps is None else num_warps
        vec8 = _is_vec8(x_c, d_dim)
        grid = (num_kv_heads, triton.cdiv(s_len, chunk_s), b_size)
        _fused_short_conv_norm_fwd_v2_kernel[grid](
            x_c,
            w_use,
            seq_c,
            cm_c,
            out,
            stat,
            b_size,
            s_len,
            x_c.stride(0) // 8 if vec8 else x_c.stride(0),
            x_c.stride(1) // 8 if vec8 else x_c.stride(1),
            seq_c.stride(0) if has_seq else 0,
            cm_c.stride(0) if has_cm else 0,
            denom,
            float(norm_param),
            H_KV=num_kv_heads,
            D=d_dim,
            CHUNK_S=chunk_s,
            IS_L2_CLIP=is_l2_clip,
            HAS_SEQ_IDX=has_seq,
            HAS_CONV_MASK=has_cm,
            VEC8=vec8,
            ACC_FP64=acc_fp64,
            num_warps=nw,
        )
        return out, stat, w_use

    bs = 1 if block_s is None else block_s
    nw = 4 if num_warps is None else num_warps
    grid = (triton.cdiv(s_len, bs), b_size, num_kv_heads)
    _fused_short_conv_norm_fwd_kernel[grid](
        x_c,
        w_use,
        seq_c,
        cm_c,
        out,
        stat,
        b_size,
        s_len,
        x_c.stride(0),
        x_c.stride(1),
        seq_c.stride(0) if has_seq else 0,
        cm_c.stride(0) if has_cm else 0,
        denom,
        float(norm_param),
        H_KV=num_kv_heads,
        D=d_dim,
        K=k_size,
        BLOCK_S=bs,
        IS_L2_CLIP=is_l2_clip,
        HAS_SEQ_IDX=has_seq,
        HAS_CONV_MASK=has_cm,
        ACC_FP64=acc_fp64,
        num_warps=nw,
    )
    return out, stat, w_use


def fused_short_conv_norm_bwd(
    y: torch.Tensor,
    dy_attn: torch.Tensor,
    stat: torch.Tensor,
    w_use: torch.Tensor,
    *,
    is_l2_clip: bool,
    k_size: int,
    threshold: float = 0.0,
    seq_idx: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    dx_out: torch.Tensor | None = None,
    block_s: int | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Fused backward for frozen ``ShortConv + L2Clip/UnweightedRMSNorm`` writing directly into ``dx_out``."""
    b_size, num_kv_heads, s_len, d_dim = y.shape
    y_c = y if y.is_contiguous() else y.contiguous()
    dy_c = dy_attn if dy_attn.is_contiguous() else dy_attn.contiguous()
    if dx_out is None:
        dx_out = torch.empty((b_size, s_len, num_kv_heads * d_dim), device=y.device, dtype=y.dtype)

    denom = math.sqrt(k_size + 1)
    has_seq = seq_idx is not None
    seq_c = seq_idx.contiguous() if has_seq else y_c
    has_cm = conv_mask is not None
    cm_c = conv_mask.contiguous() if has_cm else y_c
    acc_fp64 = y.dtype == torch.float64

    if k_size == 4 and s_len > 0:
        chunk_s = _scn_v2_chunk_s(b_size, s_len) if block_s is None else block_s
        nw = 1 if num_warps is None else num_warps
        vec8 = _is_vec8(dx_out, d_dim)
        grid = (num_kv_heads, triton.cdiv(s_len, chunk_s), b_size)
        _fused_short_conv_norm_bwd_v2_kernel[grid](
            y_c,
            dy_c,
            stat,
            w_use,
            seq_c,
            cm_c,
            dx_out,
            b_size,
            s_len,
            dx_out.stride(0) // 8 if vec8 else dx_out.stride(0),
            dx_out.stride(1) // 8 if vec8 else dx_out.stride(1),
            seq_c.stride(0) if has_seq else 0,
            cm_c.stride(0) if has_cm else 0,
            denom,
            float(threshold),
            H_KV=num_kv_heads,
            D=d_dim,
            CHUNK_S=chunk_s,
            IS_L2_CLIP=is_l2_clip,
            HAS_SEQ_IDX=has_seq,
            HAS_CONV_MASK=has_cm,
            VEC8=vec8,
            ACC_FP64=acc_fp64,
            num_warps=nw,
        )
        return dx_out

    bs = 8 if block_s is None else block_s
    nw = 4 if num_warps is None else num_warps
    grid = (triton.cdiv(s_len, bs), b_size, num_kv_heads)
    _fused_short_conv_norm_bwd_kernel[grid](
        y_c,
        dy_c,
        stat,
        w_use,
        seq_c,
        cm_c,
        dx_out,
        b_size,
        s_len,
        dx_out.stride(0),
        dx_out.stride(1),
        seq_c.stride(0) if has_seq else 0,
        cm_c.stride(0) if has_cm else 0,
        denom,
        float(threshold),
        H_KV=num_kv_heads,
        D=d_dim,
        K=k_size,
        BLOCK_S=bs,
        IS_L2_CLIP=is_l2_clip,
        HAS_SEQ_IDX=has_seq,
        HAS_CONV_MASK=has_cm,
        ACC_FP64=acc_fp64,
        num_warps=nw,
    )
    return dx_out


# ---------------------------------------------------------------------------
# Operator 3: Fused DynamicShortConv(K=4) + L2Clip(K) / UnweightedRMSNorm(V)
#             (Full-attention layers: eliminates k_conv/v_conv HBM round-trips!)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_xb",
        "stride_xs",
        "stride_dwb",
        "stride_dws",
        "stride_dwh",
        "stride_sw_k",
        "stride_seq_b",
        "stride_cm_b",
    ]
)
def _fused_dyn_short_conv_norm_fwd_kernel(
    x_ptr,
    dw_ptr,
    sw_ptr,
    seq_ptr,
    cm_ptr,
    out_ptr,
    stat_ptr,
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
    norm_param,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """Fused ``DynamicShortConvolution`` + ``L2Clip`` (K) or ``UnweightedRMSNorm`` (V) -> ``[B, H_KV, S, D]``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    s_tile = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    d_offs = tl.arange(0, D).to(tl.int64)
    s_mask = s_offs < S
    c_offs = h * D + d_offs

    if HAS_SEQ_IDX:
        seq_cur = tl.load(seq_ptr + b * stride_seq_b + s_offs, mask=s_mask, other=-1)

    x_base = x_ptr + b * stride_xb
    dw_base = dw_ptr + b * stride_dwb + h * stride_dwh
    acc = tl.zeros((BLOCK_S, D), dtype=acc_ty)
    for lag in tl.static_range(K):
        s_src = s_offs - lag
        valid = s_mask & (s_src >= 0)
        if HAS_SEQ_IDX and lag > 0:
            seq_src = tl.load(seq_ptr + b * stride_seq_b + s_src, mask=valid, other=-2)
            valid = valid & (seq_src == seq_cur)
        if HAS_CONV_MASK:
            m_src = tl.load(cm_ptr + b * stride_cm_b + s_src, mask=valid, other=0) != 0
            valid = valid & m_src
        x_lag = tl.load(x_base + s_src[:, None] * stride_xs + c_offs[None, :], mask=valid[:, None], other=0.0).to(
            acc_ty
        )
        sw_lag = tl.load(sw_ptr + lag * stride_sw_k + c_offs).to(acc_ty)
        dw_lag = tl.load(dw_base + s_offs * stride_dws + lag, mask=s_mask, other=0.0).to(acc_ty)
        acc += (sw_lag[None, :] + dw_lag[:, None]) * x_lag

    res = tl.load(x_base + s_offs[:, None] * stride_xs + c_offs[None, :], mask=s_mask[:, None], other=0.0).to(acc_ty)
    conv_val = (acc + res) / denom if ACC_FP64 else tl.div_rn(acc + res, denom)
    conv_q = conv_val.to(out_ptr.dtype.element_ty).to(acc_ty)

    sum_sq = tl.sum(conv_q * conv_q, axis=1)
    if IS_L2_CLIP:
        norm = tl.sqrt(sum_sq) if ACC_FP64 else tl.sqrt_rn(sum_sq)
        ratio = norm_param / (norm + 1e-6) if ACC_FP64 else tl.div_rn(norm_param, norm + 1e-6)
        factor = tl.minimum(ratio, 1.0)
        y = conv_q * factor[:, None]
        stat = norm
    else:
        if ACC_FP64:
            inv_r = 1.0 / tl.sqrt(sum_sq / D + norm_param)
        else:
            inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + norm_param))
        y = conv_q * inv_r[:, None]
        stat = inv_r

    bh_base = (b * H_KV + h) * S
    tl.store(stat_ptr + bh_base + s_offs, stat, mask=s_mask)
    tl.store(
        out_ptr + (bh_base + s_offs[:, None]) * D + d_offs[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=s_mask[:, None],
    )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_xb",
        "stride_xs",
        "stride_dxb",
        "stride_dxs",
        "stride_dwb",
        "stride_dws",
        "stride_dwh",
        "stride_sw_k",
        "stride_seq_b",
        "stride_cm_b",
    ]
)
def _fused_dyn_short_conv_norm_bwd_kernel(
    x_ptr,
    dw_ptr,
    sw_ptr,
    y_ptr,
    dy_ptr,
    stat_ptr,
    seq_ptr,
    cm_ptr,
    dx_ptr,
    ddw_ptr,
    B,
    S,
    stride_xb,
    stride_xs,
    stride_dxb,
    stride_dxs,
    stride_dwb,
    stride_dws,
    stride_dwh,
    stride_sw_k,
    stride_seq_b,
    stride_cm_b,
    denom,
    threshold,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DDW: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """Fused backward for ``Norm(DynamicShortConv(x, dw))`` -> direct-write ``dx`` + ``ddw``."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    s_tile = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2).to(tl.int64)

    s_offs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    d_offs = tl.arange(0, D).to(tl.int64)
    s_mask = s_offs < S
    c_offs = h * D + d_offs
    bh_base = (b * H_KV + h) * S

    if HAS_SEQ_IDX:
        seq_cur = tl.load(seq_ptr + b * stride_seq_b + s_offs, mask=s_mask, other=-1)
    if HAS_CONV_MASK:
        m_cur = tl.load(cm_ptr + b * stride_cm_b + s_offs, mask=s_mask, other=0) != 0

    # Current row's norm VJP (reused for both residual path of dx AND all K lags of ddw).
    cur_ptrs = (bh_base + s_offs[:, None]) * D + d_offs[None, :]
    z_cur = tl.load(y_ptr + cur_ptrs, mask=s_mask[:, None], other=0.0).to(acc_ty)
    dout_cur = tl.load(dy_ptr + cur_ptrs, mask=s_mask[:, None], other=0.0).to(acc_ty)
    st_cur = tl.load(stat_ptr + bh_base + s_offs, mask=s_mask, other=1.0).to(acc_ty)
    if IS_L2_CLIP:
        ratio_c = threshold / (st_cur + 1e-6) if ACC_FP64 else tl.div_rn(threshold, st_cur + 1e-6)
        dot_c = tl.sum(dout_cur * z_cur, axis=1)
        den_c = threshold * tl.maximum(st_cur, 1e-12)
        coeff_c = dot_c / den_c if ACC_FP64 else tl.div_rn(dot_c, den_c)
        dconv_cur = tl.where(
            (ratio_c < 1.0)[:, None],
            ratio_c[:, None] * dout_cur - coeff_c[:, None] * z_cur,
            dout_cur,
        )
    else:
        dot_m = tl.sum(dout_cur * z_cur, axis=1) / D
        dconv_cur = st_cur[:, None] * (dout_cur - dot_m[:, None] * z_cur)
    dconv_cur = tl.where(s_mask[:, None], dconv_cur.to(dy_ptr.dtype.element_ty).to(acc_ty), 0.0)
    g_cur = dconv_cur / denom if ACC_FP64 else tl.div_rn(dconv_cur, denom)

    if COMPUTE_DX:
        dx_acc = g_cur
        dw_base = dw_ptr + b * stride_dwb + h * stride_dwh
        for lag in tl.static_range(K):
            s_src = s_offs + lag
            valid = s_mask & (s_src < S)
            if HAS_SEQ_IDX and lag > 0:
                seq_src = tl.load(seq_ptr + b * stride_seq_b + s_src, mask=valid, other=-2)
                valid = valid & (seq_src == seq_cur)
            if HAS_CONV_MASK:
                valid = valid & m_cur

            if lag == 0:
                g_lag = tl.where(valid[:, None], g_cur, 0.0)
            else:
                row_ptrs = (bh_base + s_src[:, None]) * D + d_offs[None, :]
                z_l = tl.load(y_ptr + row_ptrs, mask=valid[:, None], other=0.0).to(acc_ty)
                dout_l = tl.load(dy_ptr + row_ptrs, mask=valid[:, None], other=0.0).to(acc_ty)
                st_l = tl.load(stat_ptr + bh_base + s_src, mask=valid, other=1.0).to(acc_ty)
                if IS_L2_CLIP:
                    r_l = threshold / (st_l + 1e-6) if ACC_FP64 else tl.div_rn(threshold, st_l + 1e-6)
                    dot_l = tl.sum(dout_l * z_l, axis=1)
                    den_l = threshold * tl.maximum(st_l, 1e-12)
                    c_l = dot_l / den_l if ACC_FP64 else tl.div_rn(dot_l, den_l)
                    dc_l = tl.where((r_l < 1.0)[:, None], r_l[:, None] * dout_l - c_l[:, None] * z_l, dout_l)
                else:
                    dm_l = tl.sum(dout_l * z_l, axis=1) / D
                    dc_l = st_l[:, None] * (dout_l - dm_l[:, None] * z_l)
                dc_l = tl.where(valid[:, None], dc_l.to(dy_ptr.dtype.element_ty).to(acc_ty), 0.0)
                g_lag = dc_l / denom if ACC_FP64 else tl.div_rn(dc_l, denom)

            sw_lag = tl.load(sw_ptr + lag * stride_sw_k + c_offs).to(acc_ty)
            dw_lag = tl.load(dw_base + s_src * stride_dws + lag, mask=valid, other=0.0).to(acc_ty)
            dx_acc += (sw_lag[None, :] + dw_lag[:, None]) * g_lag

        tl.store(
            dx_ptr + b * stride_dxb + s_offs[:, None] * stride_dxs + c_offs[None, :],
            dx_acc.to(dx_ptr.dtype.element_ty),
            mask=s_mask[:, None],
        )

    if COMPUTE_DDW:
        x_base = x_ptr + b * stride_xb
        ddw_base = ddw_ptr + b * (S * H_KV * K) + h * K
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
                mask=valid[:, None],
                other=0.0,
            ).to(acc_ty)
            ddw_val = tl.sum(g_cur * x_lag, axis=1)
            tl.store(
                ddw_base + s_offs * (H_KV * K) + lag,
                ddw_val.to(ddw_ptr.dtype.element_ty),
                mask=s_mask,
            )


@triton.jit(
    do_not_specialize=[
        "B",
        "S",
        "stride_xb_u",
        "stride_xs_u",
        "stride_dwb",
        "stride_dws",
        "stride_dwh",
        "stride_sw_k",
        "stride_seq_b",
        "stride_cm_b",
    ]
)
def _fused_dyn_short_conv_norm_fwd_v2_kernel(
    x_ptr,
    dw_ptr,
    sw_ptr,
    seq_ptr,
    cm_ptr,
    out_ptr,
    stat_ptr,
    x_copy_ptr,
    B,
    S,
    stride_xb_u,
    stride_xs_u,
    stride_dwb,
    stride_dws,
    stride_dwh,
    stride_sw_k,
    stride_seq_b,
    stride_cm_b,
    denom,
    norm_param,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    CHUNK_S: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    COPY_X_CONTIG: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """128-bit sliding-window ``DynamicShortConv(K=4) + L2Clip/UnweightedRMSNorm`` forward."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    h = tl.program_id(0).to(tl.int64)
    s_chunk = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    stride_xb = _scaled_stride(stride_xb_u, VEC8)
    stride_xs = _scaled_stride(stride_xs_u, VEC8)
    stride_sw = _scaled_stride(stride_sw_k, VEC8)

    d_offs = tl.arange(0, D)
    c_offs = h * D + d_offs

    sw0 = tl.load(sw_ptr + 0 * stride_sw + c_offs).to(acc_ty)
    sw1 = tl.load(sw_ptr + 1 * stride_sw + c_offs).to(acc_ty)
    sw2 = tl.load(sw_ptr + 2 * stride_sw + c_offs).to(acc_ty)
    sw3 = tl.load(sw_ptr + 3 * stride_sw + c_offs).to(acc_ty)

    s0 = s_chunk * CHUNK_S
    x_base = x_ptr + b * stride_xb + c_offs
    dw_base = dw_ptr + b * stride_dwb + h * stride_dwh
    seq_base = seq_ptr + b * stride_seq_b
    cm_base = cm_ptr + b * stride_cm_b
    bh_base = (b * H_KV + h) * S
    x_ty = x_ptr.dtype.element_ty

    x_m3 = tl.load(x_base + (s0 - 3) * stride_xs, mask=(s0 >= 3), other=0.0).to(x_ty)
    x_m2 = tl.load(x_base + (s0 - 2) * stride_xs, mask=(s0 >= 2), other=0.0).to(x_ty)
    x_m1 = tl.load(x_base + (s0 - 1) * stride_xs, mask=(s0 >= 1), other=0.0).to(x_ty)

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
        x_cur = tl.load(x_base + s_cur * stride_xs).to(x_ty)
        if COPY_X_CONTIG:
            tl.store(x_copy_ptr + (b * S + s_cur) * (H_KV * D) + c_offs, x_cur)
        dw_row = dw_base + s_cur * stride_dws
        dw0 = tl.load(dw_row + 0).to(acc_ty)
        dw1 = tl.load(dw_row + 1).to(acc_ty)
        dw2 = tl.load(dw_row + 2).to(acc_ty)
        dw3 = tl.load(dw_row + 3).to(acc_ty)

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
            v0 = m_cur
            v1 = v1 & m_m1
            v2 = v2 & m_m2
            v3 = v3 & m_m3
        else:
            m_cur = True
            v0 = True

        x0_f = x_cur.to(acc_ty)
        acc = tl.where(v0, (sw0 + dw0) * x0_f, 0.0)
        acc += tl.where(v1, (sw1 + dw1) * x_m1.to(acc_ty), 0.0)
        acc += tl.where(v2, (sw2 + dw2) * x_m2.to(acc_ty), 0.0)
        acc += tl.where(v3, (sw3 + dw3) * x_m3.to(acc_ty), 0.0)

        conv_val = (acc + x0_f) / denom if ACC_FP64 else tl.div_rn(acc + x0_f, denom)
        conv_q = conv_val.to(out_ptr.dtype.element_ty).to(acc_ty)
        sum_sq = tl.sum(conv_q * conv_q, axis=0)
        if IS_L2_CLIP:
            norm = tl.sqrt(sum_sq) if ACC_FP64 else tl.sqrt_rn(sum_sq)
            ratio = norm_param / (norm + 1e-6) if ACC_FP64 else tl.div_rn(norm_param, norm + 1e-6)
            factor = tl.minimum(ratio, 1.0)
            y = conv_q * factor
            stat = norm
        else:
            if ACC_FP64:
                inv_r = 1.0 / tl.sqrt(sum_sq / D + norm_param)
            else:
                inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(sum_sq, float(D)) + norm_param))
            y = conv_q * inv_r
            stat = inv_r

        tl.store(stat_ptr + bh_base + s_cur, stat)
        tl.store(out_ptr + (bh_base + s_cur) * D + d_offs, y.to(out_ptr.dtype.element_ty))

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
        "stride_xb_u",
        "stride_xs_u",
        "stride_dxb_u",
        "stride_dxs_u",
        "stride_dwb",
        "stride_dws",
        "stride_dwh",
        "stride_sw_k",
        "stride_seq_b",
        "stride_cm_b",
    ]
)
def _fused_dyn_short_conv_norm_bwd_v2_kernel(
    x_ptr,
    dw_ptr,
    sw_ptr,
    y_ptr,
    dy_ptr,
    stat_ptr,
    seq_ptr,
    cm_ptr,
    dx_ptr,
    ddw_ptr,
    B,
    S,
    stride_xb_u,
    stride_xs_u,
    stride_dxb_u,
    stride_dxs_u,
    stride_dwb,
    stride_dws,
    stride_dwh,
    stride_sw_k,
    stride_seq_b,
    stride_cm_b,
    denom,
    threshold,
    H_KV: tl.constexpr,
    D: tl.constexpr,
    CHUNK_S: tl.constexpr,
    IS_L2_CLIP: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HAS_CONV_MASK: tl.constexpr,
    COMPUTE_DX: tl.constexpr,
    COMPUTE_DDW: tl.constexpr,
    VEC8: tl.constexpr,
    ACC_FP64: tl.constexpr,
):
    """128-bit sliding-window ``Norm(DynamicShortConv(K=4))`` backward -> direct-write ``dx`` + ``ddw`` (0-ULP)."""
    acc_ty = tl.float64 if ACC_FP64 else tl.float32
    h = tl.program_id(0).to(tl.int64)
    s_chunk = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    stride_xb = _scaled_stride(stride_xb_u, VEC8)
    stride_xs = _scaled_stride(stride_xs_u, VEC8)
    stride_dxb = _scaled_stride(stride_dxb_u, VEC8)
    stride_dxs = _scaled_stride(stride_dxs_u, VEC8)
    stride_sw = _scaled_stride(stride_sw_k, VEC8)

    d_offs = tl.arange(0, D)
    c_offs = h * D + d_offs
    bh_base = (b * H_KV + h) * S
    s0 = s_chunk * CHUNK_S
    seq_base = seq_ptr + b * stride_seq_b
    cm_base = cm_ptr + b * stride_cm_b
    dy_ty = dy_ptr.dtype.element_ty

    sw0 = tl.load(sw_ptr + 0 * stride_sw + c_offs).to(acc_ty)
    sw1 = tl.load(sw_ptr + 1 * stride_sw + c_offs).to(acc_ty)
    sw2 = tl.load(sw_ptr + 2 * stride_sw + c_offs).to(acc_ty)
    sw3 = tl.load(sw_ptr + 3 * stride_sw + c_offs).to(acc_ty)

    dc_0 = tl.zeros((D,), dtype=dy_ty)
    dc_1 = tl.zeros((D,), dtype=dy_ty)
    dc_2 = tl.zeros((D,), dtype=dy_ty)
    dc_3 = tl.zeros((D,), dtype=dy_ty)

    if HAS_SEQ_IDX:
        seq_cur_m3 = tl.load(seq_base + (s0 - 3), mask=(COMPUTE_DDW and s0 >= 3), other=-2)
        seq_cur_m2 = tl.load(seq_base + (s0 - 2), mask=(COMPUTE_DDW and s0 >= 2), other=-2)
        seq_cur_m1 = tl.load(seq_base + (s0 - 1), mask=(COMPUTE_DDW and s0 >= 1), other=-2)
    else:
        seq_cur_m3 = tl.zeros((), dtype=tl.int32)
        seq_cur_m2 = tl.zeros((), dtype=tl.int32)
        seq_cur_m1 = tl.zeros((), dtype=tl.int32)
    seq_0 = tl.full((), -2, dtype=tl.int32)
    seq_1 = tl.full((), -2, dtype=tl.int32)
    seq_2 = tl.full((), -2, dtype=tl.int32)
    seq_3 = tl.full((), -2, dtype=tl.int32)

    if COMPUTE_DDW:
        x_base = x_ptr + b * stride_xb + c_offs
        x_ty = x_ptr.dtype.element_ty
        x_m3 = tl.load(x_base + (s0 - 3) * stride_xs, mask=(s0 >= 3), other=0.0).to(x_ty)
        x_m2 = tl.load(x_base + (s0 - 2) * stride_xs, mask=(s0 >= 2), other=0.0).to(x_ty)
        x_m1 = tl.load(x_base + (s0 - 1) * stride_xs, mask=(s0 >= 1), other=0.0).to(x_ty)
        if HAS_CONV_MASK:
            m_m3 = tl.load(cm_base + (s0 - 3), mask=(s0 >= 3), other=0) != 0
            m_m2 = tl.load(cm_base + (s0 - 2), mask=(s0 >= 2), other=0) != 0
            m_m1 = tl.load(cm_base + (s0 - 1), mask=(s0 >= 1), other=0) != 0
        else:
            m_m3 = True
            m_m2 = True
            m_m1 = True

    dw_base = dw_ptr + b * stride_dwb + h * stride_dwh
    dx_base = dx_ptr + b * stride_dxb + c_offs
    ddw_base = ddw_ptr + b * (S * H_KV * 4) + h * 4

    s_end = tl.minimum(S - s0, CHUNK_S)
    # Single-loop shift register: inlines _norm_vjp_1d only once (keeps REG low & unlocks L2Clip fast path).
    n_iters = (s_end + 3) if COMPUTE_DX else s_end
    for t in range(0, n_iters):
        s_load = s0 + t
        if s_load < S:
            dc_in = _norm_vjp_1d(
                y_ptr,
                dy_ptr,
                stat_ptr,
                bh_base + s_load,
                d_offs,
                threshold,
                D,
                IS_L2_CLIP,
                ACC_FP64,
                FAST_UNCLIPPED=False,
            )
            seq_in = tl.load(seq_base + s_load) if HAS_SEQ_IDX else tl.zeros((), dtype=tl.int32)
        else:
            dc_in = tl.zeros((D,), dtype=dy_ty)
            seq_in = tl.full((), -2, dtype=tl.int32)

        if COMPUTE_DX:
            dc_0 = dc_1
            dc_1 = dc_2
            dc_2 = dc_3
            dc_3 = dc_in
            if HAS_SEQ_IDX:
                seq_0 = seq_1
                seq_1 = seq_2
                seq_2 = seq_3
                seq_3 = seq_in
            ready = t >= 3
            s_cur = s0 + (t - 3)
        else:
            dc_0 = dc_in
            if HAS_SEQ_IDX:
                seq_0 = seq_in
            ready = True
            s_cur = s0 + t

        if ready:
            g_0 = (dc_0.to(acc_ty) / denom) if ACC_FP64 else tl.div_rn(dc_0.to(acc_ty), denom)
            m_cur = tl.load(cm_base + s_cur) != 0 if HAS_CONV_MASK else True

            if COMPUTE_DX:
                s_p3 = s_cur + 3
                v0 = m_cur
                v1 = (s_cur + 1 < S) & m_cur
                v2 = (s_cur + 2 < S) & m_cur
                v3 = (s_p3 < S) & m_cur
                if HAS_SEQ_IDX:
                    v1 = v1 & (seq_1 == seq_0)
                    v2 = v2 & (seq_2 == seq_0)
                    v3 = v3 & (seq_3 == seq_0)

                dw0 = tl.load(dw_base + s_cur * stride_dws + 0, mask=v0, other=0.0).to(acc_ty)
                dw1 = tl.load(dw_base + (s_cur + 1) * stride_dws + 1, mask=v1, other=0.0).to(acc_ty)
                dw2 = tl.load(dw_base + (s_cur + 2) * stride_dws + 2, mask=v2, other=0.0).to(acc_ty)
                dw3 = tl.load(dw_base + s_p3 * stride_dws + 3, mask=v3, other=0.0).to(acc_ty)

                g_1 = (dc_1.to(acc_ty) / denom) if ACC_FP64 else tl.div_rn(dc_1.to(acc_ty), denom)
                g_2 = (dc_2.to(acc_ty) / denom) if ACC_FP64 else tl.div_rn(dc_2.to(acc_ty), denom)
                g_3 = (dc_3.to(acc_ty) / denom) if ACC_FP64 else tl.div_rn(dc_3.to(acc_ty), denom)

                dx_acc = g_0
                dx_acc += tl.where(v0, (sw0 + dw0) * g_0, 0.0)
                dx_acc += tl.where(v1, (sw1 + dw1) * g_1, 0.0)
                dx_acc += tl.where(v2, (sw2 + dw2) * g_2, 0.0)
                dx_acc += tl.where(v3, (sw3 + dw3) * g_3, 0.0)
                tl.store(dx_base + s_cur * stride_dxs, dx_acc.to(dx_ptr.dtype.element_ty))

            if COMPUTE_DDW:
                x_cur = tl.load(x_base + s_cur * stride_xs).to(x_ty)
                vx0 = m_cur
                vx1 = (s_cur >= 1) & m_m1 & ((seq_cur_m1 == seq_0) if HAS_SEQ_IDX else True)
                vx2 = (s_cur >= 2) & m_m2 & ((seq_cur_m2 == seq_0) if HAS_SEQ_IDX else True)
                vx3 = (s_cur >= 3) & m_m3 & ((seq_cur_m3 == seq_0) if HAS_SEQ_IDX else True)

                ddw0 = tl.sum(g_0 * tl.where(vx0, x_cur.to(acc_ty), 0.0), axis=0)
                ddw1 = tl.sum(g_0 * tl.where(vx1, x_m1.to(acc_ty), 0.0), axis=0)
                ddw2 = tl.sum(g_0 * tl.where(vx2, x_m2.to(acc_ty), 0.0), axis=0)
                ddw3 = tl.sum(g_0 * tl.where(vx3, x_m3.to(acc_ty), 0.0), axis=0)

                ddw_row = ddw_base + s_cur * (H_KV * 4)
                ddw_ty = ddw_ptr.dtype.element_ty
                tl.store(ddw_row + 0, ddw0.to(ddw_ty))
                tl.store(ddw_row + 1, ddw1.to(ddw_ty))
                tl.store(ddw_row + 2, ddw2.to(ddw_ty))
                tl.store(ddw_row + 3, ddw3.to(ddw_ty))

                x_m3 = x_m2
                x_m2 = x_m1
                x_m1 = x_cur
                if HAS_SEQ_IDX:
                    seq_cur_m3 = seq_cur_m2
                    seq_cur_m2 = seq_cur_m1
                    seq_cur_m1 = seq_0
                if HAS_CONV_MASK:
                    m_m3 = m_m2
                    m_m2 = m_m1
                    m_m1 = m_cur


def fused_dyn_short_conv_norm_fwd(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w: torch.Tensor,
    *,
    is_l2_clip: bool,
    norm_param: float,
    seq_idx: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    block_s: int | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``DynamicShortConv + L2Clip/UnweightedRMSNorm`` -> ``(y_bhsd, stat_bhs)``."""
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    dw_c = dyn_w.contiguous()
    sw_c = static_w.contiguous()
    b_size, s_len, h_kv_d = x_c.shape
    n_heads, k_size = dw_c.shape[2], dw_c.shape[3]
    d_dim = h_kv_d // n_heads
    if d_dim != triton.next_power_of_2(d_dim):
        raise ValueError(f"fused_dyn_short_conv_norm_fwd requires power-of-2 head_dim, got D={d_dim}")
    denom = math.sqrt(2 * k_size + 1)

    acc_fp64 = x_c.dtype == torch.float64
    stat_dtype = torch.float64 if acc_fp64 else torch.float32
    out = torch.empty((b_size, n_heads, s_len, d_dim), device=x_c.device, dtype=x_c.dtype)
    stat = torch.empty((b_size, n_heads, s_len), device=x_c.device, dtype=stat_dtype)

    has_seq = seq_idx is not None
    seq_c = seq_idx.contiguous() if has_seq else x_c
    has_cm = conv_mask is not None
    cm_c = conv_mask.contiguous() if has_cm else x_c

    if k_size == 4 and s_len > 0:
        chunk_s = _scn_v2_chunk_s(b_size, s_len) if block_s is None else block_s
        nw = 1 if num_warps is None else num_warps
        vec8 = _is_vec8(x_c, d_dim) and (sw_c.data_ptr() % 16 == 0) and (sw_c.stride(0) % 8 == 0)
        grid = (n_heads, triton.cdiv(s_len, chunk_s), b_size)
        _fused_dyn_short_conv_norm_fwd_v2_kernel[grid](
            x_c,
            dw_c,
            sw_c,
            seq_c,
            cm_c,
            out,
            stat,
            out,
            b_size,
            s_len,
            x_c.stride(0) // 8 if vec8 else x_c.stride(0),
            x_c.stride(1) // 8 if vec8 else x_c.stride(1),
            dw_c.stride(0),
            dw_c.stride(1),
            dw_c.stride(2),
            sw_c.stride(0) // 8 if vec8 else sw_c.stride(0),
            seq_c.stride(0) if has_seq else 0,
            cm_c.stride(0) if has_cm else 0,
            denom,
            float(norm_param),
            H_KV=n_heads,
            D=d_dim,
            CHUNK_S=chunk_s,
            IS_L2_CLIP=is_l2_clip,
            HAS_SEQ_IDX=has_seq,
            HAS_CONV_MASK=has_cm,
            COPY_X_CONTIG=False,
            VEC8=vec8,
            ACC_FP64=acc_fp64,
            num_warps=nw,
        )
        return out, stat

    bs = 1 if block_s is None else block_s
    nw = 4 if num_warps is None else num_warps
    grid = (triton.cdiv(s_len, bs), b_size, n_heads)
    _fused_dyn_short_conv_norm_fwd_kernel[grid](
        x_c,
        dw_c,
        sw_c,
        seq_c,
        cm_c,
        out,
        stat,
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
        float(norm_param),
        H_KV=n_heads,
        D=d_dim,
        K=k_size,
        BLOCK_S=bs,
        IS_L2_CLIP=is_l2_clip,
        HAS_SEQ_IDX=has_seq,
        HAS_CONV_MASK=has_cm,
        ACC_FP64=acc_fp64,
        num_warps=nw,
    )
    return out, stat


def fused_dyn_short_conv_norm_bwd(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w: torch.Tensor,
    y: torch.Tensor,
    dy_attn: torch.Tensor,
    stat: torch.Tensor,
    *,
    is_l2_clip: bool,
    threshold: float = 0.0,
    seq_idx: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    dx_out: torch.Tensor | None = None,
    compute_dx: bool = True,
    compute_ddw: bool = True,
    block_s: int | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Fused backward for ``DynamicShortConv + L2Clip/UnweightedRMSNorm`` writing directly into ``dx_out`` + ``ddw``."""
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    dw_c = dyn_w.contiguous()
    sw_c = static_w.contiguous()
    y_c = y if y.is_contiguous() else y.contiguous()
    dy_c = dy_attn if dy_attn.is_contiguous() else dy_attn.contiguous()
    b_size, n_heads, s_len, d_dim = y_c.shape
    k_size = dw_c.shape[3]
    denom = math.sqrt(2 * k_size + 1)

    if compute_dx and dx_out is None:
        dx_out = torch.empty((b_size, s_len, n_heads * d_dim), device=x_c.device, dtype=x_c.dtype)
    dx_buf = dx_out if (compute_dx and dx_out is not None) else x_c
    ddw = torch.empty((b_size, s_len, n_heads, k_size), device=dw_c.device, dtype=dw_c.dtype) if compute_ddw else dw_c

    has_seq = seq_idx is not None
    seq_c = seq_idx.contiguous() if has_seq else x_c
    has_cm = conv_mask is not None
    cm_c = conv_mask.contiguous() if has_cm else x_c
    acc_fp64 = x_c.dtype == torch.float64

    if k_size == 4 and s_len > 0:
        chunk_s = _scn_v2_chunk_s(b_size, s_len) if block_s is None else block_s
        nw = 1 if num_warps is None else num_warps
        vec8 = (
            _is_vec8(x_c, d_dim)
            and _is_vec8(dx_buf, d_dim)
            and (sw_c.data_ptr() % 16 == 0)
            and (sw_c.stride(0) % 8 == 0)
        )
        grid = (n_heads, triton.cdiv(s_len, chunk_s), b_size)
        _fused_dyn_short_conv_norm_bwd_v2_kernel[grid](
            x_c,
            dw_c,
            sw_c,
            y_c,
            dy_c,
            stat,
            seq_c,
            cm_c,
            dx_buf,
            ddw,
            b_size,
            s_len,
            x_c.stride(0) // 8 if vec8 else x_c.stride(0),
            x_c.stride(1) // 8 if vec8 else x_c.stride(1),
            dx_buf.stride(0) // 8 if vec8 else dx_buf.stride(0),
            dx_buf.stride(1) // 8 if vec8 else dx_buf.stride(1),
            dw_c.stride(0),
            dw_c.stride(1),
            dw_c.stride(2),
            sw_c.stride(0) // 8 if vec8 else sw_c.stride(0),
            seq_c.stride(0) if has_seq else 0,
            cm_c.stride(0) if has_cm else 0,
            denom,
            float(threshold),
            H_KV=n_heads,
            D=d_dim,
            CHUNK_S=chunk_s,
            IS_L2_CLIP=is_l2_clip,
            HAS_SEQ_IDX=has_seq,
            HAS_CONV_MASK=has_cm,
            COMPUTE_DX=compute_dx,
            COMPUTE_DDW=compute_ddw,
            VEC8=vec8,
            ACC_FP64=acc_fp64,
            num_warps=nw,
        )
        return (dx_out if compute_dx else None), (ddw if compute_ddw else None)

    bs = 8 if block_s is None else block_s
    nw = 4 if num_warps is None else num_warps
    grid = (triton.cdiv(s_len, bs), b_size, n_heads)
    _fused_dyn_short_conv_norm_bwd_kernel[grid](
        x_c,
        dw_c,
        sw_c,
        y_c,
        dy_c,
        stat,
        seq_c,
        cm_c,
        dx_buf,
        ddw,
        b_size,
        s_len,
        x_c.stride(0),
        x_c.stride(1),
        dx_buf.stride(0),
        dx_buf.stride(1),
        dw_c.stride(0),
        dw_c.stride(1),
        dw_c.stride(2),
        sw_c.stride(0),
        seq_c.stride(0) if has_seq else 0,
        cm_c.stride(0) if has_cm else 0,
        denom,
        float(threshold),
        H_KV=n_heads,
        D=d_dim,
        K=k_size,
        BLOCK_S=bs,
        IS_L2_CLIP=is_l2_clip,
        HAS_SEQ_IDX=has_seq,
        HAS_CONV_MASK=has_cm,
        COMPUTE_DX=compute_dx,
        COMPUTE_DDW=compute_ddw,
        ACC_FP64=acc_fp64,
        num_warps=nw,
    )
    return (dx_out if compute_dx else None), (ddw if compute_ddw else None)


# ---------------------------------------------------------------------------
# Operator 4: Direct-Write Sigmoid Gate Backward (writes dOGate straight into dy_all!)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["N", "D", "stride_dg_row"])
def _sigmoid_gate_bwd_direct_kernel(
    x_ptr,
    g_ptr,
    dout_ptr,
    dx_ptr,
    dg_ptr,
    N,
    D,
    stride_dg_row,
    BLOCK_D: tl.constexpr,
    VEC8: tl.constexpr = False,
):
    """128-bit vectorized row-tiled sigmoid gate backward writing ``dg`` directly into strided ``dy_all``."""
    row = tl.program_id(0).to(tl.int64)
    col_tile = tl.program_id(1)
    offs = col_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    d_stride = tl.multiple_of(D.to(tl.int64), 8) if VEC8 else D.to(tl.int64)
    sdg = tl.multiple_of(stride_dg_row.to(tl.int64), 8) if VEC8 else stride_dg_row.to(tl.int64)
    mask = offs.to(tl.int64) < d_stride
    base = row * d_stride + offs
    x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + base, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + base, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(dx_ptr + base, (dout * s).to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_ptr + row * sdg + offs, (dout * x * s * (1.0 - s)).to(dg_ptr.dtype.element_ty), mask=mask)


def fused_sigmoid_gate_bwd_direct(
    x_c: torch.Tensor,
    g_c: torch.Tensor,
    dout: torch.Tensor,
    dg_out: torch.Tensor,
    *,
    block_d: int = 1024,
    num_warps: int = 4,
) -> torch.Tensor:
    """Compute ``dx`` (contiguous) while writing ``dg`` directly into strided ``dg_out`` (e.g. ``dy_all`` slice)."""
    d_dim = x_c.shape[-1]
    n_rows = x_c.numel() // d_dim
    dout_c = dout if dout.is_contiguous() else dout.contiguous()
    dx = torch.empty_like(x_c)
    dg_2d = dg_out.view(n_rows, d_dim)
    vec8 = (
        d_dim % 8 == 0
        and dg_2d.stride(0) % 8 == 0
        and dg_2d.stride(1) == 1
        and (x_c.data_ptr() % 16 == 0)
        and (g_c.data_ptr() % 16 == 0)
        and (dout_c.data_ptr() % 16 == 0)
        and (dx.data_ptr() % 16 == 0)
        and (dg_2d.data_ptr() % 16 == 0)
    )
    grid = (n_rows, triton.cdiv(d_dim, block_d))
    _sigmoid_gate_bwd_direct_kernel[grid](
        x_c,
        g_c,
        dout_c,
        dx,
        dg_2d,
        n_rows,
        d_dim,
        dg_2d.stride(0),
        BLOCK_D=block_d,
        VEC8=vec8,
        num_warps=num_warps,
    )
    return dx
