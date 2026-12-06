"""Exact-IEEE vertical-fusion SM120 Triton kernels for Inkling-2 / dense-and-MoE transformer blocks:
fused ``[partial_a + partial_b ->] BlockAttnRes [-> weighted RMSNorm -> out_dtype]`` forward and Theorem-3
single-pass backward with zero HBM spill of intermediate ``y_bar``/``d_y_bar`` and zero approximate rsqrt/sqrt."""

from __future__ import annotations

import threading
import weakref

import torch
import triton
import triton.language as tl

_BAR_DEFER_MIN_K = 2
_BAR_DEFER_MAX_K = 8
_BAR_DEFER_MAX_CALLS = 12
_BAR_DEFER_MAX_Q = 16
_BAR_DEFER_MIN_N = 2048
_BAR_DEFER_MAX_N = 10240

_bar_defer_allow_small = False
_bar_defer_local = threading.local()


@triton.jit(do_not_specialize=["N", "K"])
def _fused_bar_rmsnorm_fwd_kernel(
    bs_ptr,
    pa_ptr,
    pb_ptr,
    eb_ptr,
    res_out_ptr,
    q_ptr,
    w_rms_ptr,
    out_ptr,
    inv_rms_m_ptr,
    weights_ptr,
    logits_ptr,
    inv_rms_out_ptr,
    N,
    K,
    stride_bs_n,
    stride_bs_k,
    stride_pa_n,
    stride_pb_n,
    stride_eb_n,
    stride_res_n,
    stride_q_row,
    stride_wrms_q,
    stride_out_n,
    stride_out_q,
    stride_ir_n,
    stride_w_n,
    stride_w_m,
    stride_iro_n,
    bar_eps,
    rms_eps,
    scale,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    Q_VAL: tl.constexpr,
    M_PAD: tl.constexpr,
    HAS_ADD: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    HAS_EXTRA_BLOCK: tl.constexpr = False,
):
    """Exact-IEEE fused ``[a+b ->] BlockAttnRes [-> weighted RMSNorm -> out_dtype]`` with zero ``y_bar`` HBM spill."""
    row = tl.program_id(0).to(tl.int64)
    ps_idx = K + 1 if HAS_EXTRA_BLOCK else K
    M = ps_idx + 1

    bs_row = bs_ptr + row * stride_bs_n
    pa_row = pa_ptr + row * stride_pa_n
    ir_row = inv_rms_m_ptr + row * stride_ir_n
    w_row = weights_ptr + row * stride_w_n
    a_row = logits_ptr + row * stride_w_n

    offs_h = tl.arange(0, H_PAD)
    h_mask = offs_h < H
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M

    q0 = tl.load(q_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    if Q_VAL == 3:
        q1 = tl.load(q_ptr + stride_q_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + 2 * stride_q_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)

    inv_r_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    a0_vec = tl.full((M_PAD,), -1e30, dtype=tl.float32)
    if Q_VAL == 3:
        a1_vec = tl.full((M_PAD,), -1e30, dtype=tl.float32)
        a2_vec = tl.full((M_PAD,), -1e30, dtype=tl.float32)

    # Pass 1a: block_states slots m = 0..K-1.
    for m in range(K):
        x = tl.load(bs_row + m * stride_bs_k + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_last").to(
            tl.float32
        )
        inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x * x, axis=0), float(H)) + bar_eps))
        is_m = m_offs == m
        inv_r_vec = tl.where(is_m, inv_r, inv_r_vec)
        a0_vec = tl.where(is_m, tl.sum(x * q0, axis=0) * inv_r * scale, a0_vec)
        if Q_VAL == 3:
            a1_vec = tl.where(is_m, tl.sum(x * q1, axis=0) * inv_r * scale, a1_vec)
            a2_vec = tl.where(is_m, tl.sum(x * q2, axis=0) * inv_r * scale, a2_vec)

    # Pass 1a': optional boundary extra_block slot m = K (eliminates intra-layer torch.cat!).
    if HAS_EXTRA_BLOCK:
        eb_row = eb_ptr + row * stride_eb_n
        x_eb = tl.load(eb_row + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        inv_r_eb = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x_eb * x_eb, axis=0), float(H)) + bar_eps))
        is_eb = m_offs == K
        inv_r_vec = tl.where(is_eb, inv_r_eb, inv_r_vec)
        a0_vec = tl.where(is_eb, tl.sum(x_eb * q0, axis=0) * inv_r_eb * scale, a0_vec)
        if Q_VAL == 3:
            a1_vec = tl.where(is_eb, tl.sum(x_eb * q1, axis=0) * inv_r_eb * scale, a1_vec)
            a2_vec = tl.where(is_eb, tl.sum(x_eb * q2, axis=0) * inv_r_eb * scale, a2_vec)

    # Pass 1b: partial slot m = ps_idx (kept in registers across Pass 2 — zero reload of ps!).
    x_ps = tl.load(pa_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    if HAS_ADD:
        pb_row = pb_ptr + row * stride_pb_n
        x_pb = tl.load(pb_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        x_ps = x_ps + x_pb
        tl.store(res_out_ptr + row * stride_res_n + offs_h, x_ps, mask=h_mask)

    inv_r_ps = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x_ps * x_ps, axis=0), float(H)) + bar_eps))
    is_ps = m_offs == ps_idx
    inv_r_vec = tl.where(is_ps, inv_r_ps, inv_r_vec)
    a0_vec = tl.where(is_ps, tl.sum(x_ps * q0, axis=0) * inv_r_ps * scale, a0_vec)
    if Q_VAL == 3:
        a1_vec = tl.where(is_ps, tl.sum(x_ps * q1, axis=0) * inv_r_ps * scale, a1_vec)
        a2_vec = tl.where(is_ps, tl.sum(x_ps * q2, axis=0) * inv_r_ps * scale, a2_vec)

    # Exact IEEE softmax over m in [0, M); q0/q1/q2 are now dead (registers recycled for y0/y1/y2!).
    a0_masked = tl.where(m_mask, a0_vec, -1e30)
    e0 = tl.where(m_mask, tl.exp(a0_masked - tl.max(a0_masked, axis=0)), 0.0)
    w0_vec = tl.div_rn(e0, tl.sum(e0, axis=0))
    c0_vec = w0_vec * inv_r_vec
    tl.store(ir_row + m_offs, inv_r_vec, mask=m_mask, eviction_policy="evict_first")
    tl.store(w_row + m_offs * stride_w_m + 0, w0_vec, mask=m_mask, eviction_policy="evict_first")
    tl.store(a_row + m_offs * stride_w_m + 0, a0_vec, mask=m_mask, eviction_policy="evict_first")
    if Q_VAL == 3:
        a1_masked = tl.where(m_mask, a1_vec, -1e30)
        e1 = tl.where(m_mask, tl.exp(a1_masked - tl.max(a1_masked, axis=0)), 0.0)
        w1_vec = tl.div_rn(e1, tl.sum(e1, axis=0))
        c1_vec = w1_vec * inv_r_vec
        tl.store(w_row + m_offs * stride_w_m + 1, w1_vec, mask=m_mask, eviction_policy="evict_first")
        tl.store(a_row + m_offs * stride_w_m + 1, a1_vec, mask=m_mask, eviction_policy="evict_first")

        a2_masked = tl.where(m_mask, a2_vec, -1e30)
        e2 = tl.where(m_mask, tl.exp(a2_masked - tl.max(a2_masked, axis=0)), 0.0)
        w2_vec = tl.div_rn(e2, tl.sum(e2, axis=0))
        c2_vec = w2_vec * inv_r_vec
        tl.store(w_row + m_offs * stride_w_m + 2, w2_vec, mask=m_mask, eviction_policy="evict_first")
        tl.store(a_row + m_offs * stride_w_m + 2, a2_vec, mask=m_mask, eviction_policy="evict_first")

    # Pass 2: weighted sum y[q, h] = sum_{m=0..K-1} c[m, q] * x[m, h] + [c[K, q] * x_eb] + c[ps_idx, q] * x_ps.
    y0 = tl.zeros((H_PAD,), dtype=tl.float32)
    if Q_VAL == 3:
        y1 = tl.zeros((H_PAD,), dtype=tl.float32)
        y2 = tl.zeros((H_PAD,), dtype=tl.float32)
    for m in range(K):
        x = tl.load(bs_row + m * stride_bs_k + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        is_m = m_offs == m
        c0 = tl.sum(tl.where(is_m, c0_vec, 0.0), axis=0)
        y0 += c0 * x
        if Q_VAL == 3:
            c1 = tl.sum(tl.where(is_m, c1_vec, 0.0), axis=0)
            c2 = tl.sum(tl.where(is_m, c2_vec, 0.0), axis=0)
            y1 += c1 * x
            y2 += c2 * x

    if HAS_EXTRA_BLOCK:
        x_eb2 = tl.load(eb_ptr + row * stride_eb_n + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        is_eb = m_offs == K
        y0 += tl.sum(tl.where(is_eb, c0_vec, 0.0), axis=0) * x_eb2
        if Q_VAL == 3:
            y1 += tl.sum(tl.where(is_eb, c1_vec, 0.0), axis=0) * x_eb2
            y2 += tl.sum(tl.where(is_eb, c2_vec, 0.0), axis=0) * x_eb2

    c0_ps = tl.sum(tl.where(is_ps, c0_vec, 0.0), axis=0)
    y0 += c0_ps * x_ps
    if Q_VAL == 3:
        c1_ps = tl.sum(tl.where(is_ps, c1_vec, 0.0), axis=0)
        c2_ps = tl.sum(tl.where(is_ps, c2_vec, 0.0), axis=0)
        y1 += c1_ps * x_ps
        y2 += c2_ps * x_ps

    out_row = out_ptr + row * stride_out_n
    if HAS_RMSNORM:
        iro_row = inv_rms_out_ptr + row * stride_iro_n
        ir_out0 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(y0 * y0, axis=0), float(H)) + rms_eps))
        tl.store(iro_row + 0, ir_out0, eviction_policy="evict_first")
        w0 = tl.load(w_rms_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        tl.store(out_row + offs_h, (y0 * ir_out0 * w0).to(out_ptr.dtype.element_ty), mask=h_mask)
        if Q_VAL == 3:
            ir_out1 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(y1 * y1, axis=0), float(H)) + rms_eps))
            tl.store(iro_row + 1, ir_out1, eviction_policy="evict_first")
            w1 = tl.load(w_rms_ptr + stride_wrms_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            tl.store(out_row + stride_out_q + offs_h, (y1 * ir_out1 * w1).to(out_ptr.dtype.element_ty), mask=h_mask)

            ir_out2 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(y2 * y2, axis=0), float(H)) + rms_eps))
            tl.store(iro_row + 2, ir_out2, eviction_policy="evict_first")
            w2 = tl.load(w_rms_ptr + 2 * stride_wrms_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            tl.store(
                out_row + 2 * stride_out_q + offs_h, (y2 * ir_out2 * w2).to(out_ptr.dtype.element_ty), mask=h_mask
            )
    else:
        tl.store(out_row + offs_h, y0.to(out_ptr.dtype.element_ty), mask=h_mask)
        if Q_VAL == 3:
            tl.store(out_row + stride_out_q + offs_h, y1.to(out_ptr.dtype.element_ty), mask=h_mask)
            tl.store(out_row + 2 * stride_out_q + offs_h, y2.to(out_ptr.dtype.element_ty), mask=h_mask)


def _bar_split1p_h_dims(h: int) -> tuple[int, int] | None:
    """Return exact zero-pad ``(H_LO, H_HI)`` split when ``H = pow2_lo + pow2_hi`` (e.g. ``2304 = 2048 + 256``)."""
    if h <= 256 or (h & (h - 1)) == 0:
        return None
    h_lo = 1 << (h.bit_length() - 1)
    h_hi = h - h_lo
    if h_hi >= 256 and (h_hi & (h_hi - 1)) == 0:
        return h_lo, h_hi
    return None


@triton.jit(do_not_specialize=["N", "K", "Q_OFF"])
def _fused_bar_rmsnorm_bwd_kernel(
    bs_ptr,
    ps_ptr,
    eb_ptr,
    q_ptr,
    w_rms_ptr,
    dout_ptr,
    dout1_ptr,
    dout2_ptr,
    dres_ptr,
    inv_rms_m_ptr,
    weights_ptr,
    logits_ptr,
    inv_rms_out_ptr,
    da_ptr,
    dbs_ptr,
    deb_ptr,
    dps_ptr,
    dpb_ptr,
    dw_rms_part_ptr,
    gbs_ptr,
    cw_buf_ptr,
    cq_buf_ptr,
    beta_acc_ptr,
    dy_out0_ptr,
    dy_out1_ptr,
    dy_out2_ptr,
    N,
    K,
    Q_OFF,
    stride_bs_n,
    stride_bs_k,
    stride_ps_n,
    stride_eb_n,
    stride_q_row,
    stride_wrms_q,
    stride_dout_n,
    stride_dout1_n,
    stride_dout2_n,
    stride_dout_q,
    stride_dres_n,
    stride_ir_n,
    stride_w_n,
    stride_w_m,
    stride_iro_n,
    stride_dbs_n,
    stride_dbs_k,
    stride_deb_n,
    stride_dps_n,
    stride_dpb_n,
    stride_dwp_s,
    stride_dwp_q,
    stride_gbs_n,
    stride_gbs_k,
    stride_cw_n,
    stride_cw_k,
    stride_ba_n,
    stride_dyo_n,
    scale,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    Q_VAL: tl.constexpr,
    M_PAD: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    HAS_DRES: tl.constexpr,
    STORE_DA: tl.constexpr,
    COMPUTE_DBS: tl.constexpr,
    COMPUTE_DPS: tl.constexpr,
    COMPUTE_DW_RMS: tl.constexpr,
    SKIP_SLOT0: tl.constexpr,
    HAS_EXTRA_BLOCK: tl.constexpr = False,
    COMPUTE_DEB: tl.constexpr = False,
    HAS_SPLIT_DOUT: tl.constexpr = False,
    DUAL_DPS: tl.constexpr = False,
    ACCUM_DBS: tl.constexpr = False,
    DEFER_DBS: tl.constexpr = False,
    STORE_DY: tl.constexpr = False,
):
    """Exact-IEEE fused backward of ``[a+b ->] BlockAttnRes [-> weighted RMSNorm]`` (Theorem 3 single-pass).

    Supports zero-copy split ``(dq, dk, dv)`` pointers (``HAS_SPLIT_DOUT``), dual-dtype ``(dpa, dpb)`` store
    (``DUAL_DPS``), zero-copy read-only ``gbs_ptr`` accumulation (``ACCUM_DBS``), and zero-cat ``extra_block`` slot ``K``.
    """
    row = tl.program_id(0).to(tl.int64)
    ps_idx = K + 1 if HAS_EXTRA_BLOCK else K
    M = ps_idx + 1

    bs_row = bs_ptr + row * stride_bs_n
    ps_row = ps_ptr + row * stride_ps_n
    dout_row = dout_ptr + row * stride_dout_n
    ir_row = inv_rms_m_ptr + row * stride_ir_n
    w_row = weights_ptr + row * stride_w_n
    a_row = logits_ptr + row * stride_w_n
    da_row = da_ptr + row * stride_w_n
    dbs_row = dbs_ptr + row * stride_dbs_n
    dps_row = dps_ptr + row * stride_dps_n
    gbs_row = gbs_ptr + row * stride_gbs_n

    offs_h = tl.arange(0, H_PAD)
    h_mask = offs_h < H
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    is_ps = m_offs == ps_idx

    inv_r_vec = tl.load(ir_row + m_offs, mask=m_mask, other=0.0)
    w0_vec = tl.load(w_row + m_offs * stride_w_m + 0, mask=m_mask, other=0.0)
    if Q_VAL == 3:
        w1_vec = tl.load(w_row + m_offs * stride_w_m + 1, mask=m_mask, other=0.0)
        w2_vec = tl.load(w_row + m_offs * stride_w_m + 2, mask=m_mask, other=0.0)

    # Keep x_ps in registers across reconstruction, dw, and Pass 2b (zero reload of ps!).
    x_ps = tl.load(ps_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)

    # Compute exact FP32 d_y[q] in registers (eliminates F.rms_norm backward + d_y_bar HBM write/read!).
    do0 = tl.load(dout_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    if Q_VAL == 3:
        if HAS_SPLIT_DOUT:
            do1 = tl.load(dout1_ptr + row * stride_dout1_n + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            do2 = tl.load(dout2_ptr + row * stride_dout2_n + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        else:
            do1 = tl.load(dout_row + stride_dout_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            do2 = tl.load(dout_row + 2 * stride_dout_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)

    if HAS_RMSNORM:
        c0_vec = w0_vec * inv_r_vec
        y0 = tl.zeros((H_PAD,), dtype=tl.float32)
        if Q_VAL == 3:
            c1_vec = w1_vec * inv_r_vec
            c2_vec = w2_vec * inv_r_vec
            y1 = tl.zeros((H_PAD,), dtype=tl.float32)
            y2 = tl.zeros((H_PAD,), dtype=tl.float32)
        for m in range(K):
            x = tl.load(bs_row + m * stride_bs_k + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_last").to(
                tl.float32
            )
            is_m = m_offs == m
            y0 += tl.sum(tl.where(is_m, c0_vec, 0.0), axis=0) * x
            if Q_VAL == 3:
                y1 += tl.sum(tl.where(is_m, c1_vec, 0.0), axis=0) * x
                y2 += tl.sum(tl.where(is_m, c2_vec, 0.0), axis=0) * x
        if HAS_EXTRA_BLOCK:
            x_eb = tl.load(
                eb_ptr + row * stride_eb_n + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_last"
            ).to(tl.float32)
            is_eb = m_offs == K
            y0 += tl.sum(tl.where(is_eb, c0_vec, 0.0), axis=0) * x_eb
            if Q_VAL == 3:
                y1 += tl.sum(tl.where(is_eb, c1_vec, 0.0), axis=0) * x_eb
                y2 += tl.sum(tl.where(is_eb, c2_vec, 0.0), axis=0) * x_eb
        y0 += tl.sum(tl.where(is_ps, c0_vec, 0.0), axis=0) * x_ps
        if Q_VAL == 3:
            y1 += tl.sum(tl.where(is_ps, c1_vec, 0.0), axis=0) * x_ps
            y2 += tl.sum(tl.where(is_ps, c2_vec, 0.0), axis=0) * x_ps

        iro_row = inv_rms_out_ptr + row * stride_iro_n
        ir_o0 = tl.load(iro_row + 0)
        wr0 = tl.load(w_rms_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        if COMPUTE_DW_RMS:
            tl.store(
                dw_rms_part_ptr + row * stride_dwp_s + offs_h,
                do0 * y0 * ir_o0,
                mask=h_mask,
                eviction_policy="evict_first",
            )
        g0 = do0 * wr0
        beta_o0 = tl.div_rn(tl.sum(g0 * y0, axis=0), float(H)) * ir_o0 * ir_o0 * ir_o0
        do0 = ir_o0 * g0 - beta_o0 * y0

        if Q_VAL == 3:
            ir_o1 = tl.load(iro_row + 1)
            wr1 = tl.load(w_rms_ptr + stride_wrms_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            if COMPUTE_DW_RMS:
                tl.store(
                    dw_rms_part_ptr + row * stride_dwp_s + stride_dwp_q + offs_h,
                    do1 * y1 * ir_o1,
                    mask=h_mask,
                    eviction_policy="evict_first",
                )
            g1 = do1 * wr1
            beta_o1 = tl.div_rn(tl.sum(g1 * y1, axis=0), float(H)) * ir_o1 * ir_o1 * ir_o1
            do1 = ir_o1 * g1 - beta_o1 * y1

            ir_o2 = tl.load(iro_row + 2)
            wr2 = tl.load(w_rms_ptr + 2 * stride_wrms_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            if COMPUTE_DW_RMS:
                tl.store(
                    dw_rms_part_ptr + row * stride_dwp_s + 2 * stride_dwp_q + offs_h,
                    do2 * y2 * ir_o2,
                    mask=h_mask,
                    eviction_policy="evict_first",
                )
            g2 = do2 * wr2
            beta_o2 = tl.div_rn(tl.sum(g2 * y2, axis=0), float(H)) * ir_o2 * ir_o2 * ir_o2
            do2 = ir_o2 * g2 - beta_o2 * y2
        if DEFER_DBS and STORE_DY:
            tl.store(dy_out0_ptr + row * stride_dyo_n + offs_h, do0, mask=h_mask, eviction_policy="evict_first")
            if Q_VAL == 3:
                tl.store(dy_out1_ptr + row * stride_dyo_n + offs_h, do1, mask=h_mask, eviction_policy="evict_first")
                tl.store(dy_out2_ptr + row * stride_dyo_n + offs_h, do2, mask=h_mask, eviction_policy="evict_first")

    # Pass 1: dw[m, q] = inv_rms[m] * <d_y[q], x[m]> (x[m] is L1-hot from reconstruction above!).
    dw0_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    if Q_VAL == 3:
        dw1_vec = tl.zeros((M_PAD,), dtype=tl.float32)
        dw2_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    for m in range(K):
        x = tl.load(bs_row + m * stride_bs_k + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_last").to(
            tl.float32
        )
        is_m = m_offs == m
        inv_r = tl.sum(tl.where(is_m, inv_r_vec, 0.0), axis=0)
        dw0_vec = tl.where(is_m, tl.sum(x * do0, axis=0) * inv_r, dw0_vec)
        if Q_VAL == 3:
            dw1_vec = tl.where(is_m, tl.sum(x * do1, axis=0) * inv_r, dw1_vec)
            dw2_vec = tl.where(is_m, tl.sum(x * do2, axis=0) * inv_r, dw2_vec)

    if HAS_EXTRA_BLOCK:
        x_eb1 = tl.load(eb_ptr + row * stride_eb_n + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_last").to(
            tl.float32
        )
        is_eb = m_offs == K
        inv_r_eb = tl.sum(tl.where(is_eb, inv_r_vec, 0.0), axis=0)
        dw0_vec = tl.where(is_eb, tl.sum(x_eb1 * do0, axis=0) * inv_r_eb, dw0_vec)
        if Q_VAL == 3:
            dw1_vec = tl.where(is_eb, tl.sum(x_eb1 * do1, axis=0) * inv_r_eb, dw1_vec)
            dw2_vec = tl.where(is_eb, tl.sum(x_eb1 * do2, axis=0) * inv_r_eb, dw2_vec)

    inv_r_ps = tl.sum(tl.where(is_ps, inv_r_vec, 0.0), axis=0)
    dw0_vec = tl.where(is_ps, tl.sum(x_ps * do0, axis=0) * inv_r_ps, dw0_vec)
    if Q_VAL == 3:
        dw1_vec = tl.where(is_ps, tl.sum(x_ps * do1, axis=0) * inv_r_ps, dw1_vec)
        dw2_vec = tl.where(is_ps, tl.sum(x_ps * do2, axis=0) * inv_r_ps, dw2_vec)

    # Theorem 3 exact algebraic elimination of dot_dy_x H-loop.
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
    beta_vec = tl.div_rn(c_vec, float(H)) * inv_r_vec * inv_r_vec
    if DEFER_DBS:
        k_mask = (m_offs < K) & (m_offs >= (1 if SKIP_SLOT0 else 0))
        cw_row = cw_buf_ptr + row * stride_cw_n
        cq_row = cq_buf_ptr + row * stride_cw_n
        tl.store(cw_row + m_offs * stride_cw_k + (Q_OFF + 0), inv_r_vec * w0_vec, mask=k_mask)
        tl.store(cq_row + m_offs * stride_cw_k + (Q_OFF + 0), inv_r_vec * da0_vec * scale, mask=k_mask)
        if Q_VAL == 3:
            tl.store(cw_row + m_offs * stride_cw_k + (Q_OFF + 1), inv_r_vec * w1_vec, mask=k_mask)
            tl.store(cq_row + m_offs * stride_cw_k + (Q_OFF + 1), inv_r_vec * da1_vec * scale, mask=k_mask)
            tl.store(cw_row + m_offs * stride_cw_k + (Q_OFF + 2), inv_r_vec * w2_vec, mask=k_mask)
            tl.store(cq_row + m_offs * stride_cw_k + (Q_OFF + 2), inv_r_vec * da2_vec * scale, mask=k_mask)
        ba_ptrs = beta_acc_ptr + row * stride_ba_n + m_offs
        prev_beta = tl.load(ba_ptrs, mask=k_mask, other=0.0)
        tl.store(ba_ptrs, prev_beta + beta_vec, mask=k_mask)

    # Load queries ONCE for Pass 2a + 2a' + 2b.
    q0 = tl.load(q_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    if Q_VAL == 3:
        q1 = tl.load(q_ptr + stride_q_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + 2 * stride_q_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)

    # Pass 2a: dbs[row, m, h] (0-ULP BF16-rounded += from read-only gbs_ptr when ACCUM_DBS=True).
    if COMPUTE_DBS:
        if SKIP_SLOT0:
            if ACCUM_DBS:
                prev0 = tl.load(gbs_row + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_first").to(
                    dbs_ptr.dtype.element_ty
                )
                tl.store(dbs_row + offs_h, prev0, mask=h_mask, eviction_policy="evict_first")
            else:
                tl.store(
                    dbs_row + offs_h,
                    tl.zeros((H_PAD,), dtype=tl.float32).to(dbs_ptr.dtype.element_ty),
                    mask=h_mask,
                    eviction_policy="evict_first",
                )
        m_start = 1 if SKIP_SLOT0 else 0
        for m in range(m_start, K):
            x = tl.load(bs_row + m * stride_bs_k + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            is_m = m_offs == m
            inv_r = tl.sum(tl.where(is_m, inv_r_vec, 0.0), axis=0)
            beta = tl.sum(tl.where(is_m, beta_vec, 0.0), axis=0)
            wm0 = tl.sum(tl.where(is_m, w0_vec, 0.0), axis=0)
            das0 = tl.sum(tl.where(is_m, da0_vec, 0.0), axis=0) * scale
            dy = wm0 * do0 + das0 * q0
            if Q_VAL == 3:
                wm1 = tl.sum(tl.where(is_m, w1_vec, 0.0), axis=0)
                das1 = tl.sum(tl.where(is_m, da1_vec, 0.0), axis=0) * scale
                wm2 = tl.sum(tl.where(is_m, w2_vec, 0.0), axis=0)
                das2 = tl.sum(tl.where(is_m, da2_vec, 0.0), axis=0) * scale
                dy = dy + wm1 * do1 + das1 * q1 + wm2 * do2 + das2 * q2
            dx = inv_r * dy - beta * x
            if ACCUM_DBS:
                prev = (
                    tl.load(gbs_row + m * stride_gbs_k + offs_h, mask=h_mask, other=0.0, eviction_policy="evict_first")
                    .to(dbs_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                dx = prev + dx.to(dbs_ptr.dtype.element_ty).to(tl.float32)
            tl.store(
                dbs_row + m * stride_dbs_k + offs_h,
                dx.to(dbs_ptr.dtype.element_ty),
                mask=h_mask,
                eviction_policy="evict_first",
            )

    # Pass 2a': deb[row, h] for extra_block slot K (eliminates CatBackward0 slice copy!).
    if HAS_EXTRA_BLOCK and COMPUTE_DEB:
        x_eb2 = tl.load(eb_ptr + row * stride_eb_n + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        is_eb = m_offs == K
        inv_r_eb2 = tl.sum(tl.where(is_eb, inv_r_vec, 0.0), axis=0)
        beta_eb = tl.sum(tl.where(is_eb, beta_vec, 0.0), axis=0)
        wm0 = tl.sum(tl.where(is_eb, w0_vec, 0.0), axis=0)
        das0 = tl.sum(tl.where(is_eb, da0_vec, 0.0), axis=0) * scale
        dy_eb = wm0 * do0 + das0 * q0
        if Q_VAL == 3:
            wm1 = tl.sum(tl.where(is_eb, w1_vec, 0.0), axis=0)
            das1 = tl.sum(tl.where(is_eb, da1_vec, 0.0), axis=0) * scale
            wm2 = tl.sum(tl.where(is_eb, w2_vec, 0.0), axis=0)
            das2 = tl.sum(tl.where(is_eb, da2_vec, 0.0), axis=0) * scale
            dy_eb = dy_eb + wm1 * do1 + das1 * q1 + wm2 * do2 + das2 * q2
        dx_eb = inv_r_eb2 * dy_eb - beta_eb * x_eb2
        tl.store(
            deb_ptr + row * stride_deb_n + offs_h,
            dx_eb.to(deb_ptr.dtype.element_ty),
            mask=h_mask,
            eviction_policy="evict_first",
        )

    # Pass 2b: dps[row, h] (+ dres if HAS_DRES, using register-resident x_ps; dual-dtype if DUAL_DPS).
    if COMPUTE_DPS:
        beta_ps = tl.sum(tl.where(is_ps, beta_vec, 0.0), axis=0)
        wm0 = tl.sum(tl.where(is_ps, w0_vec, 0.0), axis=0)
        das0 = tl.sum(tl.where(is_ps, da0_vec, 0.0), axis=0) * scale
        dy = wm0 * do0 + das0 * q0
        if Q_VAL == 3:
            wm1 = tl.sum(tl.where(is_ps, w1_vec, 0.0), axis=0)
            das1 = tl.sum(tl.where(is_ps, da1_vec, 0.0), axis=0) * scale
            wm2 = tl.sum(tl.where(is_ps, w2_vec, 0.0), axis=0)
            das2 = tl.sum(tl.where(is_ps, da2_vec, 0.0), axis=0) * scale
            dy = dy + wm1 * do1 + das1 * q1 + wm2 * do2 + das2 * q2
        dx_ps = inv_r_ps * dy - beta_ps * x_ps
        if HAS_DRES:
            dx_ps = dx_ps + tl.load(dres_ptr + row * stride_dres_n + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        tl.store(dps_row + offs_h, dx_ps.to(dps_ptr.dtype.element_ty), mask=h_mask, eviction_policy="evict_first")
        if DUAL_DPS:
            tl.store(
                dpb_ptr + row * stride_dpb_n + offs_h,
                dx_ps.to(dpb_ptr.dtype.element_ty),
                mask=h_mask,
                eviction_policy="evict_first",
            )


@triton.jit(do_not_specialize=["N", "K", "Q_OFF"])
def _fused_bar_rmsnorm_bwd_split1p_kernel(
    bs_ptr,
    ps_ptr,
    eb_ptr,
    q_ptr,
    w_rms_ptr,
    dout_ptr,
    dout1_ptr,
    dout2_ptr,
    dres_ptr,
    inv_rms_m_ptr,
    weights_ptr,
    logits_ptr,
    inv_rms_out_ptr,
    da_ptr,
    dbs_ptr,
    deb_ptr,
    dps_ptr,
    dpb_ptr,
    dw_rms_part_ptr,
    gbs_ptr,
    cw_buf_ptr,
    cq_buf_ptr,
    beta_acc_ptr,
    dy_out0_ptr,
    dy_out1_ptr,
    dy_out2_ptr,
    N,
    K,
    Q_OFF,
    stride_bs_n,
    stride_bs_k,
    stride_ps_n,
    stride_eb_n,
    stride_q_row,
    stride_wrms_q,
    stride_dout_n,
    stride_dout1_n,
    stride_dout2_n,
    stride_dout_q,
    stride_dres_n,
    stride_ir_n,
    stride_w_n,
    stride_w_m,
    stride_iro_n,
    stride_dbs_n,
    stride_dbs_k,
    stride_deb_n,
    stride_dps_n,
    stride_dpb_n,
    stride_dwp_s,
    stride_dwp_q,
    stride_gbs_n,
    stride_gbs_k,
    stride_cw_n,
    stride_cw_k,
    stride_ba_n,
    stride_dyo_n,
    scale,
    H: tl.constexpr,
    H_LO: tl.constexpr,
    H_HI: tl.constexpr,
    Q_VAL: tl.constexpr,
    M_PAD: tl.constexpr,
    HAS_RMSNORM: tl.constexpr,
    HAS_DRES: tl.constexpr,
    STORE_DA: tl.constexpr,
    COMPUTE_DBS: tl.constexpr,
    COMPUTE_DPS: tl.constexpr,
    COMPUTE_DW_RMS: tl.constexpr,
    SKIP_SLOT0: tl.constexpr,
    HAS_EXTRA_BLOCK: tl.constexpr = False,
    COMPUTE_DEB: tl.constexpr = False,
    HAS_SPLIT_DOUT: tl.constexpr = False,
    DUAL_DPS: tl.constexpr = False,
    ACCUM_DBS: tl.constexpr = False,
    ALIGNED_H8: tl.constexpr = True,
    DEFER_DBS: tl.constexpr = False,
    STORE_DY: tl.constexpr = False,
):
    """Zero-dead-lane ``split1p`` exact-IEEE BAR[+RMSNorm] backward (e.g. ``2048+256=2304``), 0% masked lanes."""
    row = tl.program_id(0).to(tl.int64)
    ps_idx = K + 1 if HAS_EXTRA_BLOCK else K
    M = ps_idx + 1

    s_bs_n = tl.multiple_of(stride_bs_n.to(tl.int64), 8) if ALIGNED_H8 else stride_bs_n.to(tl.int64)
    s_bs_k = tl.multiple_of(stride_bs_k.to(tl.int64), 8) if ALIGNED_H8 else stride_bs_k.to(tl.int64)
    s_ps_n = tl.multiple_of(stride_ps_n.to(tl.int64), 8) if ALIGNED_H8 else stride_ps_n.to(tl.int64)
    s_eb_n = tl.multiple_of(stride_eb_n.to(tl.int64), 8) if ALIGNED_H8 else stride_eb_n.to(tl.int64)
    s_do_n = tl.multiple_of(stride_dout_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dout_n.to(tl.int64)
    s_do1_n = tl.multiple_of(stride_dout1_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dout1_n.to(tl.int64)
    s_do2_n = tl.multiple_of(stride_dout2_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dout2_n.to(tl.int64)
    s_do_q = tl.multiple_of(stride_dout_q.to(tl.int64), 8) if ALIGNED_H8 else stride_dout_q.to(tl.int64)
    s_dres_n = tl.multiple_of(stride_dres_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dres_n.to(tl.int64)
    s_dbs_n = tl.multiple_of(stride_dbs_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dbs_n.to(tl.int64)
    s_dbs_k = tl.multiple_of(stride_dbs_k.to(tl.int64), 8) if ALIGNED_H8 else stride_dbs_k.to(tl.int64)
    s_deb_n = tl.multiple_of(stride_deb_n.to(tl.int64), 8) if ALIGNED_H8 else stride_deb_n.to(tl.int64)
    s_dps_n = tl.multiple_of(stride_dps_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dps_n.to(tl.int64)
    s_dpb_n = tl.multiple_of(stride_dpb_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dpb_n.to(tl.int64)
    s_gbs_n = tl.multiple_of(stride_gbs_n.to(tl.int64), 8) if ALIGNED_H8 else stride_gbs_n.to(tl.int64)
    s_gbs_k = tl.multiple_of(stride_gbs_k.to(tl.int64), 8) if ALIGNED_H8 else stride_gbs_k.to(tl.int64)
    s_dyo_n = tl.multiple_of(stride_dyo_n.to(tl.int64), 8) if ALIGNED_H8 else stride_dyo_n.to(tl.int64)

    bs_row = bs_ptr + row * s_bs_n
    ps_row = ps_ptr + row * s_ps_n
    dout_row = dout_ptr + row * s_do_n
    ir_row = inv_rms_m_ptr + row * stride_ir_n
    w_row = weights_ptr + row * stride_w_n
    a_row = logits_ptr + row * stride_w_n
    da_row = da_ptr + row * stride_w_n
    dbs_row = dbs_ptr + row * s_dbs_n
    dps_row = dps_ptr + row * s_dps_n
    gbs_row = gbs_ptr + row * s_gbs_n

    o_lo = tl.max_contiguous(tl.multiple_of(tl.arange(0, H_LO), 16), 16)
    o_hi = H_LO + tl.max_contiguous(tl.multiple_of(tl.arange(0, H_HI), 16), 16)
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    is_ps = m_offs == ps_idx

    inv_r_vec = tl.load(ir_row + m_offs, mask=m_mask, other=0.0)
    w0_vec = tl.load(w_row + m_offs * stride_w_m + 0, mask=m_mask, other=0.0)
    if Q_VAL == 3:
        w1_vec = tl.load(w_row + m_offs * stride_w_m + 1, mask=m_mask, other=0.0)
        w2_vec = tl.load(w_row + m_offs * stride_w_m + 2, mask=m_mask, other=0.0)

    x_ps_lo = tl.load(ps_row + o_lo).to(tl.float32)
    x_ps_hi = tl.load(ps_row + o_hi).to(tl.float32)

    do0_lo = tl.load(dout_row + o_lo).to(tl.float32)
    do0_hi = tl.load(dout_row + o_hi).to(tl.float32)
    if Q_VAL == 3:
        if HAS_SPLIT_DOUT:
            do1_lo = tl.load(dout1_ptr + row * s_do1_n + o_lo).to(tl.float32)
            do1_hi = tl.load(dout1_ptr + row * s_do1_n + o_hi).to(tl.float32)
            do2_lo = tl.load(dout2_ptr + row * s_do2_n + o_lo).to(tl.float32)
            do2_hi = tl.load(dout2_ptr + row * s_do2_n + o_hi).to(tl.float32)
        else:
            do1_lo = tl.load(dout_row + s_do_q + o_lo).to(tl.float32)
            do1_hi = tl.load(dout_row + s_do_q + o_hi).to(tl.float32)
            do2_lo = tl.load(dout_row + 2 * s_do_q + o_lo).to(tl.float32)
            do2_hi = tl.load(dout_row + 2 * s_do_q + o_hi).to(tl.float32)

    if HAS_RMSNORM:
        c0_vec = w0_vec * inv_r_vec
        y0_lo = tl.zeros((H_LO,), dtype=tl.float32)
        y0_hi = tl.zeros((H_HI,), dtype=tl.float32)
        if Q_VAL == 3:
            c1_vec = w1_vec * inv_r_vec
            c2_vec = w2_vec * inv_r_vec
            y1_lo = tl.zeros((H_LO,), dtype=tl.float32)
            y1_hi = tl.zeros((H_HI,), dtype=tl.float32)
            y2_lo = tl.zeros((H_LO,), dtype=tl.float32)
            y2_hi = tl.zeros((H_HI,), dtype=tl.float32)
        for m in range(K):
            x_lo = tl.load(bs_row + m * s_bs_k + o_lo, eviction_policy="evict_last").to(tl.float32)
            x_hi = tl.load(bs_row + m * s_bs_k + o_hi, eviction_policy="evict_last").to(tl.float32)
            is_m = m_offs == m
            c0_m = tl.sum(tl.where(is_m, c0_vec, 0.0), axis=0)
            y0_lo += c0_m * x_lo
            y0_hi += c0_m * x_hi
            if Q_VAL == 3:
                c1_m = tl.sum(tl.where(is_m, c1_vec, 0.0), axis=0)
                c2_m = tl.sum(tl.where(is_m, c2_vec, 0.0), axis=0)
                y1_lo += c1_m * x_lo
                y1_hi += c1_m * x_hi
                y2_lo += c2_m * x_lo
                y2_hi += c2_m * x_hi
        if HAS_EXTRA_BLOCK:
            x_eb_lo = tl.load(eb_ptr + row * s_eb_n + o_lo, eviction_policy="evict_last").to(tl.float32)
            x_eb_hi = tl.load(eb_ptr + row * s_eb_n + o_hi, eviction_policy="evict_last").to(tl.float32)
            is_eb = m_offs == K
            c0_eb = tl.sum(tl.where(is_eb, c0_vec, 0.0), axis=0)
            y0_lo += c0_eb * x_eb_lo
            y0_hi += c0_eb * x_eb_hi
            if Q_VAL == 3:
                c1_eb = tl.sum(tl.where(is_eb, c1_vec, 0.0), axis=0)
                c2_eb = tl.sum(tl.where(is_eb, c2_vec, 0.0), axis=0)
                y1_lo += c1_eb * x_eb_lo
                y1_hi += c1_eb * x_eb_hi
                y2_lo += c2_eb * x_eb_lo
                y2_hi += c2_eb * x_eb_hi
        c0_ps = tl.sum(tl.where(is_ps, c0_vec, 0.0), axis=0)
        y0_lo += c0_ps * x_ps_lo
        y0_hi += c0_ps * x_ps_hi
        if Q_VAL == 3:
            c1_ps = tl.sum(tl.where(is_ps, c1_vec, 0.0), axis=0)
            c2_ps = tl.sum(tl.where(is_ps, c2_vec, 0.0), axis=0)
            y1_lo += c1_ps * x_ps_lo
            y1_hi += c1_ps * x_ps_hi
            y2_lo += c2_ps * x_ps_lo
            y2_hi += c2_ps * x_ps_hi

        iro_row = inv_rms_out_ptr + row * stride_iro_n
        ir_o0 = tl.load(iro_row + 0)
        wr0_lo = tl.load(w_rms_ptr + o_lo).to(tl.float32)
        wr0_hi = tl.load(w_rms_ptr + o_hi).to(tl.float32)
        if COMPUTE_DW_RMS:
            tl.store(
                dw_rms_part_ptr + row * stride_dwp_s + o_lo, do0_lo * y0_lo * ir_o0, eviction_policy="evict_first"
            )
            tl.store(
                dw_rms_part_ptr + row * stride_dwp_s + o_hi, do0_hi * y0_hi * ir_o0, eviction_policy="evict_first"
            )
        g0_lo = do0_lo * wr0_lo
        g0_hi = do0_hi * wr0_hi
        dot_o0 = tl.sum(g0_lo * y0_lo, axis=0) + tl.sum(g0_hi * y0_hi, axis=0)
        beta_o0 = tl.div_rn(dot_o0, float(H)) * ir_o0 * ir_o0 * ir_o0
        do0_lo = ir_o0 * g0_lo - beta_o0 * y0_lo
        do0_hi = ir_o0 * g0_hi - beta_o0 * y0_hi

        if Q_VAL == 3:
            ir_o1 = tl.load(iro_row + 1)
            wr1_lo = tl.load(w_rms_ptr + stride_wrms_q + o_lo).to(tl.float32)
            wr1_hi = tl.load(w_rms_ptr + stride_wrms_q + o_hi).to(tl.float32)
            if COMPUTE_DW_RMS:
                tl.store(
                    dw_rms_part_ptr + row * stride_dwp_s + stride_dwp_q + o_lo,
                    do1_lo * y1_lo * ir_o1,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dw_rms_part_ptr + row * stride_dwp_s + stride_dwp_q + o_hi,
                    do1_hi * y1_hi * ir_o1,
                    eviction_policy="evict_first",
                )
            g1_lo = do1_lo * wr1_lo
            g1_hi = do1_hi * wr1_hi
            dot_o1 = tl.sum(g1_lo * y1_lo, axis=0) + tl.sum(g1_hi * y1_hi, axis=0)
            beta_o1 = tl.div_rn(dot_o1, float(H)) * ir_o1 * ir_o1 * ir_o1
            do1_lo = ir_o1 * g1_lo - beta_o1 * y1_lo
            do1_hi = ir_o1 * g1_hi - beta_o1 * y1_hi

            ir_o2 = tl.load(iro_row + 2)
            wr2_lo = tl.load(w_rms_ptr + 2 * stride_wrms_q + o_lo).to(tl.float32)
            wr2_hi = tl.load(w_rms_ptr + 2 * stride_wrms_q + o_hi).to(tl.float32)
            if COMPUTE_DW_RMS:
                tl.store(
                    dw_rms_part_ptr + row * stride_dwp_s + 2 * stride_dwp_q + o_lo,
                    do2_lo * y2_lo * ir_o2,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dw_rms_part_ptr + row * stride_dwp_s + 2 * stride_dwp_q + o_hi,
                    do2_hi * y2_hi * ir_o2,
                    eviction_policy="evict_first",
                )
            g2_lo = do2_lo * wr2_lo
            g2_hi = do2_hi * wr2_hi
            dot_o2 = tl.sum(g2_lo * y2_lo, axis=0) + tl.sum(g2_hi * y2_hi, axis=0)
            beta_o2 = tl.div_rn(dot_o2, float(H)) * ir_o2 * ir_o2 * ir_o2
            do2_lo = ir_o2 * g2_lo - beta_o2 * y2_lo
            do2_hi = ir_o2 * g2_hi - beta_o2 * y2_hi
        if DEFER_DBS and STORE_DY:
            tl.store(dy_out0_ptr + row * s_dyo_n + o_lo, do0_lo, eviction_policy="evict_first")
            tl.store(dy_out0_ptr + row * s_dyo_n + o_hi, do0_hi, eviction_policy="evict_first")
            if Q_VAL == 3:
                tl.store(dy_out1_ptr + row * s_dyo_n + o_lo, do1_lo, eviction_policy="evict_first")
                tl.store(dy_out1_ptr + row * s_dyo_n + o_hi, do1_hi, eviction_policy="evict_first")
                tl.store(dy_out2_ptr + row * s_dyo_n + o_lo, do2_lo, eviction_policy="evict_first")
                tl.store(dy_out2_ptr + row * s_dyo_n + o_hi, do2_hi, eviction_policy="evict_first")

    dw0_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    if Q_VAL == 3:
        dw1_vec = tl.zeros((M_PAD,), dtype=tl.float32)
        dw2_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    for m in range(K):
        x_lo = tl.load(bs_row + m * s_bs_k + o_lo, eviction_policy="evict_last").to(tl.float32)
        x_hi = tl.load(bs_row + m * s_bs_k + o_hi, eviction_policy="evict_last").to(tl.float32)
        is_m = m_offs == m
        inv_r = tl.sum(tl.where(is_m, inv_r_vec, 0.0), axis=0)
        dw0_vec = tl.where(is_m, (tl.sum(x_lo * do0_lo, axis=0) + tl.sum(x_hi * do0_hi, axis=0)) * inv_r, dw0_vec)
        if Q_VAL == 3:
            dw1_vec = tl.where(is_m, (tl.sum(x_lo * do1_lo, axis=0) + tl.sum(x_hi * do1_hi, axis=0)) * inv_r, dw1_vec)
            dw2_vec = tl.where(is_m, (tl.sum(x_lo * do2_lo, axis=0) + tl.sum(x_hi * do2_hi, axis=0)) * inv_r, dw2_vec)

    if HAS_EXTRA_BLOCK:
        x_eb1_lo = tl.load(eb_ptr + row * s_eb_n + o_lo, eviction_policy="evict_last").to(tl.float32)
        x_eb1_hi = tl.load(eb_ptr + row * s_eb_n + o_hi, eviction_policy="evict_last").to(tl.float32)
        is_eb = m_offs == K
        inv_r_eb = tl.sum(tl.where(is_eb, inv_r_vec, 0.0), axis=0)
        dw0_vec = tl.where(
            is_eb, (tl.sum(x_eb1_lo * do0_lo, axis=0) + tl.sum(x_eb1_hi * do0_hi, axis=0)) * inv_r_eb, dw0_vec
        )
        if Q_VAL == 3:
            dw1_vec = tl.where(
                is_eb, (tl.sum(x_eb1_lo * do1_lo, axis=0) + tl.sum(x_eb1_hi * do1_hi, axis=0)) * inv_r_eb, dw1_vec
            )
            dw2_vec = tl.where(
                is_eb, (tl.sum(x_eb1_lo * do2_lo, axis=0) + tl.sum(x_eb1_hi * do2_hi, axis=0)) * inv_r_eb, dw2_vec
            )

    inv_r_ps = tl.sum(tl.where(is_ps, inv_r_vec, 0.0), axis=0)
    dw0_vec = tl.where(
        is_ps, (tl.sum(x_ps_lo * do0_lo, axis=0) + tl.sum(x_ps_hi * do0_hi, axis=0)) * inv_r_ps, dw0_vec
    )
    if Q_VAL == 3:
        dw1_vec = tl.where(
            is_ps, (tl.sum(x_ps_lo * do1_lo, axis=0) + tl.sum(x_ps_hi * do1_hi, axis=0)) * inv_r_ps, dw1_vec
        )
        dw2_vec = tl.where(
            is_ps, (tl.sum(x_ps_lo * do2_lo, axis=0) + tl.sum(x_ps_hi * do2_hi, axis=0)) * inv_r_ps, dw2_vec
        )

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
    beta_vec = tl.div_rn(c_vec, float(H)) * inv_r_vec * inv_r_vec
    if DEFER_DBS:
        k_mask = (m_offs < K) & (m_offs >= (1 if SKIP_SLOT0 else 0))
        cw_row = cw_buf_ptr + row * stride_cw_n
        cq_row = cq_buf_ptr + row * stride_cw_n
        tl.store(cw_row + m_offs * stride_cw_k + (Q_OFF + 0), inv_r_vec * w0_vec, mask=k_mask)
        tl.store(cq_row + m_offs * stride_cw_k + (Q_OFF + 0), inv_r_vec * da0_vec * scale, mask=k_mask)
        if Q_VAL == 3:
            tl.store(cw_row + m_offs * stride_cw_k + (Q_OFF + 1), inv_r_vec * w1_vec, mask=k_mask)
            tl.store(cq_row + m_offs * stride_cw_k + (Q_OFF + 1), inv_r_vec * da1_vec * scale, mask=k_mask)
            tl.store(cw_row + m_offs * stride_cw_k + (Q_OFF + 2), inv_r_vec * w2_vec, mask=k_mask)
            tl.store(cq_row + m_offs * stride_cw_k + (Q_OFF + 2), inv_r_vec * da2_vec * scale, mask=k_mask)
        ba_ptrs = beta_acc_ptr + row * stride_ba_n + m_offs
        prev_beta = tl.load(ba_ptrs, mask=k_mask, other=0.0)
        tl.store(ba_ptrs, prev_beta + beta_vec, mask=k_mask)

    q0_lo = tl.load(q_ptr + o_lo).to(tl.float32)
    q0_hi = tl.load(q_ptr + o_hi).to(tl.float32)
    if Q_VAL == 3:
        q1_lo = tl.load(q_ptr + stride_q_row + o_lo).to(tl.float32)
        q1_hi = tl.load(q_ptr + stride_q_row + o_hi).to(tl.float32)
        q2_lo = tl.load(q_ptr + 2 * stride_q_row + o_lo).to(tl.float32)
        q2_hi = tl.load(q_ptr + 2 * stride_q_row + o_hi).to(tl.float32)

    if COMPUTE_DBS:
        if SKIP_SLOT0:
            if ACCUM_DBS:
                p0_lo = tl.load(gbs_row + o_lo, eviction_policy="evict_first").to(dbs_ptr.dtype.element_ty)
                p0_hi = tl.load(gbs_row + o_hi, eviction_policy="evict_first").to(dbs_ptr.dtype.element_ty)
                tl.store(dbs_row + o_lo, p0_lo, eviction_policy="evict_first")
                tl.store(dbs_row + o_hi, p0_hi, eviction_policy="evict_first")
            else:
                tl.store(
                    dbs_row + o_lo,
                    tl.zeros((H_LO,), dtype=tl.float32).to(dbs_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
                tl.store(
                    dbs_row + o_hi,
                    tl.zeros((H_HI,), dtype=tl.float32).to(dbs_ptr.dtype.element_ty),
                    eviction_policy="evict_first",
                )
        m_start = 1 if SKIP_SLOT0 else 0
        for m in range(m_start, K):
            x_lo = tl.load(bs_row + m * s_bs_k + o_lo).to(tl.float32)
            x_hi = tl.load(bs_row + m * s_bs_k + o_hi).to(tl.float32)
            is_m = m_offs == m
            inv_r = tl.sum(tl.where(is_m, inv_r_vec, 0.0), axis=0)
            beta = tl.sum(tl.where(is_m, beta_vec, 0.0), axis=0)
            wm0 = tl.sum(tl.where(is_m, w0_vec, 0.0), axis=0)
            das0 = tl.sum(tl.where(is_m, da0_vec, 0.0), axis=0) * scale
            dy_lo = wm0 * do0_lo + das0 * q0_lo
            dy_hi = wm0 * do0_hi + das0 * q0_hi
            if Q_VAL == 3:
                wm1 = tl.sum(tl.where(is_m, w1_vec, 0.0), axis=0)
                das1 = tl.sum(tl.where(is_m, da1_vec, 0.0), axis=0) * scale
                wm2 = tl.sum(tl.where(is_m, w2_vec, 0.0), axis=0)
                das2 = tl.sum(tl.where(is_m, da2_vec, 0.0), axis=0) * scale
                dy_lo = dy_lo + wm1 * do1_lo + das1 * q1_lo + wm2 * do2_lo + das2 * q2_lo
                dy_hi = dy_hi + wm1 * do1_hi + das1 * q1_hi + wm2 * do2_hi + das2 * q2_hi
            dx_lo = inv_r * dy_lo - beta * x_lo
            dx_hi = inv_r * dy_hi - beta * x_hi
            if ACCUM_DBS:
                p_lo = (
                    tl.load(gbs_row + m * s_gbs_k + o_lo, eviction_policy="evict_first")
                    .to(dbs_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                p_hi = (
                    tl.load(gbs_row + m * s_gbs_k + o_hi, eviction_policy="evict_first")
                    .to(dbs_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                dx_lo = p_lo + dx_lo.to(dbs_ptr.dtype.element_ty).to(tl.float32)
                dx_hi = p_hi + dx_hi.to(dbs_ptr.dtype.element_ty).to(tl.float32)
            tl.store(dbs_row + m * s_dbs_k + o_lo, dx_lo.to(dbs_ptr.dtype.element_ty), eviction_policy="evict_first")
            tl.store(dbs_row + m * s_dbs_k + o_hi, dx_hi.to(dbs_ptr.dtype.element_ty), eviction_policy="evict_first")

    if HAS_EXTRA_BLOCK and COMPUTE_DEB:
        x_eb2_lo = tl.load(eb_ptr + row * s_eb_n + o_lo).to(tl.float32)
        x_eb2_hi = tl.load(eb_ptr + row * s_eb_n + o_hi).to(tl.float32)
        is_eb = m_offs == K
        inv_r_eb2 = tl.sum(tl.where(is_eb, inv_r_vec, 0.0), axis=0)
        beta_eb = tl.sum(tl.where(is_eb, beta_vec, 0.0), axis=0)
        wm0 = tl.sum(tl.where(is_eb, w0_vec, 0.0), axis=0)
        das0 = tl.sum(tl.where(is_eb, da0_vec, 0.0), axis=0) * scale
        dy_eb_lo = wm0 * do0_lo + das0 * q0_lo
        dy_eb_hi = wm0 * do0_hi + das0 * q0_hi
        if Q_VAL == 3:
            wm1 = tl.sum(tl.where(is_eb, w1_vec, 0.0), axis=0)
            das1 = tl.sum(tl.where(is_eb, da1_vec, 0.0), axis=0) * scale
            wm2 = tl.sum(tl.where(is_eb, w2_vec, 0.0), axis=0)
            das2 = tl.sum(tl.where(is_eb, da2_vec, 0.0), axis=0) * scale
            dy_eb_lo = dy_eb_lo + wm1 * do1_lo + das1 * q1_lo + wm2 * do2_lo + das2 * q2_lo
            dy_eb_hi = dy_eb_hi + wm1 * do1_hi + das1 * q1_hi + wm2 * do2_hi + das2 * q2_hi
        dx_eb_lo = inv_r_eb2 * dy_eb_lo - beta_eb * x_eb2_lo
        dx_eb_hi = inv_r_eb2 * dy_eb_hi - beta_eb * x_eb2_hi
        tl.store(deb_ptr + row * s_deb_n + o_lo, dx_eb_lo.to(deb_ptr.dtype.element_ty), eviction_policy="evict_first")
        tl.store(deb_ptr + row * s_deb_n + o_hi, dx_eb_hi.to(deb_ptr.dtype.element_ty), eviction_policy="evict_first")

    if COMPUTE_DPS:
        beta_ps = tl.sum(tl.where(is_ps, beta_vec, 0.0), axis=0)
        wm0 = tl.sum(tl.where(is_ps, w0_vec, 0.0), axis=0)
        das0 = tl.sum(tl.where(is_ps, da0_vec, 0.0), axis=0) * scale
        dy_ps_lo = wm0 * do0_lo + das0 * q0_lo
        dy_ps_hi = wm0 * do0_hi + das0 * q0_hi
        if Q_VAL == 3:
            wm1 = tl.sum(tl.where(is_ps, w1_vec, 0.0), axis=0)
            das1 = tl.sum(tl.where(is_ps, da1_vec, 0.0), axis=0) * scale
            wm2 = tl.sum(tl.where(is_ps, w2_vec, 0.0), axis=0)
            das2 = tl.sum(tl.where(is_ps, da2_vec, 0.0), axis=0) * scale
            dy_ps_lo = dy_ps_lo + wm1 * do1_lo + das1 * q1_lo + wm2 * do2_lo + das2 * q2_lo
            dy_ps_hi = dy_ps_hi + wm1 * do1_hi + das1 * q1_hi + wm2 * do2_hi + das2 * q2_hi
        dx_ps_lo = inv_r_ps * dy_ps_lo - beta_ps * x_ps_lo
        dx_ps_hi = inv_r_ps * dy_ps_hi - beta_ps * x_ps_hi
        if HAS_DRES:
            dx_ps_lo = dx_ps_lo + tl.load(dres_ptr + row * s_dres_n + o_lo).to(tl.float32)
            dx_ps_hi = dx_ps_hi + tl.load(dres_ptr + row * s_dres_n + o_hi).to(tl.float32)
        tl.store(dps_row + o_lo, dx_ps_lo.to(dps_ptr.dtype.element_ty), eviction_policy="evict_first")
        tl.store(dps_row + o_hi, dx_ps_hi.to(dps_ptr.dtype.element_ty), eviction_policy="evict_first")
        if DUAL_DPS:
            tl.store(
                dpb_ptr + row * s_dpb_n + o_lo, dx_ps_lo.to(dpb_ptr.dtype.element_ty), eviction_policy="evict_first"
            )
            tl.store(
                dpb_ptr + row * s_dpb_n + o_hi, dx_ps_hi.to(dpb_ptr.dtype.element_ty), eviction_policy="evict_first"
            )


@triton.jit
def _load_dy_slot(
    slot: tl.constexpr,
    base_off,
    o_h,
    h_mask,
    EVEN_H: tl.constexpr,
    dy0_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    dy4_ptr,
    dy5_ptr,
    dy6_ptr,
    dy7_ptr,
    dy8_ptr,
    dy9_ptr,
    dy10_ptr,
    dy11_ptr,
    dy12_ptr,
    dy13_ptr,
    dy14_ptr,
    dy15_ptr,
):
    if slot == 0:
        ptr = dy0_ptr + base_off
    elif slot == 1:
        ptr = dy1_ptr + base_off
    elif slot == 2:
        ptr = dy2_ptr + base_off
    elif slot == 3:
        ptr = dy3_ptr + base_off
    elif slot == 4:
        ptr = dy4_ptr + base_off
    elif slot == 5:
        ptr = dy5_ptr + base_off
    elif slot == 6:
        ptr = dy6_ptr + base_off
    elif slot == 7:
        ptr = dy7_ptr + base_off
    elif slot == 8:
        ptr = dy8_ptr + base_off
    elif slot == 9:
        ptr = dy9_ptr + base_off
    elif slot == 10:
        ptr = dy10_ptr + base_off
    elif slot == 11:
        ptr = dy11_ptr + base_off
    elif slot == 12:
        ptr = dy12_ptr + base_off
    elif slot == 13:
        ptr = dy13_ptr + base_off
    elif slot == 14:
        ptr = dy14_ptr + base_off
    else:
        ptr = dy15_ptr + base_off
    if EVEN_H:
        return tl.load(ptr + o_h).to(tl.float32)
    return tl.load(ptr + o_h, mask=h_mask, other=0.0).to(tl.float32)


@triton.jit
def _flush_db_slot(
    acc_j,
    j,
    row,
    offs_h,
    h_mask,
    EVEN_H: tl.constexpr,
    bs_ptr,
    gbs_ptr,
    dbs_ptr,
    beta_acc_ptr,
    s_bs_n,
    s_bs_k,
    s_gbs_n,
    s_gbs_k,
    s_dbs_n,
    s_dbs_k,
    stride_ba_n,
    HAS_GBS: tl.constexpr,
    ZERO_SLOT: tl.constexpr = False,
):
    if ZERO_SLOT:
        if HAS_GBS:
            if EVEN_H:
                dx = tl.load(gbs_ptr + row * s_gbs_n + j * s_gbs_k + offs_h).to(dbs_ptr.dtype.element_ty)
            else:
                dx = tl.load(gbs_ptr + row * s_gbs_n + j * s_gbs_k + offs_h, mask=h_mask, other=0.0).to(
                    dbs_ptr.dtype.element_ty
                )
            if EVEN_H:
                tl.store(dbs_ptr + row * s_dbs_n + j * s_dbs_k + offs_h, dx, eviction_policy="evict_first")
            else:
                tl.store(
                    dbs_ptr + row * s_dbs_n + j * s_dbs_k + offs_h, dx, mask=h_mask, eviction_policy="evict_first"
                )
        else:
            z = tl.zeros(offs_h.shape, dtype=tl.float32).to(dbs_ptr.dtype.element_ty)
            if EVEN_H:
                tl.store(dbs_ptr + row * s_dbs_n + j * s_dbs_k + offs_h, z, eviction_policy="evict_first")
            else:
                tl.store(dbs_ptr + row * s_dbs_n + j * s_dbs_k + offs_h, z, mask=h_mask, eviction_policy="evict_first")
        return

    if EVEN_H:
        b_j = tl.load(bs_ptr + row * s_bs_n + j * s_bs_k + offs_h).to(tl.float32)
    else:
        b_j = tl.load(bs_ptr + row * s_bs_n + j * s_bs_k + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    beta_j = tl.load(beta_acc_ptr + row * stride_ba_n + j)
    dx = acc_j - beta_j * b_j
    if HAS_GBS:
        if EVEN_H:
            prev = tl.load(gbs_ptr + row * s_gbs_n + j * s_gbs_k + offs_h).to(dbs_ptr.dtype.element_ty).to(tl.float32)
        else:
            prev = (
                tl.load(gbs_ptr + row * s_gbs_n + j * s_gbs_k + offs_h, mask=h_mask, other=0.0)
                .to(dbs_ptr.dtype.element_ty)
                .to(tl.float32)
            )
        dx = prev + dx
    if EVEN_H:
        tl.store(
            dbs_ptr + row * s_dbs_n + j * s_dbs_k + offs_h,
            dx.to(dbs_ptr.dtype.element_ty),
            eviction_policy="evict_first",
        )
    else:
        tl.store(
            dbs_ptr + row * s_dbs_n + j * s_dbs_k + offs_h,
            dx.to(dbs_ptr.dtype.element_ty),
            mask=h_mask,
            eviction_policy="evict_first",
        )


@triton.jit(do_not_specialize=["N", "K"])
def _bar_deferred_db_flush_kernel(
    dy0_ptr,
    dy1_ptr,
    dy2_ptr,
    dy3_ptr,
    dy4_ptr,
    dy5_ptr,
    dy6_ptr,
    dy7_ptr,
    dy8_ptr,
    dy9_ptr,
    dy10_ptr,
    dy11_ptr,
    dy12_ptr,
    dy13_ptr,
    dy14_ptr,
    dy15_ptr,
    q_all_ptr,
    bs_ptr,
    gbs_ptr,
    dbs_ptr,
    cw_buf_ptr,
    cq_buf_ptr,
    beta_acc_ptr,
    N,
    K,
    stride_dy_n,
    stride_q_row,
    stride_bs_n,
    stride_bs_k,
    stride_gbs_n,
    stride_gbs_k,
    stride_dbs_n,
    stride_dbs_k,
    stride_cw_n,
    stride_cw_k,
    stride_ba_n,
    HAS_GBS: tl.constexpr,
    SKIP_SLOT0: tl.constexpr,
    EVEN_H: tl.constexpr,
    ALIGNED_H8: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    K_STATIC: tl.constexpr,
    Q_TOT: tl.constexpr,
):
    """Once-per-block fused dB accumulation reading shared dy_0..dy_{Q_TOT-1} ONCE across all K_STATIC slots."""
    row = tl.program_id(0).to(tl.int64)
    h_tile = tl.program_id(1).to(tl.int64)
    col_base = h_tile * BLOCK_H
    if EVEN_H and ALIGNED_H8:
        o_h = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_H), 16), 16)
        s_dy_n = tl.multiple_of(stride_dy_n.to(tl.int64), 8)
        s_q_row = tl.multiple_of(stride_q_row.to(tl.int64), 8)
        s_bs_n = tl.multiple_of(stride_bs_n.to(tl.int64), 8)
        s_bs_k = tl.multiple_of(stride_bs_k.to(tl.int64), 8)
        s_gbs_n = tl.multiple_of(stride_gbs_n.to(tl.int64), 8)
        s_gbs_k = tl.multiple_of(stride_gbs_k.to(tl.int64), 8)
        s_dbs_n = tl.multiple_of(stride_dbs_n.to(tl.int64), 8)
        s_dbs_k = tl.multiple_of(stride_dbs_k.to(tl.int64), 8)
    else:
        o_h = tl.arange(0, BLOCK_H)
        s_dy_n = stride_dy_n.to(tl.int64)
        s_q_row = stride_q_row.to(tl.int64)
        s_bs_n = stride_bs_n.to(tl.int64)
        s_bs_k = stride_bs_k.to(tl.int64)
        s_gbs_n = stride_gbs_n.to(tl.int64)
        s_gbs_k = stride_gbs_k.to(tl.int64)
        s_dbs_n = stride_dbs_n.to(tl.int64)
        s_dbs_k = stride_dbs_k.to(tl.int64)
    h_mask = (col_base + o_h) < H

    if K_STATIC >= 1 and not SKIP_SLOT0:
        acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    else:
        acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if K_STATIC >= 2:
        acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if K_STATIC >= 3:
        acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if K_STATIC >= 4:
        acc3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if K_STATIC >= 5:
        acc4 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if K_STATIC >= 6:
        acc5 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if K_STATIC >= 7:
        acc6 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if K_STATIC >= 8:
        acc7 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    cw_row = cw_buf_ptr + row * stride_cw_n
    cq_row = cq_buf_ptr + row * stride_cw_n
    dy_base = row * s_dy_n + col_base

    for q_idx in tl.static_range(Q_TOT):
        dy_l = _load_dy_slot(
            q_idx,
            dy_base,
            o_h,
            h_mask,
            EVEN_H and ALIGNED_H8,
            dy0_ptr,
            dy1_ptr,
            dy2_ptr,
            dy3_ptr,
            dy4_ptr,
            dy5_ptr,
            dy6_ptr,
            dy7_ptr,
            dy8_ptr,
            dy9_ptr,
            dy10_ptr,
            dy11_ptr,
            dy12_ptr,
            dy13_ptr,
            dy14_ptr,
            dy15_ptr,
        )
        q_row_ptr = q_all_ptr + q_idx * s_q_row + col_base
        if EVEN_H and ALIGNED_H8:
            q_l = tl.load(q_row_ptr + o_h).to(tl.float32)
        else:
            q_l = tl.load(q_row_ptr + o_h, mask=h_mask, other=0.0).to(tl.float32)
        if K_STATIC >= 1 and not SKIP_SLOT0:
            acc0 += tl.load(cw_row + 0 * stride_cw_k + q_idx) * dy_l + tl.load(cq_row + 0 * stride_cw_k + q_idx) * q_l
        if K_STATIC >= 2:
            acc1 += tl.load(cw_row + 1 * stride_cw_k + q_idx) * dy_l + tl.load(cq_row + 1 * stride_cw_k + q_idx) * q_l
        if K_STATIC >= 3:
            acc2 += tl.load(cw_row + 2 * stride_cw_k + q_idx) * dy_l + tl.load(cq_row + 2 * stride_cw_k + q_idx) * q_l
        if K_STATIC >= 4:
            acc3 += tl.load(cw_row + 3 * stride_cw_k + q_idx) * dy_l + tl.load(cq_row + 3 * stride_cw_k + q_idx) * q_l
        if K_STATIC >= 5:
            acc4 += tl.load(cw_row + 4 * stride_cw_k + q_idx) * dy_l + tl.load(cq_row + 4 * stride_cw_k + q_idx) * q_l
        if K_STATIC >= 6:
            acc5 += tl.load(cw_row + 5 * stride_cw_k + q_idx) * dy_l + tl.load(cq_row + 5 * stride_cw_k + q_idx) * q_l
        if K_STATIC >= 7:
            acc6 += tl.load(cw_row + 6 * stride_cw_k + q_idx) * dy_l + tl.load(cq_row + 6 * stride_cw_k + q_idx) * q_l
        if K_STATIC >= 8:
            acc7 += tl.load(cw_row + 7 * stride_cw_k + q_idx) * dy_l + tl.load(cq_row + 7 * stride_cw_k + q_idx) * q_l

    eh = EVEN_H and ALIGNED_H8
    if K_STATIC >= 1:
        _flush_db_slot(
            acc0,
            0,
            row,
            o_h,
            h_mask,
            eh,
            bs_ptr + col_base,
            gbs_ptr + col_base,
            dbs_ptr + col_base,
            beta_acc_ptr,
            s_bs_n,
            s_bs_k,
            s_gbs_n,
            s_gbs_k,
            s_dbs_n,
            s_dbs_k,
            stride_ba_n,
            HAS_GBS,
            SKIP_SLOT0,
        )
    if K_STATIC >= 2:
        _flush_db_slot(
            acc1,
            1,
            row,
            o_h,
            h_mask,
            eh,
            bs_ptr + col_base,
            gbs_ptr + col_base,
            dbs_ptr + col_base,
            beta_acc_ptr,
            s_bs_n,
            s_bs_k,
            s_gbs_n,
            s_gbs_k,
            s_dbs_n,
            s_dbs_k,
            stride_ba_n,
            HAS_GBS,
            False,
        )
    if K_STATIC >= 3:
        _flush_db_slot(
            acc2,
            2,
            row,
            o_h,
            h_mask,
            eh,
            bs_ptr + col_base,
            gbs_ptr + col_base,
            dbs_ptr + col_base,
            beta_acc_ptr,
            s_bs_n,
            s_bs_k,
            s_gbs_n,
            s_gbs_k,
            s_dbs_n,
            s_dbs_k,
            stride_ba_n,
            HAS_GBS,
            False,
        )
    if K_STATIC >= 4:
        _flush_db_slot(
            acc3,
            3,
            row,
            o_h,
            h_mask,
            eh,
            bs_ptr + col_base,
            gbs_ptr + col_base,
            dbs_ptr + col_base,
            beta_acc_ptr,
            s_bs_n,
            s_bs_k,
            s_gbs_n,
            s_gbs_k,
            s_dbs_n,
            s_dbs_k,
            stride_ba_n,
            HAS_GBS,
            False,
        )
    if K_STATIC >= 5:
        _flush_db_slot(
            acc4,
            4,
            row,
            o_h,
            h_mask,
            eh,
            bs_ptr + col_base,
            gbs_ptr + col_base,
            dbs_ptr + col_base,
            beta_acc_ptr,
            s_bs_n,
            s_bs_k,
            s_gbs_n,
            s_gbs_k,
            s_dbs_n,
            s_dbs_k,
            stride_ba_n,
            HAS_GBS,
            False,
        )
    if K_STATIC >= 6:
        _flush_db_slot(
            acc5,
            5,
            row,
            o_h,
            h_mask,
            eh,
            bs_ptr + col_base,
            gbs_ptr + col_base,
            dbs_ptr + col_base,
            beta_acc_ptr,
            s_bs_n,
            s_bs_k,
            s_gbs_n,
            s_gbs_k,
            s_dbs_n,
            s_dbs_k,
            stride_ba_n,
            HAS_GBS,
            False,
        )
    if K_STATIC >= 7:
        _flush_db_slot(
            acc6,
            6,
            row,
            o_h,
            h_mask,
            eh,
            bs_ptr + col_base,
            gbs_ptr + col_base,
            dbs_ptr + col_base,
            beta_acc_ptr,
            s_bs_n,
            s_bs_k,
            s_gbs_n,
            s_gbs_k,
            s_dbs_n,
            s_dbs_k,
            stride_ba_n,
            HAS_GBS,
            False,
        )
    if K_STATIC >= 8:
        _flush_db_slot(
            acc7,
            7,
            row,
            o_h,
            h_mask,
            eh,
            bs_ptr + col_base,
            gbs_ptr + col_base,
            dbs_ptr + col_base,
            beta_acc_ptr,
            s_bs_n,
            s_bs_k,
            s_gbs_n,
            s_gbs_k,
            s_dbs_n,
            s_dbs_k,
            stride_ba_n,
            HAS_GBS,
            False,
        )


class _BarDeferScratch:
    __slots__ = ("cw_buf", "cq_buf", "beta_acc", "recorded_q", "dy_list", "q_list", "ext_gbs")

    def __init__(self, n: int, k: int, q_cap: int, device: torch.device):
        self.cw_buf = torch.empty((n, k, q_cap), device=device, dtype=torch.float32)
        self.cq_buf = torch.empty((n, k, q_cap), device=device, dtype=torch.float32)
        self.beta_acc = torch.zeros((n, k), device=device, dtype=torch.float32)
        self.recorded_q = 0
        self.dy_list: list[torch.Tensor] = []
        self.q_list: list[torch.Tensor] = []
        self.ext_gbs: torch.Tensor | None = None


class _BarDeferGroup:
    __slots__ = (
        "k",
        "n",
        "h",
        "bs_dtype",
        "orig_lead",
        "device",
        "skip_slot0",
        "num_calls",
        "total_q",
        "dummy_bs",
        "scratch",
    )

    def __init__(
        self,
        k: int,
        n: int,
        h: int,
        bs_dtype: torch.dtype,
        orig_lead: tuple[int, ...],
        device: torch.device,
        skip_slot0: bool,
    ):
        self.k = k
        self.n = n
        self.h = h
        self.bs_dtype = bs_dtype
        self.orig_lead = orig_lead
        self.device = device
        self.skip_slot0 = skip_slot0
        self.num_calls = 0
        self.total_q = 0
        self.dummy_bs = (
            torch.zeros((1,), device=device, dtype=bs_dtype).view((1,) * (len(orig_lead) + 2)).expand(*orig_lead, k, h)
        )
        self.scratch: _BarDeferScratch | None = None

    def ensure_scratch(self) -> _BarDeferScratch:
        if self.scratch is None:
            self.scratch = _BarDeferScratch(self.n, self.k, self.total_q, self.device)
        return self.scratch

    def flush(self, bs: torch.Tensor) -> torch.Tensor:
        sc = self.scratch
        assert sc is not None
        bs_full_shape = (*self.orig_lead, self.k, self.h)
        dbs_full = torch.empty(bs_full_shape, device=self.device, dtype=self.bs_dtype)
        dbs = dbs_full.view(self.n, self.k, self.h)
        q_tot = sc.recorded_q
        ext_gbs = sc.ext_gbs
        has_gbs = ext_gbs is not None
        if q_tot == 0:
            self.scratch = None
            if has_gbs:
                assert ext_gbs is not None
                out = ext_gbs if ext_gbs.dtype == self.bs_dtype else ext_gbs.to(self.bs_dtype)
                return out.reshape(bs_full_shape)
            dbs_full.zero_()
            return dbs_full

        gbs = (
            (
                ext_gbs.reshape(self.n, self.k, self.h)
                if ext_gbs.stride(-1) == 1
                else ext_gbs.contiguous().reshape(self.n, self.k, self.h)
            )
            if has_gbs
            else dbs
        )
        q_all = torch.cat(sc.q_list, dim=0)
        if q_all.dtype != torch.float32 or not q_all.is_contiguous():
            q_all = q_all.to(torch.float32).contiguous()

        dy_ptrs = sc.dy_list
        pad_dy = dy_ptrs[0]
        dy16 = [dy_ptrs[i] if i < q_tot else pad_dy for i in range(16)]

        block_h = 256 if self.h >= 256 else max(16, triton.next_power_of_2(self.h))
        n_htiles = triton.cdiv(self.h, block_h)
        even_h = (self.h % block_h) == 0
        aligned_h8 = (
            even_h
            and (self.h % 8 == 0)
            and (bs.data_ptr() % 16 == 0)
            and (bs.stride(0) % 8 == 0)
            and (bs.stride(1) % 8 == 0)
            and (dbs.data_ptr() % 16 == 0)
            and (dbs.stride(0) % 8 == 0)
            and (dbs.stride(1) % 8 == 0)
            and (q_all.data_ptr() % 16 == 0)
            and (q_all.stride(0) % 8 == 0)
            and (not has_gbs or (gbs.data_ptr() % 16 == 0 and gbs.stride(0) % 8 == 0 and gbs.stride(1) % 8 == 0))
            and all(t.data_ptr() % 16 == 0 for t in dy_ptrs)
        )
        _bar_deferred_db_flush_kernel[(self.n, n_htiles)](
            *dy16,
            q_all,
            bs,
            gbs,
            dbs,
            sc.cw_buf,
            sc.cq_buf,
            sc.beta_acc,
            self.n,
            self.k,
            self.h,
            q_all.stride(0),
            bs.stride(0),
            bs.stride(1),
            gbs.stride(0) if has_gbs else 0,
            gbs.stride(1) if has_gbs else 0,
            dbs.stride(0),
            dbs.stride(1),
            sc.cw_buf.stride(0),
            sc.cw_buf.stride(1),
            sc.beta_acc.stride(0),
            HAS_GBS=has_gbs,
            SKIP_SLOT0=self.skip_slot0,
            EVEN_H=even_h,
            ALIGNED_H8=aligned_h8,
            H=self.h,
            BLOCK_H=block_h,
            K_STATIC=self.k,
            Q_TOT=q_tot,
            num_warps=2 if block_h == 256 else 4,
        )
        self.scratch = None
        return dbs_full


def _get_defer_pending() -> dict[int, tuple[weakref.ref[object], object]]:
    pending = getattr(_bar_defer_local, "pending", None)
    if pending is None:
        pending = {}
        _bar_defer_local.pending = pending
    return pending


def _pop_bar_defer_group(block_states: torch.Tensor, k: int, q: int) -> _BarDeferGroup | None:
    prev_fn = block_states.grad_fn
    if prev_fn is None:
        return None
    pending = _get_defer_pending()
    key = id(prev_fn)
    entry = pending.pop(key, None)
    if entry is None:
        return None
    ref, grp = entry
    if ref() is not prev_fn or not isinstance(grp, _BarDeferGroup):
        return None
    if grp.k != k or grp.num_calls >= _BAR_DEFER_MAX_CALLS or grp.total_q + q > _BAR_DEFER_MAX_Q:
        return None
    return grp


def _register_bar_defer_group(ctx_node: object, grp: _BarDeferGroup) -> None:
    if grp.num_calls >= _BAR_DEFER_MAX_CALLS or grp.total_q >= _BAR_DEFER_MAX_Q:
        return
    pending = _get_defer_pending()
    key = id(ctx_node)
    pending[key] = (weakref.ref(ctx_node), grp)
    weakref.finalize(ctx_node, pending.pop, key, None)


def clear_bar_defer_pending() -> None:
    """Clear pending deferred-BAR group map at model-forward exit."""
    pending = getattr(_bar_defer_local, "pending", None)
    if isinstance(pending, dict):
        pending.clear()


def launch_bar_rmsnorm_fwd_raw(
    bs: torch.Tensor,
    pa: torch.Tensor,
    pb: torch.Tensor,
    eb: torch.Tensor,
    res_out: torch.Tensor,
    q: torch.Tensor,
    w_rms: torch.Tensor,
    out: torch.Tensor,
    inv_rms_m: torch.Tensor,
    weights: torch.Tensor,
    logits: torch.Tensor,
    inv_rms_out: torch.Tensor,
    stride_out_n: int,
    stride_out_q: int,
    *,
    K: int,
    H: int,
    Q: int,
    m_pad: int,
    h_pad: int,
    scale: float,
    bar_eps: float,
    rms_eps: float,
    has_add: bool,
    has_extra_block: bool,
    has_rmsnorm: bool,
) -> None:
    """Launch ``_fused_bar_rmsnorm_fwd_kernel`` on an arbitrary ``[N, ...]`` strip or full tensor."""
    N = pa.shape[0]
    if N <= 0:
        return
    num_warps = 8 if h_pad >= 2048 else 4
    _fused_bar_rmsnorm_fwd_kernel[(N,)](
        bs,
        pa,
        pb,
        eb,
        res_out,
        q,
        w_rms,
        out,
        inv_rms_m,
        weights,
        logits,
        inv_rms_out,
        N,
        K,
        bs.stride(0),
        bs.stride(1) if K > 0 else 0,
        pa.stride(0),
        pb.stride(0) if has_add else 0,
        eb.stride(0) if has_extra_block else 0,
        res_out.stride(0) if has_add else 0,
        q.stride(0),
        w_rms.stride(0) if has_rmsnorm else 0,
        stride_out_n,
        stride_out_q,
        inv_rms_m.stride(0),
        weights.stride(0),
        weights.stride(1),
        inv_rms_out.stride(0) if has_rmsnorm else 0,
        float(bar_eps),
        float(rms_eps),
        scale,
        H=H,
        H_PAD=h_pad,
        Q_VAL=Q,
        M_PAD=m_pad,
        HAS_ADD=has_add,
        HAS_RMSNORM=has_rmsnorm,
        HAS_EXTRA_BLOCK=has_extra_block,
        num_warps=num_warps,
    )


def register_bar_defer_if_eligible(
    block_states: torch.Tensor,
    ctx_node: object,
    *,
    K: int,
    N: int,
    H: int,
    Q: int,
    orig_lead: tuple[int, ...],
    skip_slot0: bool,
    needs_bs_grad: bool,
) -> tuple[_BarDeferGroup | None, int]:
    """Enroll ``ctx_node`` in a 6-layer block's ``_BarDeferGroup`` when eligible, returning ``(group, call_idx)``."""
    if not (
        needs_bs_grad
        and block_states.requires_grad
        and _BAR_DEFER_MIN_K <= K <= _BAR_DEFER_MAX_K
        and (N >= _BAR_DEFER_MIN_N if not _bar_defer_allow_small else N > 0)
        and N <= _BAR_DEFER_MAX_N
        and (block_states.is_cuda or _bar_defer_allow_small)
        and not torch.compiler.is_compiling()
    ):
        return None, -1
    defer_group = _pop_bar_defer_group(block_states, K, Q)
    if defer_group is None:
        defer_group = _BarDeferGroup(K, N, H, block_states.dtype, orig_lead, block_states.device, skip_slot0 and K > 0)
    defer_call_idx = defer_group.num_calls
    defer_group.num_calls += 1
    defer_group.total_q += Q
    _register_bar_defer_group(ctx_node, defer_group)
    return defer_group, defer_call_idx


def launch_bar_rmsnorm_bwd_raw(
    saved: tuple[torch.Tensor, ...],
    meta: tuple,
    defer_group: _BarDeferGroup | None,
    defer_call_idx: int,
    grad_outs: tuple[torch.Tensor | None, ...],
    needs_input_grad: tuple[bool, ...],
):
    """Execute exact BAR[+RMSNorm] backward with optional Stage 1 deferred ``dB`` accumulation."""
    bs, ps_saved, eb, q, w_rms, inv_rms_m, weights, logits, inv_rms_out = saved
    (
        orig_lead,
        K,
        H,
        Q,
        m_pad,
        h_pad,
        scale,
        has_add,
        has_extra_block,
        has_rmsnorm,
        skip_slot0,
        q_first,
        use_tuple,
        ret_chain_blocks,
        ret_chain_partial,
        squeeze_q1,
        bs_dtype,
        pa_dtype,
        pb_dtype,
        eb_dtype,
        q_dtype,
        wrms_dtype,
        wrms_shape,
    ) = meta
    N = ps_saved.shape[0]
    M = K + (2 if has_extra_block else 1)

    idx = 3 if use_tuple else (2 if has_add else 1)
    grad_bs_next = grad_outs[idx] if ret_chain_blocks else None
    if ret_chain_blocks:
        idx += 1
    grad_pa_next = grad_outs[idx] if ret_chain_partial else None

    use_defer = defer_group is not None and defer_group.num_calls >= 2 and needs_input_grad[0] and K > 0
    if use_defer:
        assert defer_group is not None
        if grad_bs_next is not None and grad_bs_next is not defer_group.dummy_bs:
            sc_pre = defer_group.ensure_scratch()
            sc_pre.ext_gbs = grad_bs_next if sc_pre.ext_gbs is None else (sc_pre.ext_gbs + grad_bs_next)

    if use_tuple:
        g0, g1, g2 = grad_outs[0], grad_outs[1], grad_outs[2]
        grad_res = grad_pa_next
        if g0 is None and g1 is None and g2 is None:
            if use_defer:
                assert defer_group is not None
                if defer_call_idx > 0:
                    dbs_pass = defer_group.dummy_bs
                elif defer_group.scratch is not None:
                    dbs_pass = defer_group.flush(bs)
                else:
                    dbs_pass = (
                        (grad_bs_next if grad_bs_next.dtype == bs_dtype else grad_bs_next.to(bs_dtype))
                        if (grad_bs_next is not None and needs_input_grad[0])
                        else None
                    )
            else:
                dbs_pass = (
                    (grad_bs_next if grad_bs_next.dtype == bs_dtype else grad_bs_next.to(bs_dtype))
                    if (grad_bs_next is not None and needs_input_grad[0])
                    else None
                )
            dpa_pass = (
                (grad_res if grad_res.dtype == pa_dtype else grad_res.to(pa_dtype))
                if (grad_res is not None and needs_input_grad[1])
                else None
            )
            return (dbs_pass, dpa_pass) + (None,) * 13
        ref_g = g0 if g0 is not None else (g1 if g1 is not None else g2)
        assert ref_g is not None
        d0 = g0.reshape(N, H) if g0 is not None else torch.zeros((N, H), device=ref_g.device, dtype=ref_g.dtype)
        d1 = g1.reshape(N, H) if g1 is not None else torch.zeros((N, H), device=ref_g.device, dtype=ref_g.dtype)
        d2 = g2.reshape(N, H) if g2 is not None else torch.zeros((N, H), device=ref_g.device, dtype=ref_g.dtype)
        if d0.dtype != ref_g.dtype:
            d0 = d0.to(ref_g.dtype)
        if d1.dtype != ref_g.dtype:
            d1 = d1.to(ref_g.dtype)
        if d2.dtype != ref_g.dtype:
            d2 = d2.to(ref_g.dtype)
        if d0.stride(-1) != 1:
            d0 = d0.contiguous()
        if d1.stride(-1) != 1:
            d1 = d1.contiguous()
        if d2.stride(-1) != 1:
            d2 = d2.contiguous()
        dout, dout1, dout2 = d0, d1, d2
        stride_dout_n, stride_dout1_n, stride_dout2_n, stride_dout_q = d0.stride(0), d1.stride(0), d2.stride(0), 0
        has_split_dout = True
    else:
        grad_out = grad_outs[0]
        grad_res = grad_outs[1] if has_add else grad_pa_next
        if grad_out is None:
            if (
                grad_res is None
                and grad_bs_next is None
                and not (
                    use_defer and defer_call_idx == 0 and defer_group is not None and defer_group.scratch is not None
                )
            ):
                return (None,) * 15
            if use_defer:
                assert defer_group is not None
                if defer_call_idx > 0:
                    dbs_only = defer_group.dummy_bs if needs_input_grad[0] else None
                elif defer_group.scratch is not None:
                    dbs_only = defer_group.flush(bs)
                else:
                    dbs_only = (
                        (grad_bs_next if grad_bs_next.dtype == bs_dtype else grad_bs_next.to(bs_dtype))
                        if (grad_bs_next is not None and needs_input_grad[0])
                        else None
                    )
            else:
                dbs_only = (
                    (grad_bs_next if grad_bs_next.dtype == bs_dtype else grad_bs_next.to(bs_dtype))
                    if (grad_bs_next is not None and needs_input_grad[0])
                    else None
                )
            dpa_only = (
                (grad_res if grad_res.dtype == pa_dtype else grad_res.to(pa_dtype))
                if (grad_res is not None and needs_input_grad[1])
                else None
            )
            dpb_only = (
                (grad_res if grad_res.dtype == pb_dtype else grad_res.to(pb_dtype))
                if (grad_res is not None and has_add and needs_input_grad[2])
                else None
            )
            return (dbs_only, dpa_only, dpb_only) + (None,) * 12
        if squeeze_q1:
            dout = grad_out.reshape(N, H)
            if dout.stride(-1) != 1:
                dout = dout.contiguous()
            stride_dout_n, stride_dout_q = dout.stride(0), 0
        elif q_first:
            dout = grad_out.reshape(Q, N, H)
            if dout.stride(-1) != 1:
                dout = dout.contiguous()
            stride_dout_n, stride_dout_q = dout.stride(1), dout.stride(0)
        else:
            dout = grad_out.reshape(N, Q, H)
            if dout.stride(-1) != 1:
                dout = dout.contiguous()
            stride_dout_n, stride_dout_q = dout.stride(0), dout.stride(1)
        dout1 = dout
        dout2 = dout
        stride_dout1_n = stride_dout_n
        stride_dout2_n = stride_dout_n
        has_split_dout = False

    has_dres = grad_res is not None
    dres = (
        (grad_res.reshape(N, H) if grad_res.stride(-1) == 1 else grad_res.contiguous().reshape(N, H))
        if has_dres
        else dout
    )

    need_dbs = needs_input_grad[0] and K > 0 and not use_defer
    need_dpa = needs_input_grad[1]
    need_dpb = has_add and needs_input_grad[2]
    need_deb = has_extra_block and needs_input_grad[3]
    need_dps = need_dpa or need_dpb
    need_dq = needs_input_grad[4]
    need_dwrms = has_rmsnorm and needs_input_grad[5]

    da = torch.empty((N, M, Q), device=ps_saved.device, dtype=torch.float32) if need_dq else inv_rms_m
    accum_dbs = bool(need_dbs and grad_bs_next is not None)
    bs_full_shape = (*orig_lead, K, H)
    if need_dbs:
        dbs_full = torch.empty(bs_full_shape, device=ps_saved.device, dtype=bs_dtype)
        dbs = dbs_full.view(N, K, H)
        if accum_dbs:
            assert grad_bs_next is not None
            gbs = grad_bs_next.reshape(N, K, H)
            if gbs.stride(-1) != 1:
                gbs = gbs.contiguous()
        else:
            gbs = dbs
    else:
        dbs_full = None
        dbs = bs
        gbs = bs

    if use_defer and N > 0:
        assert defer_group is not None
        sc = defer_group.ensure_scratch()
        q_off = sc.recorded_q
        sc.recorded_q += Q
        sc.q_list.append(q)
        cw_buf = sc.cw_buf
        cq_buf = sc.cq_buf
        beta_acc = sc.beta_acc
        store_dy = bool(has_rmsnorm)
        if store_dy:
            dy_out0 = torch.empty((N, H), device=ps_saved.device, dtype=torch.float32)
            sc.dy_list.append(dy_out0)
            if Q == 3:
                dy_out1 = torch.empty((N, H), device=ps_saved.device, dtype=torch.float32)
                dy_out2 = torch.empty((N, H), device=ps_saved.device, dtype=torch.float32)
                sc.dy_list.append(dy_out1)
                sc.dy_list.append(dy_out2)
            else:
                dy_out1 = dy_out0
                dy_out2 = dy_out0
        else:
            dy_out0 = ps_saved
            dy_out1 = ps_saved
            dy_out2 = ps_saved
            if Q == 1:
                d0_f = (
                    dout
                    if (dout.dtype == torch.float32 and dout.stride(0) == H and dout.stride(1) == 1)
                    else dout.to(torch.float32).contiguous()
                )
                sc.dy_list.append(d0_f)
            elif has_split_dout:
                for dt in (dout, dout1, dout2):
                    dt_f = (
                        dt
                        if (dt.dtype == torch.float32 and dt.stride(0) == H and dt.stride(1) == 1)
                        else dt.to(torch.float32).contiguous()
                    )
                    sc.dy_list.append(dt_f)
            elif q_first:
                for qi in range(3):
                    dt = dout[qi]
                    dt_f = (
                        dt
                        if (dt.dtype == torch.float32 and dt.stride(0) == H and dt.stride(1) == 1)
                        else dt.to(torch.float32).contiguous()
                    )
                    sc.dy_list.append(dt_f)
            else:
                for qi in range(3):
                    dt_f = dout[:, qi, :].to(torch.float32).contiguous()
                    sc.dy_list.append(dt_f)
    else:
        q_off = 0
        cw_buf = inv_rms_m
        cq_buf = inv_rms_m
        beta_acc = inv_rms_m
        store_dy = False
        dy_out0 = ps_saved
        dy_out1 = ps_saved
        dy_out2 = ps_saved

    deb = torch.empty((N, H), device=ps_saved.device, dtype=eb_dtype) if need_deb else eb
    dual_dps = bool(need_dpa and need_dpb and pa_dtype != pb_dtype)
    if dual_dps:
        dps = torch.empty((N, H), device=ps_saved.device, dtype=pa_dtype)
        dpb_buf = torch.empty((N, H), device=ps_saved.device, dtype=pb_dtype)
    elif need_dps:
        dps_dtype = pa_dtype if need_dpa else pb_dtype
        dps = torch.empty((N, H), device=ps_saved.device, dtype=dps_dtype)
        dpb_buf = dps
    else:
        dps = ps_saved
        dpb_buf = ps_saved
    dw_part = torch.empty((N, Q, H), device=ps_saved.device, dtype=torch.float32) if need_dwrms else inv_rms_m

    if N > 0 and (need_dbs or use_defer or need_deb or need_dps or need_dq or need_dwrms):
        split_dims = _bar_split1p_h_dims(H) if N >= 2048 else None
        if split_dims is not None:
            h_lo, h_hi = split_dims
            aligned_h8 = (
                (ps_saved.data_ptr() % 16 == 0)
                and (ps_saved.stride(0) % 8 == 0)
                and (q.data_ptr() % 16 == 0)
                and (Q == 1 or q.stride(0) % 8 == 0)
                and (dout.data_ptr() % 16 == 0)
                and (stride_dout_n % 8 == 0)
                and (
                    not has_split_dout
                    or (
                        dout1.data_ptr() % 16 == 0
                        and stride_dout1_n % 8 == 0
                        and dout2.data_ptr() % 16 == 0
                        and stride_dout2_n % 8 == 0
                    )
                )
                and (Q == 1 or has_split_dout or stride_dout_q % 8 == 0)
                and (K == 0 or (bs.data_ptr() % 16 == 0 and bs.stride(0) % 8 == 0 and bs.stride(1) % 8 == 0))
                and (not has_extra_block or (eb.data_ptr() % 16 == 0 and eb.stride(0) % 8 == 0))
                and (not has_rmsnorm or (w_rms.data_ptr() % 16 == 0 and (Q == 1 or w_rms.stride(0) % 8 == 0)))
                and (not has_dres or (dres.data_ptr() % 16 == 0 and dres.stride(0) % 8 == 0))
                and (not need_dbs or (dbs.data_ptr() % 16 == 0 and dbs.stride(0) % 8 == 0 and dbs.stride(1) % 8 == 0))
                and (not accum_dbs or (gbs.data_ptr() % 16 == 0 and gbs.stride(0) % 8 == 0 and gbs.stride(1) % 8 == 0))
                and (not need_deb or (deb.data_ptr() % 16 == 0 and deb.stride(0) % 8 == 0))
                and (not need_dps or (dps.data_ptr() % 16 == 0 and dps.stride(0) % 8 == 0))
                and (not dual_dps or (dpb_buf.data_ptr() % 16 == 0 and dpb_buf.stride(0) % 8 == 0))
                and (
                    not (use_defer and store_dy)
                    or (
                        dy_out0.data_ptr() % 16 == 0
                        and dy_out0.stride(0) % 8 == 0
                        and (Q == 1 or (dy_out1.data_ptr() % 16 == 0 and dy_out2.data_ptr() % 16 == 0))
                    )
                )
            )
            _fused_bar_rmsnorm_bwd_split1p_kernel[(N,)](
                bs,
                ps_saved,
                eb,
                q,
                w_rms,
                dout,
                dout1,
                dout2,
                dres,
                inv_rms_m,
                weights,
                logits,
                inv_rms_out,
                da,
                dbs,
                deb,
                dps,
                dpb_buf,
                dw_part,
                gbs,
                cw_buf,
                cq_buf,
                beta_acc,
                dy_out0,
                dy_out1,
                dy_out2,
                N,
                K,
                q_off,
                bs.stride(0),
                bs.stride(1) if K > 0 else 0,
                ps_saved.stride(0),
                eb.stride(0) if has_extra_block else 0,
                q.stride(0),
                w_rms.stride(0) if has_rmsnorm else 0,
                stride_dout_n,
                stride_dout1_n,
                stride_dout2_n,
                stride_dout_q,
                dres.stride(0) if has_dres else 0,
                inv_rms_m.stride(0),
                weights.stride(0),
                weights.stride(1),
                inv_rms_out.stride(0) if has_rmsnorm else 0,
                dbs.stride(0) if need_dbs else 0,
                dbs.stride(1) if need_dbs else 0,
                deb.stride(0) if need_deb else 0,
                dps.stride(0) if need_dps else 0,
                dpb_buf.stride(0) if dual_dps else 0,
                dw_part.stride(0) if need_dwrms else 0,
                dw_part.stride(1) if need_dwrms else 0,
                gbs.stride(0) if accum_dbs else 0,
                gbs.stride(1) if accum_dbs else 0,
                cw_buf.stride(0) if use_defer else 0,
                cw_buf.stride(1) if use_defer else 0,
                beta_acc.stride(0) if use_defer else 0,
                dy_out0.stride(0) if (use_defer and store_dy) else 0,
                scale,
                H=H,
                H_LO=h_lo,
                H_HI=h_hi,
                Q_VAL=Q,
                M_PAD=m_pad,
                HAS_RMSNORM=has_rmsnorm,
                HAS_DRES=has_dres,
                STORE_DA=need_dq,
                COMPUTE_DBS=need_dbs,
                COMPUTE_DPS=need_dps,
                COMPUTE_DW_RMS=need_dwrms,
                SKIP_SLOT0=skip_slot0,
                HAS_EXTRA_BLOCK=has_extra_block,
                COMPUTE_DEB=need_deb,
                HAS_SPLIT_DOUT=has_split_dout,
                DUAL_DPS=dual_dps,
                ACCUM_DBS=accum_dbs,
                ALIGNED_H8=aligned_h8,
                DEFER_DBS=use_defer,
                STORE_DY=store_dy,
                num_warps=4,
            )
        else:
            num_warps = 8 if h_pad >= 2048 else 4
            _fused_bar_rmsnorm_bwd_kernel[(N,)](
                bs,
                ps_saved,
                eb,
                q,
                w_rms,
                dout,
                dout1,
                dout2,
                dres,
                inv_rms_m,
                weights,
                logits,
                inv_rms_out,
                da,
                dbs,
                deb,
                dps,
                dpb_buf,
                dw_part,
                gbs,
                cw_buf,
                cq_buf,
                beta_acc,
                dy_out0,
                dy_out1,
                dy_out2,
                N,
                K,
                q_off,
                bs.stride(0),
                bs.stride(1) if K > 0 else 0,
                ps_saved.stride(0),
                eb.stride(0) if has_extra_block else 0,
                q.stride(0),
                w_rms.stride(0) if has_rmsnorm else 0,
                stride_dout_n,
                stride_dout1_n,
                stride_dout2_n,
                stride_dout_q,
                dres.stride(0) if has_dres else 0,
                inv_rms_m.stride(0),
                weights.stride(0),
                weights.stride(1),
                inv_rms_out.stride(0) if has_rmsnorm else 0,
                dbs.stride(0) if need_dbs else 0,
                dbs.stride(1) if need_dbs else 0,
                deb.stride(0) if need_deb else 0,
                dps.stride(0) if need_dps else 0,
                dpb_buf.stride(0) if dual_dps else 0,
                dw_part.stride(0) if need_dwrms else 0,
                dw_part.stride(1) if need_dwrms else 0,
                gbs.stride(0) if accum_dbs else 0,
                gbs.stride(1) if accum_dbs else 0,
                cw_buf.stride(0) if use_defer else 0,
                cw_buf.stride(1) if use_defer else 0,
                beta_acc.stride(0) if use_defer else 0,
                dy_out0.stride(0) if (use_defer and store_dy) else 0,
                scale,
                H=H,
                H_PAD=h_pad,
                Q_VAL=Q,
                M_PAD=m_pad,
                HAS_RMSNORM=has_rmsnorm,
                HAS_DRES=has_dres,
                STORE_DA=need_dq,
                COMPUTE_DBS=need_dbs,
                COMPUTE_DPS=need_dps,
                COMPUTE_DW_RMS=need_dwrms,
                SKIP_SLOT0=skip_slot0,
                HAS_EXTRA_BLOCK=has_extra_block,
                COMPUTE_DEB=need_deb,
                HAS_SPLIT_DOUT=has_split_dout,
                DUAL_DPS=dual_dps,
                ACCUM_DBS=accum_dbs,
                DEFER_DBS=use_defer,
                STORE_DY=store_dy,
                num_warps=num_warps,
            )

    dq = None
    if need_dq:
        coeff = da * (inv_rms_m.unsqueeze(-1) * scale)
        ps_idx = K + 1 if has_extra_block else K
        dq_f = torch.einsum("nq,nh->qh", coeff[:, ps_idx, :], ps_saved.float())
        if has_extra_block:
            dq_f = dq_f + torch.einsum("nq,nh->qh", coeff[:, K, :], eb.float())
        if K > 0:
            dq_f = dq_f + torch.einsum("nmq,nmh->qh", coeff[:, :K, :], bs.float())
        dq = dq_f.to(q_dtype)

    dw_rms = None
    if need_dwrms:
        dw_rms = dw_part.sum(dim=0).view(wrms_shape).to(wrms_dtype)

    if use_defer:
        assert defer_group is not None
        if N == 0:
            dbs_out = torch.zeros_like(bs).view(*orig_lead, K, H)
        elif defer_call_idx == 0:
            dbs_out = defer_group.flush(bs)
        else:
            dbs_out = defer_group.dummy_bs
    else:
        dbs_out = (
            dbs_full if need_dbs else (torch.zeros_like(bs).view(*orig_lead, K, H) if needs_input_grad[0] else None)
        )
    deb_out = deb.view(*orig_lead, H) if need_deb else None
    if dual_dps:
        dpa_out = dps.view(*orig_lead, H)
        dpb_out = dpb_buf.view(*orig_lead, H)
    elif need_dps:
        dps_view = dps.view(*orig_lead, H)
        dpa_out = dps_view if need_dpa else None
        dpb_out = dps_view if need_dpb else None
    else:
        dpa_out = None
        dpb_out = None

    return dbs_out, dpa_out, dpb_out, deb_out, dq, dw_rms, None, None, None, None, None, None, None, None, None


class _FusedBlockAttnResRMSNormFn(torch.autograd.Function):
    """Exact-IEEE fused ``[a+b ->] BlockAttnRes [-> weighted RMSNorm -> out_dtype]`` autograd function."""

    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_a: torch.Tensor,
        partial_b: torch.Tensor | None,
        extra_block: torch.Tensor | None,
        queries: torch.Tensor,
        rms_weights: torch.Tensor | None,
        bar_eps: float,
        rms_eps: float,
        out_dtype: torch.dtype,
        skip_slot0: bool = False,
        q_first: bool = False,
        return_tuple: bool = False,
        chain_blocks: bool = False,
        chain_partial: bool = False,
        squeeze_q1: bool = False,
    ):
        orig_lead = partial_a.shape[:-1]
        H = partial_a.shape[-1]
        K = block_states.shape[-2]
        has_extra_block = extra_block is not None
        M = K + (2 if has_extra_block else 1)
        Q = queries.shape[0]
        if Q not in (1, 3):
            raise ValueError(f"fused_block_attn_res_rmsnorm supports Q in (1, 3), got Q={Q}")
        N = partial_a.numel() // H

        has_add = partial_b is not None
        has_rmsnorm = rms_weights is not None
        use_tuple = bool(return_tuple and Q == 3 and not has_add)
        eff_q_first = bool(q_first or use_tuple)
        eff_squeeze_q1 = bool(squeeze_q1 and Q == 1 and not eff_q_first)
        ret_chain_blocks = bool(chain_blocks)
        ret_chain_partial = bool(chain_partial and not has_add)

        bs = block_states.reshape(N, K, H)
        if bs.stride(-1) != 1:
            bs = bs.contiguous()
        pa = partial_a.reshape(N, H)
        if pa.stride(-1) != 1:
            pa = pa.contiguous()
        pb = (
            (partial_b.reshape(N, H) if partial_b.stride(-1) == 1 else partial_b.contiguous().reshape(N, H))
            if has_add
            else pa
        )
        eb = (
            (extra_block.reshape(N, H) if extra_block.stride(-1) == 1 else extra_block.contiguous().reshape(N, H))
            if has_extra_block
            else pa
        )
        q = queries if queries.stride(-1) == 1 else queries.contiguous()
        w_rms = (
            (rms_weights.view(Q, H) if rms_weights.dim() == 2 else rms_weights.view(1, H)).contiguous()
            if has_rmsnorm
            else q
        )

        res_out = torch.empty((N, H), device=pa.device, dtype=torch.float32) if has_add else pa
        if eff_q_first:
            out = torch.empty((Q, N, H), device=pa.device, dtype=out_dtype)
            stride_out_n, stride_out_q = out.stride(1), out.stride(0)
        else:
            out = torch.empty((N, Q, H), device=pa.device, dtype=out_dtype)
            stride_out_n, stride_out_q = out.stride(0), out.stride(1)
        inv_rms_m = torch.empty((N, M), device=pa.device, dtype=torch.float32)
        weights = torch.empty((N, M, Q), device=pa.device, dtype=torch.float32)
        logits = torch.empty((N, M, Q), device=pa.device, dtype=torch.float32)
        inv_rms_out = torch.empty((N, Q), device=pa.device, dtype=torch.float32) if has_rmsnorm else inv_rms_m

        m_pad = max(4, triton.next_power_of_2(M))
        h_pad = max(64, triton.next_power_of_2(H))
        scale = H**-0.5

        launch_bar_rmsnorm_fwd_raw(
            bs,
            pa,
            pb,
            eb,
            res_out,
            q,
            w_rms,
            out,
            inv_rms_m,
            weights,
            logits,
            inv_rms_out,
            stride_out_n,
            stride_out_q,
            K=K,
            H=H,
            Q=Q,
            m_pad=m_pad,
            h_pad=h_pad,
            scale=scale,
            bar_eps=float(bar_eps),
            rms_eps=float(rms_eps),
            has_add=has_add,
            has_extra_block=has_extra_block,
            has_rmsnorm=has_rmsnorm,
        )

        ps_saved = res_out if has_add else pa
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(bs, ps_saved, eb, q, w_rms, inv_rms_m, weights, logits, inv_rms_out)
        ctx.meta = (
            orig_lead,
            K,
            H,
            Q,
            m_pad,
            h_pad,
            scale,
            has_add,
            has_extra_block,
            has_rmsnorm,
            skip_slot0 and K > 0,
            eff_q_first,
            use_tuple,
            ret_chain_blocks,
            ret_chain_partial,
            eff_squeeze_q1,
            block_states.dtype,
            partial_a.dtype,
            partial_b.dtype if has_add else partial_a.dtype,
            extra_block.dtype if has_extra_block else partial_a.dtype,
            queries.dtype,
            rms_weights.dtype if has_rmsnorm else None,
            rms_weights.shape if has_rmsnorm else None,
        )
        ctx.defer_group = None
        ctx.defer_call_idx = -1
        out_view = (
            out.view(*orig_lead, H)
            if eff_squeeze_q1
            else (out.view(Q, *orig_lead, H) if eff_q_first else out.view(*orig_lead, Q, H))
        )
        if not ret_chain_blocks and not ret_chain_partial:
            if use_tuple:
                return out_view[0], out_view[1], out_view[2]
            if has_add:
                return out_view, res_out.view(*orig_lead, H)
            return out_view

        outs: list[torch.Tensor] = (
            [out_view[0], out_view[1], out_view[2]]
            if use_tuple
            else ([out_view, res_out.view(*orig_lead, H)] if has_add else [out_view])
        )
        if ret_chain_blocks:
            bs_ret = block_states.view_as(block_states)
            if not (block_states.requires_grad and K > 0):
                ctx.mark_non_differentiable(bs_ret)
            outs.append(bs_ret)
            ctx.defer_group, ctx.defer_call_idx = register_bar_defer_if_eligible(
                block_states,
                ctx,
                K=K,
                N=N,
                H=H,
                Q=Q,
                orig_lead=orig_lead,
                skip_slot0=skip_slot0,
                needs_bs_grad=ctx.needs_input_grad[0],
            )
        if ret_chain_partial:
            pa_ret = partial_a.view_as(partial_a)
            if not partial_a.requires_grad:
                ctx.mark_non_differentiable(pa_ret)
            outs.append(pa_ret)
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        return launch_bar_rmsnorm_bwd_raw(
            ctx.saved_tensors,
            ctx.meta,
            ctx.defer_group,
            ctx.defer_call_idx,
            grad_outs,
            ctx.needs_input_grad,
        )


def fused_block_attn_res_rmsnorm(
    block_states: torch.Tensor,
    partial_a: torch.Tensor,
    queries: torch.Tensor,
    *,
    partial_b: torch.Tensor | None = None,
    extra_block: torch.Tensor | None = None,
    rms_weights: torch.Tensor | None = None,
    bar_eps: float = 1e-6,
    rms_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
    skip_slot0: bool = False,
    q_first: bool = False,
    return_tuple: bool = False,
    chain_blocks: bool = False,
    chain_partial: bool = False,
    squeeze_q1: bool = False,
):
    """Exact-IEEE vertical fusion of ``[partial_a + partial_b ->] BlockAttnRes [-> weighted RMSNorm -> out_dtype]``.

    Returns ``out [..., Q, H]`` (or ``[..., H]`` when ``squeeze_q1=True`` and ``Q=1``, ``[Q, ..., H]`` when
    ``q_first=True``, or ``(q, k, v)`` when ``return_tuple=True`` with ``Q=3``) when ``partial_b is None``, or
    ``(out, residual_fp32 [..., H])`` when ``partial_b`` is provided. Optional ``extra_block`` appends one boundary
    block residual slot ``K`` without calling ``torch.cat``. Optional ``chain_blocks`` / ``chain_partial`` append
    zero-copy ``view_as`` tokens to serially accumulate ``d_blocks`` / ``d_partial`` in registers during backward,
    eliminating autograd fan-out ``torch.add`` launches.
    """
    return _FusedBlockAttnResRMSNormFn.apply(
        block_states,
        partial_a,
        partial_b,
        extra_block,
        queries,
        rms_weights,
        bar_eps,
        rms_eps,
        out_dtype,
        skip_slot0,
        q_first,
        return_tuple,
        chain_blocks,
        chain_partial,
        squeeze_q1,
    )
