"""Exact-IEEE vertical-fusion SM120 Triton kernels for Inkling-2 / dense-and-MoE transformer blocks:
fused ``[partial_a + partial_b ->] BlockAttnRes [-> weighted RMSNorm -> out_dtype]`` forward and Theorem-3
single-pass backward with zero HBM spill of intermediate ``y_bar``/``d_y_bar`` and zero approximate rsqrt/sqrt."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N", "K"])
def _fused_bar_rmsnorm_fwd_kernel(
    bs_ptr,
    pa_ptr,
    pb_ptr,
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
):
    """Exact-IEEE fused ``[a+b ->] BlockAttnRes [-> weighted RMSNorm -> out_dtype]`` with zero ``y_bar`` HBM spill."""
    row = tl.program_id(0).to(tl.int64)
    M = K + 1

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
        x = tl.load(bs_row + m * stride_bs_k + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        inv_r = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x * x, axis=0), float(H)) + bar_eps))
        is_m = m_offs == m
        inv_r_vec = tl.where(is_m, inv_r, inv_r_vec)
        a0_vec = tl.where(is_m, tl.sum(x * q0, axis=0) * inv_r * scale, a0_vec)
        if Q_VAL == 3:
            a1_vec = tl.where(is_m, tl.sum(x * q1, axis=0) * inv_r * scale, a1_vec)
            a2_vec = tl.where(is_m, tl.sum(x * q2, axis=0) * inv_r * scale, a2_vec)

    # Pass 1b: partial slot m = K (kept in registers across Pass 2 — zero reload of ps!).
    x_ps = tl.load(pa_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    if HAS_ADD:
        pb_row = pb_ptr + row * stride_pb_n
        x_pb = tl.load(pb_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        x_ps = x_ps + x_pb
        tl.store(res_out_ptr + row * stride_res_n + offs_h, x_ps, mask=h_mask)

    inv_r_ps = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x_ps * x_ps, axis=0), float(H)) + bar_eps))
    is_k = m_offs == K
    inv_r_vec = tl.where(is_k, inv_r_ps, inv_r_vec)
    a0_vec = tl.where(is_k, tl.sum(x_ps * q0, axis=0) * inv_r_ps * scale, a0_vec)
    if Q_VAL == 3:
        a1_vec = tl.where(is_k, tl.sum(x_ps * q1, axis=0) * inv_r_ps * scale, a1_vec)
        a2_vec = tl.where(is_k, tl.sum(x_ps * q2, axis=0) * inv_r_ps * scale, a2_vec)

    # Exact IEEE softmax over m in [0, M); q0/q1/q2 are now dead (registers recycled for y0/y1/y2!).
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

    # Pass 2: weighted sum y[q, h] = sum_{m=0..K-1} c[m, q] * x[m, h] + c[K, q] * x_ps[h] in registers.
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

    c0_ps = tl.sum(tl.where(is_k, c0_vec, 0.0), axis=0)
    y0 += c0_ps * x_ps
    if Q_VAL == 3:
        c1_ps = tl.sum(tl.where(is_k, c1_vec, 0.0), axis=0)
        c2_ps = tl.sum(tl.where(is_k, c2_vec, 0.0), axis=0)
        y1 += c1_ps * x_ps
        y2 += c2_ps * x_ps

    out_row = out_ptr + row * stride_out_n
    if HAS_RMSNORM:
        iro_row = inv_rms_out_ptr + row * stride_iro_n
        ir_out0 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(y0 * y0, axis=0), float(H)) + rms_eps))
        tl.store(iro_row + 0, ir_out0)
        w0 = tl.load(w_rms_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        tl.store(out_row + offs_h, (y0 * ir_out0 * w0).to(out_ptr.dtype.element_ty), mask=h_mask)
        if Q_VAL == 3:
            ir_out1 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(y1 * y1, axis=0), float(H)) + rms_eps))
            tl.store(iro_row + 1, ir_out1)
            w1 = tl.load(w_rms_ptr + stride_wrms_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            tl.store(
                out_row + stride_out_q + offs_h, (y1 * ir_out1 * w1).to(out_ptr.dtype.element_ty), mask=h_mask
            )

            ir_out2 = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(y2 * y2, axis=0), float(H)) + rms_eps))
            tl.store(iro_row + 2, ir_out2)
            w2 = tl.load(w_rms_ptr + 2 * stride_wrms_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            tl.store(
                out_row + 2 * stride_out_q + offs_h, (y2 * ir_out2 * w2).to(out_ptr.dtype.element_ty), mask=h_mask
            )
    else:
        tl.store(out_row + offs_h, y0.to(out_ptr.dtype.element_ty), mask=h_mask)
        if Q_VAL == 3:
            tl.store(out_row + stride_out_q + offs_h, y1.to(out_ptr.dtype.element_ty), mask=h_mask)
            tl.store(out_row + 2 * stride_out_q + offs_h, y2.to(out_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(do_not_specialize=["N", "K"])
def _fused_bar_rmsnorm_bwd_kernel(
    bs_ptr,
    ps_ptr,
    q_ptr,
    w_rms_ptr,
    dout_ptr,
    dres_ptr,
    inv_rms_m_ptr,
    weights_ptr,
    logits_ptr,
    inv_rms_out_ptr,
    da_ptr,
    dbs_ptr,
    dps_ptr,
    dw_rms_part_ptr,
    N,
    K,
    stride_bs_n,
    stride_bs_k,
    stride_ps_n,
    stride_q_row,
    stride_wrms_q,
    stride_dout_n,
    stride_dout_q,
    stride_dres_n,
    stride_ir_n,
    stride_w_n,
    stride_w_m,
    stride_iro_n,
    stride_dbs_n,
    stride_dbs_k,
    stride_dps_n,
    stride_dwp_s,
    stride_dwp_q,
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
):
    """Exact-IEEE fused backward of ``[a+b ->] BlockAttnRes [-> weighted RMSNorm]`` (Theorem 3 single-pass)."""
    row = tl.program_id(0).to(tl.int64)
    M = K + 1

    bs_row = bs_ptr + row * stride_bs_n
    ps_row = ps_ptr + row * stride_ps_n
    dout_row = dout_ptr + row * stride_dout_n
    ir_row = inv_rms_m_ptr + row * stride_ir_n
    w_row = weights_ptr + row * stride_w_n
    a_row = logits_ptr + row * stride_w_n
    da_row = da_ptr + row * stride_w_n
    dbs_row = dbs_ptr + row * stride_dbs_n
    dps_row = dps_ptr + row * stride_dps_n

    offs_h = tl.arange(0, H_PAD)
    h_mask = offs_h < H
    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M
    is_k = m_offs == K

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
            x = tl.load(bs_row + m * stride_bs_k + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            is_m = m_offs == m
            y0 += tl.sum(tl.where(is_m, c0_vec, 0.0), axis=0) * x
            if Q_VAL == 3:
                y1 += tl.sum(tl.where(is_m, c1_vec, 0.0), axis=0) * x
                y2 += tl.sum(tl.where(is_m, c2_vec, 0.0), axis=0) * x
        y0 += tl.sum(tl.where(is_k, c0_vec, 0.0), axis=0) * x_ps
        if Q_VAL == 3:
            y1 += tl.sum(tl.where(is_k, c1_vec, 0.0), axis=0) * x_ps
            y2 += tl.sum(tl.where(is_k, c2_vec, 0.0), axis=0) * x_ps

        iro_row = inv_rms_out_ptr + row * stride_iro_n
        ir_o0 = tl.load(iro_row + 0)
        wr0 = tl.load(w_rms_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        if COMPUTE_DW_RMS:
            tl.store(dw_rms_part_ptr + row * stride_dwp_s + offs_h, do0 * y0 * ir_o0, mask=h_mask)
        g0 = do0 * wr0
        beta_o0 = tl.div_rn(tl.sum(g0 * y0, axis=0), float(H)) * ir_o0 * ir_o0 * ir_o0
        do0 = ir_o0 * g0 - beta_o0 * y0

        if Q_VAL == 3:
            ir_o1 = tl.load(iro_row + 1)
            wr1 = tl.load(w_rms_ptr + stride_wrms_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            if COMPUTE_DW_RMS:
                tl.store(
                    dw_rms_part_ptr + row * stride_dwp_s + stride_dwp_q + offs_h, do1 * y1 * ir_o1, mask=h_mask
                )
            g1 = do1 * wr1
            beta_o1 = tl.div_rn(tl.sum(g1 * y1, axis=0), float(H)) * ir_o1 * ir_o1 * ir_o1
            do1 = ir_o1 * g1 - beta_o1 * y1

            ir_o2 = tl.load(iro_row + 2)
            wr2 = tl.load(w_rms_ptr + 2 * stride_wrms_q + offs_h, mask=h_mask, other=0.0).to(tl.float32)
            if COMPUTE_DW_RMS:
                tl.store(
                    dw_rms_part_ptr + row * stride_dwp_s + 2 * stride_dwp_q + offs_h, do2 * y2 * ir_o2, mask=h_mask
                )
            g2 = do2 * wr2
            beta_o2 = tl.div_rn(tl.sum(g2 * y2, axis=0), float(H)) * ir_o2 * ir_o2 * ir_o2
            do2 = ir_o2 * g2 - beta_o2 * y2

    # Pass 1: dw[m, q] = inv_rms[m] * <d_y[q], x[m]> (x[m] is L1-hot from reconstruction above!).
    dw0_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    if Q_VAL == 3:
        dw1_vec = tl.zeros((M_PAD,), dtype=tl.float32)
        dw2_vec = tl.zeros((M_PAD,), dtype=tl.float32)
    for m in range(K):
        x = tl.load(bs_row + m * stride_bs_k + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        is_m = m_offs == m
        inv_r = tl.sum(tl.where(is_m, inv_r_vec, 0.0), axis=0)
        dw0_vec = tl.where(is_m, tl.sum(x * do0, axis=0) * inv_r, dw0_vec)
        if Q_VAL == 3:
            dw1_vec = tl.where(is_m, tl.sum(x * do1, axis=0) * inv_r, dw1_vec)
            dw2_vec = tl.where(is_m, tl.sum(x * do2, axis=0) * inv_r, dw2_vec)

    inv_r_ps = tl.sum(tl.where(is_k, inv_r_vec, 0.0), axis=0)
    dw0_vec = tl.where(is_k, tl.sum(x_ps * do0, axis=0) * inv_r_ps, dw0_vec)
    if Q_VAL == 3:
        dw1_vec = tl.where(is_k, tl.sum(x_ps * do1, axis=0) * inv_r_ps, dw1_vec)
        dw2_vec = tl.where(is_k, tl.sum(x_ps * do2, axis=0) * inv_r_ps, dw2_vec)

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

    # Load queries ONCE for Pass 2a + 2b.
    q0 = tl.load(q_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
    if Q_VAL == 3:
        q1 = tl.load(q_ptr + stride_q_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + 2 * stride_q_row + offs_h, mask=h_mask, other=0.0).to(tl.float32)

    # Pass 2a: dbs[row, m, h].
    if COMPUTE_DBS:
        if SKIP_SLOT0:
            tl.store(dbs_row + offs_h, tl.zeros((H_PAD,), dtype=tl.float32).to(dbs_ptr.dtype.element_ty), mask=h_mask)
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
            tl.store(dbs_row + m * stride_dbs_k + offs_h, dx.to(dbs_ptr.dtype.element_ty), mask=h_mask)

    # Pass 2b: dps[row, h] (+ dres if HAS_DRES, using register-resident x_ps).
    if COMPUTE_DPS:
        beta_ps = tl.sum(tl.where(is_k, beta_vec, 0.0), axis=0)
        wm0 = tl.sum(tl.where(is_k, w0_vec, 0.0), axis=0)
        das0 = tl.sum(tl.where(is_k, da0_vec, 0.0), axis=0) * scale
        dy = wm0 * do0 + das0 * q0
        if Q_VAL == 3:
            wm1 = tl.sum(tl.where(is_k, w1_vec, 0.0), axis=0)
            das1 = tl.sum(tl.where(is_k, da1_vec, 0.0), axis=0) * scale
            wm2 = tl.sum(tl.where(is_k, w2_vec, 0.0), axis=0)
            das2 = tl.sum(tl.where(is_k, da2_vec, 0.0), axis=0) * scale
            dy = dy + wm1 * do1 + das1 * q1 + wm2 * do2 + das2 * q2
        dx_ps = inv_r_ps * dy - beta_ps * x_ps
        if HAS_DRES:
            dx_ps = dx_ps + tl.load(dres_ptr + row * stride_dres_n + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        tl.store(dps_row + offs_h, dx_ps.to(dps_ptr.dtype.element_ty), mask=h_mask)


class _FusedBlockAttnResRMSNormFn(torch.autograd.Function):
    """Exact-IEEE fused ``[a+b ->] BlockAttnRes [-> weighted RMSNorm -> out_dtype]`` autograd function."""

    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_a: torch.Tensor,
        partial_b: torch.Tensor | None,
        queries: torch.Tensor,
        rms_weights: torch.Tensor | None,
        bar_eps: float,
        rms_eps: float,
        out_dtype: torch.dtype,
        skip_slot0: bool = False,
        q_first: bool = False,
    ):
        orig_lead = partial_a.shape[:-1]
        H = partial_a.shape[-1]
        K = block_states.shape[-2]
        M = K + 1
        Q = queries.shape[0]
        if Q not in (1, 3):
            raise ValueError(f"fused_block_attn_res_rmsnorm supports Q in (1, 3), got Q={Q}")
        N = partial_a.numel() // H

        has_add = partial_b is not None
        has_rmsnorm = rms_weights is not None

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
        q = queries.float().contiguous()
        w_rms = (
            (rms_weights.view(Q, H) if rms_weights.dim() == 2 else rms_weights.view(1, H)).contiguous()
            if has_rmsnorm
            else q
        )

        res_out = torch.empty((N, H), device=pa.device, dtype=torch.float32) if has_add else pa
        if q_first:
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
        num_warps = 8 if h_pad >= 2048 else 4

        if N > 0:
            _fused_bar_rmsnorm_fwd_kernel[(N,)](
                bs,
                pa,
                pb,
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
                num_warps=num_warps,
            )

        ps_saved = res_out if has_add else pa
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(bs, ps_saved, q, w_rms, inv_rms_m, weights, logits, inv_rms_out)
        ctx.meta = (
            orig_lead,
            K,
            H,
            Q,
            m_pad,
            h_pad,
            scale,
            has_add,
            has_rmsnorm,
            skip_slot0 and K > 0,
            bool(q_first),
            block_states.dtype,
            partial_a.dtype,
            partial_b.dtype if has_add else partial_a.dtype,
            queries.dtype,
            rms_weights.dtype if has_rmsnorm else None,
            rms_weights.shape if has_rmsnorm else None,
        )
        out_view = out.view(Q, *orig_lead, H) if q_first else out.view(*orig_lead, Q, H)
        if has_add:
            return out_view, res_out.view(*orig_lead, H)
        return out_view

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        bs, ps_saved, q, w_rms, inv_rms_m, weights, logits, inv_rms_out = ctx.saved_tensors
        (
            orig_lead,
            K,
            H,
            Q,
            m_pad,
            h_pad,
            scale,
            has_add,
            has_rmsnorm,
            skip_slot0,
            q_first,
            bs_dtype,
            pa_dtype,
            pb_dtype,
            q_dtype,
            wrms_dtype,
            wrms_shape,
        ) = ctx.meta
        N = ps_saved.shape[0]
        M = K + 1

        grad_out = grad_outs[0]
        grad_res = grad_outs[1] if has_add else None
        if grad_out is None:
            if grad_res is None:
                return (None,) * 10
            dpa_only = (
                (grad_res if grad_res.dtype == pa_dtype else grad_res.to(pa_dtype)) if ctx.needs_input_grad[1] else None
            )
            dpb_only = (
                (grad_res if grad_res.dtype == pb_dtype else grad_res.to(pb_dtype)) if ctx.needs_input_grad[2] else None
            )
            return None, dpa_only, dpb_only, None, None, None, None, None, None, None
        if q_first:
            dout = grad_out.reshape(Q, N, H)
            if dout.stride(-1) != 1:
                dout = dout.contiguous()
            stride_dout_n, stride_dout_q = dout.stride(1), dout.stride(0)
        else:
            dout = grad_out.reshape(N, Q, H)
            if dout.stride(-1) != 1:
                dout = dout.contiguous()
            stride_dout_n, stride_dout_q = dout.stride(0), dout.stride(1)
        has_dres = grad_res is not None
        dres = (
            (grad_res.reshape(N, H) if grad_res.stride(-1) == 1 else grad_res.contiguous().reshape(N, H))
            if has_dres
            else dout
        )

        need_dbs = ctx.needs_input_grad[0] and K > 0
        need_dpa = ctx.needs_input_grad[1]
        need_dpb = has_add and ctx.needs_input_grad[2]
        need_dps = need_dpa or need_dpb
        need_dq = ctx.needs_input_grad[3]
        need_dwrms = has_rmsnorm and ctx.needs_input_grad[4]

        da = torch.empty((N, M, Q), device=ps_saved.device, dtype=torch.float32) if need_dq else inv_rms_m
        dbs = torch.empty((N, K, H), device=ps_saved.device, dtype=bs_dtype) if need_dbs else bs
        # When both a and b need grad with identical dtype, write directly to that dtype; else FP32.
        dps_dtype = pa_dtype if (not need_dpb or pa_dtype == pb_dtype) else torch.float32
        dps = torch.empty((N, H), device=ps_saved.device, dtype=dps_dtype) if need_dps else ps_saved
        dw_part = (
            torch.empty((N, Q, H), device=ps_saved.device, dtype=torch.float32) if need_dwrms else inv_rms_m
        )

        num_warps = 8 if h_pad >= 2048 else 4
        if N > 0 and (need_dbs or need_dps or need_dq or need_dwrms):
            _fused_bar_rmsnorm_bwd_kernel[(N,)](
                bs,
                ps_saved,
                q,
                w_rms,
                dout,
                dres,
                inv_rms_m,
                weights,
                logits,
                inv_rms_out,
                da,
                dbs,
                dps,
                dw_part,
                N,
                K,
                bs.stride(0),
                bs.stride(1) if K > 0 else 0,
                ps_saved.stride(0),
                q.stride(0),
                w_rms.stride(0) if has_rmsnorm else 0,
                stride_dout_n,
                stride_dout_q,
                dres.stride(0) if has_dres else 0,
                inv_rms_m.stride(0),
                weights.stride(0),
                weights.stride(1),
                inv_rms_out.stride(0) if has_rmsnorm else 0,
                dbs.stride(0) if need_dbs else 0,
                dbs.stride(1) if need_dbs else 0,
                dps.stride(0) if need_dps else 0,
                dw_part.stride(0) if need_dwrms else 0,
                dw_part.stride(1) if need_dwrms else 0,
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
                num_warps=num_warps,
            )

        dq = None
        if need_dq:
            coeff = da * (inv_rms_m.unsqueeze(-1) * scale)
            dq_f = torch.einsum("nq,nh->qh", coeff[:, K, :], ps_saved.float())
            if K > 0:
                dq_f = dq_f + torch.einsum("nmq,nmh->qh", coeff[:, :K, :], bs.float())
            dq = dq_f.to(q_dtype)

        dw_rms = None
        if need_dwrms:
            dw_rms = dw_part.sum(dim=0).view(wrms_shape).to(wrms_dtype)

        dbs_out = (
            dbs.view(*orig_lead, K, H)
            if need_dbs
            else (torch.zeros_like(bs).view(*orig_lead, K, H) if ctx.needs_input_grad[0] else None)
        )
        if need_dps:
            dps_view = dps.view(*orig_lead, H)
            dpa_out = (dps_view if dps_view.dtype == pa_dtype else dps_view.to(pa_dtype)) if need_dpa else None
            dpb_out = (dps_view if dps_view.dtype == pb_dtype else dps_view.to(pb_dtype)) if need_dpb else None
        else:
            dpa_out = None
            dpb_out = None

        return dbs_out, dpa_out, dpb_out, dq, dw_rms, None, None, None, None, None


def fused_block_attn_res_rmsnorm(
    block_states: torch.Tensor,
    partial_a: torch.Tensor,
    queries: torch.Tensor,
    *,
    partial_b: torch.Tensor | None = None,
    rms_weights: torch.Tensor | None = None,
    bar_eps: float = 1e-6,
    rms_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
    skip_slot0: bool = False,
    q_first: bool = False,
):
    """Exact-IEEE vertical fusion of ``[partial_a + partial_b ->] BlockAttnRes [-> weighted RMSNorm -> out_dtype]``.

    Returns ``out [..., Q, H]`` (or ``[Q, ..., H]`` when ``q_first=True``) when ``partial_b is None``, or
    ``(out, residual_fp32 [..., H])`` when ``partial_b`` is provided.
    """
    return _FusedBlockAttnResRMSNormFn.apply(
        block_states,
        partial_a,
        partial_b,
        queries,
        rms_weights,
        bar_eps,
        rms_eps,
        out_dtype,
        skip_slot0,
        q_first,
    )
